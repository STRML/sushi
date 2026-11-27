//! DeepSeek-V4.1 DFly2 speculative drafter (`DFlyDeepseekV41DraftModel`, AngelSlim/DS-V4.1-Flash-DFly2-B6).
//!
//! Architecture (arXiv:2611.34776 / Tencent AngelSpec):
//! - `block_size = 6` (`sample_from_anchor = false`): 1 anchor (`t1`) + 5 masked slots -> 5 draft tokens.
//! - `mtp_fusion` (`slot0`): fuses `embed(t1)` with target's post-norm final hidden at `n - 1`.
//! - 3 MoE + MLA + mHC draft layers (128 MXFP4 or STQ PAIR1 K=2.5 routed experts, `top_k = 3`, 1 shared expert, `swiglu_limit = 10.0`)
//!   paired with target layers `{28, 32, 36}` (`kv_source = 20`), reading two-segment context
//!   `[comp_global[valid_picks], win[n - window .. n]]` (not deduplicated) plus the 6 block latents.
//!   Draft block latents and attentive-correction block keys do NOT apply FP8 QAT round-trip.
//! - Final mHC collapse + RMSNorm -> sequential slot-by-slot `hidden_correction` (plain SwiGLU, no clamp)
//!   + `DSV41AttentiveCorrection` (attending to target L36 context keys + gated causal `block_keys[0..slot]`)
//!   -> shared trunk `lm_head`.
//!
//! Runs natively on whichever stream `Model` uses (both Sushi Cooler `mlx.engine.stream()` and MLX `mlx.gpuStream()`).
const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const dsv41 = @import("dsv41_model.zig");
const cfg_mod = @import("dsv41_config.zig");
const model_mod = @import("../model.zig");
const owned_mod = @import("../owned_weights.zig");
const exl3 = @import("sushi_exl3");
const RoundMeter = @import("../round_meter.zig").RoundMeter;

const A = sc_mod.A;
const S = sc_mod.S;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const dim = sc_mod.dim;
const ci = sc_mod.ci;
const evalAll = sc_mod.evalAll;
const Bank = dsv41.Bank;
const Model = dsv41.Model;
const State = dsv41.State;

pub const MAX_LAYERS: usize = 8;
pub const MAX_BLOCK_SLOTS: usize = 16;

// ── Env / config / probing ────────────────────────────────────────────────

/// Optional load-time affine quantization of DFly2 dense BF16 projections (`SUSHI_DFLY2_DENSE_BITS=0|4|8`).
/// 0 (default) keeps dense BF16 projections untouched; 8 or 4 quantizes them with group_size 64
/// (keeping `block_gate` dense). Routed experts are always loaded natively as MXFP4.
pub fn denseBitsFromEnv() u8 {
    const raw = std.c.getenv("SUSHI_DFLY2_DENSE_BITS") orelse return 0;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    const v = std.fmt.parseInt(u8, s, 10) catch return 0;
    return if (v == 4 or v == 8) v else 0;
}

/// Optional Top-K candidate count for hybrid lm_head scoring (`SUSHI_DFLY2_TOPK_HEAD`, default 0 = full vocab).
/// AngelSlim/DS-V4.1-Flash-DFly2-B6 and beamster STQ-DFly2 are not trained with `hidden_correction_topk`, so
/// full-vocab lm_head gives higher acceptance and throughput (only ~0.3ms extra on Sushi Cooler STQ).
pub fn topkHeadFromEnv() usize {
    const raw = std.c.getenv("SUSHI_DFLY2_TOPK_HEAD") orelse return 0;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.fmt.parseInt(usize, s, 10) catch 0;
}

/// True when `dir_path/config.json` identifies a DFly2 DeepSeek-V4.1 draft checkpoint.
pub fn probeIsDfly2(io: std.Io, gpa: std.mem.Allocator, dir_path: []const u8) bool {
    if (dir_path.len == 0) return false;
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch return false;
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, "config.json", gpa, .limited(1 << 20)) catch return false;
    defer gpa.free(raw);
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, raw, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const obj = parsed.value.object;
    if (obj.get("dfly_config")) |dc| {
        if (dc == .object) return true;
    }
    if (obj.get("architectures")) |archs| {
        if (archs == .array) {
            for (archs.array.items) |it| {
                if (it == .string and std.mem.eql(u8, it.string, "DFlyDeepseekV41DraftModel")) return true;
            }
        }
    }
    return false;
}

/// Resident byte estimate for `--ssd-budget-gb` and load preflight billing.
/// Reads safetensor shard sizes (index or single file) and scales dense BF16 bytes when `dense_bits` is 4 or 8.
pub fn residentBytes(io: std.Io, gpa: std.mem.Allocator, dir_path: []const u8, dense_bits: u8) !u64 {
    var sr = try ShardReader.open(gpa, dir_path);
    defer sr.deinit();
    _ = io;
    var total: u64 = 0;
    var it = sr.entries.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        const e = kv.value_ptr.*;
        const nbytes = e.end - e.start;
        // Routed MXFP4 experts (`I8` + `F8_E8M0`) stay native size; dense BF16 2D projections shrink when affine-quantized.
        const is_expert = std.mem.indexOf(u8, name, ".ffn.experts.") != null;
        const is_gate = std.mem.indexOf(u8, name, "block_gate") != null or std.mem.endsWith(u8, name, ".ffn.gate.weight");
        if (!is_expert and !is_gate and e.dtype == .bf16 and e.rank == 2 and e.shape[1] >= 64 and e.shape[1] % 64 == 0 and (dense_bits == 4 or dense_bits == 8)) {
            const rows: u64 = @intCast(e.shape[0]);
            const cols: u64 = @intCast(e.shape[1]);
            const q_bytes = rows * cols * @as(u64, dense_bits) / 8;
            const sb_bytes = rows * (cols / 64) * 2 * 2; // bf16 scales + biases
            total += q_bytes + sb_bytes;
        } else {
            total += nbytes;
        }
    }
    return total;
}

pub const DflyConfig = struct {
    block_size: usize = 6,
    causal_block: bool = false,
    mask_token_id: u32 = 2,
    n_layers: usize = 3,
    target_kv_layers: [MAX_LAYERS]usize = @splat(0),
    target_index_layers: [MAX_LAYERS]usize = @splat(0),
    index_topk: usize = 256,
    sliding_window: usize = 128,

    hidden_size: usize = 5120,
    num_heads: usize = 64,
    head_dim: usize = 512,
    rope_head_dim: usize = 64,
    q_lora_rank: usize = 1280,
    o_lora_rank: usize = 1024,
    o_groups: usize = 8,
    moe_intermediate_size: usize = 2304,
    top_k: usize = 3,
    hc_mult: usize = 4,
    hc_sinkhorn_iters: usize = 20,
    hc_eps: f32 = 1e-6,
    rms_norm_eps: f32 = 1e-20,
    swiglu_limit: f32 = 10.0,
    routed_scaling_factor: f32 = 1.5,

    rope_theta: f64 = 10000.0,
    rope_orig_seq_len: u32 = 65536,
    rope_factor: f64 = 16.0,
    rope_beta_fast: f64 = 32.0,
    rope_beta_slow: f64 = 1.0,

    mtp_fusion_slot0: bool = true,
    hc_intermediate_size: usize = 2304,
    ac_source_layer: usize = 2,
    ac_block_keys: bool = true,
    ac_block_gated: bool = true,
    ac_block_kv_in_embed: bool = true,
    ac_max_block_slots: usize = 16,

    /// STQ codec for DFly2 trunk/fusion/hidden_correction linears (`drafter_quant`, e.g. SPEC1 K=6).
    drafter_dec: ?exl3.format.Decode = null,
    /// STQ codec for DFly2 routed experts (`drafter_experts_quant`, e.g. PAIR1 K=2.5 pair_major).
    experts_dec: ?exl3.format.Decode = null,

    pub fn draftCount(self: *const DflyConfig) usize {
        return self.block_size -| 1;
    }

    pub fn isTargetIndexLayer(self: *const DflyConfig, li: usize) bool {
        for (0..self.n_layers) |i| {
            if (self.target_index_layers[i] == li) return true;
        }
        return false;
    }
};

fn jInt(obj: std.json.ObjectMap, key: []const u8, def: i64) i64 {
    const v = obj.get(key) orelse return def;
    return switch (v) {
        .integer => |n| n,
        .float => |f| @intFromFloat(f),
        else => def,
    };
}

fn jFloat(obj: std.json.ObjectMap, key: []const u8, def: f64) f64 {
    const v = obj.get(key) orelse return def;
    return switch (v) {
        .float => |f| f,
        .integer => |n| @floatFromInt(n),
        else => def,
    };
}

fn jBool(obj: std.json.ObjectMap, key: []const u8, def: bool) bool {
    const v = obj.get(key) orelse return def;
    return switch (v) {
        .bool => |b| b,
        else => def,
    };
}

fn stqDecode(block: std.json.Value) !exl3.format.Decode {
    const spec = try exl3.parseQuantBlock(block);
    if (!spec.codebook.hasTable()) return error.InvalidDfly2Config;
    return .{ .codebook = spec.codebook, .window = spec.window, .table = spec.table };
}

pub fn parseConfigFile(gpa: std.mem.Allocator, dir_path: []const u8) !DflyConfig {
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, "config.json", gpa, .limited(1 << 20));
    defer gpa.free(raw);
    return parseConfigJson(gpa, raw);
}

pub fn parseConfigJson(gpa: std.mem.Allocator, raw: []const u8) !DflyConfig {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidDfly2Config;
    const root = parsed.value.object;
    const tc = if (root.get("text_config")) |v| (if (v == .object) v.object else root) else root;
    const dc = if (root.get("dfly_config")) |v| (if (v == .object) v.object else return error.InvalidDfly2Config) else return error.InvalidDfly2Config;

    var cfg: DflyConfig = .{};
    cfg.hidden_size = @intCast(jInt(tc, "hidden_size", 5120));
    cfg.num_heads = @intCast(jInt(tc, "num_attention_heads", 64));
    cfg.head_dim = @intCast(jInt(tc, "head_dim", 512));
    cfg.rope_head_dim = @intCast(jInt(tc, "qk_rope_head_dim", 64));
    cfg.q_lora_rank = @intCast(jInt(tc, "q_lora_rank", 1280));
    cfg.o_lora_rank = @intCast(jInt(tc, "o_lora_rank", 1024));
    cfg.o_groups = @intCast(jInt(tc, "o_groups", 8));
    cfg.moe_intermediate_size = @intCast(jInt(tc, "moe_intermediate_size", 2304));
    // DFly2's 128-expert draft MoE uses top_k=3 (AngelSpec dfly2_dsv41_flash_draft_config.json,
    // paper §5.1 ~1.1B active params, matching target dspark_num_experts_per_tok=3); HF's exported
    // text_config copies the 384-expert target's num_experts_per_tok=6 verbatim, so never read it.
    cfg.top_k = @intCast(jInt(dc, "num_experts_per_tok", jInt(tc, "dspark_num_experts_per_tok", 3)));
    cfg.hc_mult = @intCast(jInt(tc, "hc_mult", 4));
    cfg.hc_sinkhorn_iters = @intCast(jInt(tc, "hc_sinkhorn_iters", 20));
    cfg.hc_eps = @floatCast(jFloat(tc, "hc_eps", 1e-6));
    cfg.rms_norm_eps = @floatCast(jFloat(tc, "rms_norm_eps", 1e-20));
    cfg.swiglu_limit = @floatCast(jFloat(tc, "swiglu_limit", 10.0));
    cfg.routed_scaling_factor = @floatCast(jFloat(tc, "routed_scaling_factor", 1.5));
    cfg.sliding_window = @intCast(jInt(tc, "sliding_window", jInt(tc, "window_size", 128)));
    cfg.index_topk = @intCast(jInt(dc, "index_topk", jInt(tc, "index_topk", 512)));
    cfg.rope_theta = jFloat(tc, "compress_rope_theta", jFloat(tc, "rope_theta", 10000.0));
    if (tc.get("rope_scaling")) |rs| {
        if (rs == .object) {
            cfg.rope_factor = jFloat(rs.object, "factor", 16.0);
            cfg.rope_orig_seq_len = @intCast(jInt(rs.object, "original_max_position_embeddings", 65536));
            cfg.rope_beta_fast = jFloat(rs.object, "beta_fast", 32.0);
            cfg.rope_beta_slow = jFloat(rs.object, "beta_slow", 1.0);
        }
    }
    if (dc.get("rope")) |rv| {
        if (rv == .object) {
            cfg.rope_theta = jFloat(rv.object, "theta", cfg.rope_theta);
            cfg.rope_orig_seq_len = @intCast(jInt(rv.object, "original_seq_len", cfg.rope_orig_seq_len));
            cfg.rope_factor = jFloat(rv.object, "factor", cfg.rope_factor);
            cfg.rope_beta_fast = jFloat(rv.object, "beta_fast", cfg.rope_beta_fast);
            cfg.rope_beta_slow = jFloat(rv.object, "beta_slow", cfg.rope_beta_slow);
        }
    }

    cfg.block_size = @intCast(jInt(dc, "block_size", 6));
    if (cfg.block_size < 2 or cfg.block_size > MAX_BLOCK_SLOTS) return error.InvalidDfly2Config;
    cfg.causal_block = jBool(dc, "causal_block", false);
    cfg.mask_token_id = @intCast(jInt(dc, "mask_token_id", @intCast(jInt(root, "pad_token_id", 128799))));
    cfg.n_layers = @intCast(jInt(dc, "num_hidden_layers", 3));
    if (cfg.n_layers == 0 or cfg.n_layers > MAX_LAYERS) return error.InvalidDfly2Config;

    const kv_arr_val = dc.get("target_kv_layers") orelse dc.get("target_kv_layer_ids") orelse dc.get("target_layer_ids");
    if (kv_arr_val) |arr| {
        if (arr != .array or arr.array.items.len == 0 or arr.array.items.len > MAX_LAYERS) return error.InvalidDfly2Config;
        cfg.n_layers = arr.array.items.len;
        for (arr.array.items, 0..) |it, i| {
            if (it != .integer) return error.InvalidDfly2Config;
            const lid = std.math.cast(usize, it.integer) orelse return error.InvalidDfly2Config;
            cfg.target_kv_layers[i] = lid;
            cfg.target_index_layers[i] = lid;
        }
    }
    const idx_arr_val = dc.get("target_index_layers") orelse dc.get("target_index_layer_ids");
    if (idx_arr_val) |arr| {
        if (arr != .array or arr.array.items.len != cfg.n_layers) return error.InvalidDfly2Config;
        for (arr.array.items, 0..) |it, i| {
            if (it != .integer) return error.InvalidDfly2Config;
            cfg.target_index_layers[i] = std.math.cast(usize, it.integer) orelse return error.InvalidDfly2Config;
        }
    }

    if (dc.get("mtp_fusion")) |mf| {
        if (mf == .string) {
            cfg.mtp_fusion_slot0 = std.mem.eql(u8, mf.string, "slot0");
        } else if (mf == .object) {
            cfg.mtp_fusion_slot0 = jBool(mf.object, "enabled", true);
        } else if (mf == .bool) {
            cfg.mtp_fusion_slot0 = mf.bool;
        }
    }
    if (dc.get("hidden_correction")) |hc| {
        if (hc == .object) {
            cfg.hc_intermediate_size = @intCast(jInt(hc.object, "intermediate_size", @intCast(cfg.hidden_size)));
        }
    }
    var ac_val: ?std.json.Value = dc.get("attentive_correction");
    if (ac_val == null) {
        if (dc.get("hidden_correction")) |hc| {
            if (hc == .object) ac_val = hc.object.get("attentive_correction");
        }
    }
    if (ac_val) |ac| {
        if (ac == .object) {
            const sl = jInt(ac.object, "source_layer", -1);
            const nl: i64 = @intCast(cfg.n_layers);
            cfg.ac_source_layer = @intCast(@mod(sl, nl));
            cfg.ac_block_keys = jBool(ac.object, "block_keys", true);
            if (ac.object.get("block_mode")) |bm| {
                cfg.ac_block_gated = bm == .string and std.mem.eql(u8, bm.string, "gated");
            } else {
                cfg.ac_block_gated = jBool(ac.object, "block_gated", true);
            }
            if (ac.object.get("block_kv_in")) |bk| {
                cfg.ac_block_kv_in_embed = bk == .string and std.mem.eql(u8, bk.string, "hidden_embed");
            } else {
                cfg.ac_block_kv_in_embed = jBool(ac.object, "block_kv_in_embed", true);
            }
            cfg.ac_max_block_slots = @intCast(jInt(ac.object, "max_block_slots", 16));
        }
    }
    if (root.get("drafter_quant")) |dq| cfg.drafter_dec = try stqDecode(dq);
    if (root.get("drafter_experts_quant")) |eq| cfg.experts_dec = try stqDecode(eq);
    return cfg;
}

// ── Direct safetensors shard reader (supports F32/BF16/F16/I32/I8/F8_E8M0/U8) ─

const StDtype = enum {
    f32,
    bf16,
    f16,
    i32,
    u16,
    i8,
    u8,
    f8_e8m0,

    fn elemBytes(self: StDtype) usize {
        return switch (self) {
            .f32, .i32 => 4,
            .bf16, .f16, .u16 => 2,
            .i8, .u8, .f8_e8m0 => 1,
        };
    }

    fn mlxDtype(self: StDtype) mlx.mlx_dtype {
        return switch (self) {
            .f32 => .float32,
            .bf16 => .bfloat16,
            .f16 => .float16,
            .i32 => .int32,
            .u16 => .uint16,
            .i8 => .int8,
            .u8, .f8_e8m0 => .uint8,
        };
    }

    fn parse(s: []const u8) !StDtype {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "U16")) return .u16;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "F8_E8M0")) return .f8_e8m0;
        return error.UnsupportedSafetensorDtype;
    }
};

const TensorEntry = struct {
    shard_idx: usize,
    dtype: StDtype,
    shape: [5]usize = .{ 0, 0, 0, 0, 0 },
    rank: usize = 0,
    start: u64,
    end: u64,
};

const ShardFile = struct {
    fd: std.posix.fd_t,
    data_base: u64,
};

const ShardReader = struct {
    gpa: std.mem.Allocator,
    shards: std.ArrayList(ShardFile) = .empty,
    entries: std.StringHashMapUnmanaged(TensorEntry) = .empty,

    fn openSingleFile(gpa: std.mem.Allocator, file_path: []const u8) !ShardReader {
        var r: ShardReader = .{ .gpa = gpa };
        errdefer r.deinit();
        try r.addShard(file_path);
        return r;
    }

    fn open(gpa: std.mem.Allocator, dir_path: []const u8) !ShardReader {
        var r: ShardReader = .{ .gpa = gpa };
        errdefer r.deinit();
        const io = std.Io.Threaded.global_single_threaded.io();
        var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
        defer dir.close(io);

        if (dir.readFileAlloc(io, "model.safetensors.index.json", gpa, .limited(16 << 20))) |idx_raw| {
            defer gpa.free(idx_raw);
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, idx_raw, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return error.InvalidSafetensorsIndex;
            const wm_val = parsed.value.object.get("weight_map") orelse return error.InvalidSafetensorsIndex;
            if (wm_val != .object) return error.InvalidSafetensorsIndex;
            var seen: std.StringHashMapUnmanaged(void) = .empty;
            defer seen.deinit(gpa);
            var it = wm_val.object.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.* != .string) return error.InvalidSafetensorsIndex;
                const fname = kv.value_ptr.*.string;
                if (seen.contains(fname)) continue;
                try seen.put(gpa, fname, {});
                const full = try std.fs.path.join(gpa, &.{ dir_path, fname });
                defer gpa.free(full);
                try r.addShard(full);
            }
        } else |_| {
            const single = try std.fs.path.join(gpa, &.{ dir_path, "model.safetensors" });
            defer gpa.free(single);
            try r.addShard(single);
        }
        return r;
    }

    fn addShard(self: *ShardReader, path: []const u8) !void {
        const path_z = try self.gpa.allocSentinel(u8, path.len, 0);
        defer self.gpa.free(path_z);
        @memcpy(path_z, path);
        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        errdefer _ = std.c.close(fd);

        var hdr_len_buf: [8]u8 = undefined;
        try preadExact(fd, &hdr_len_buf, 0);
        const hdr_len = std.mem.readInt(u64, &hdr_len_buf, .little);
        if (hdr_len == 0 or hdr_len > (64 << 20)) return error.InvalidSafetensorsHeader;
        const hdr_buf = try self.gpa.alloc(u8, @intCast(hdr_len));
        defer self.gpa.free(hdr_buf);
        try preadExact(fd, hdr_buf, 8);

        const shard_idx = self.shards.items.len;
        try self.shards.append(self.gpa, .{ .fd = fd, .data_base = 8 + hdr_len });

        const parsed = try std.json.parseFromSlice(std.json.Value, self.gpa, hdr_buf, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensorsHeader;
        var it = parsed.value.object.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            if (kv.value_ptr.* != .object) continue;
            const obj = kv.value_ptr.*.object;
            const dt_val = obj.get("dtype") orelse continue;
            if (dt_val != .string) continue;
            const dt = try StDtype.parse(dt_val.string);
            const sh_val = obj.get("shape") orelse continue;
            if (sh_val != .array) continue;
            const sh_arr = sh_val.array.items;
            const off_val = obj.get("data_offsets") orelse continue;
            if (off_val != .array) continue;
            const off_arr = off_val.array.items;
            if (sh_arr.len > 5 or off_arr.len != 2) continue;
            if (off_arr[0] != .integer or off_arr[1] != .integer) return error.InvalidSafetensorsHeader;
            var entry: TensorEntry = .{
                .shard_idx = shard_idx,
                .dtype = dt,
                .rank = sh_arr.len,
                .start = std.math.cast(u64, off_arr[0].integer) orelse return error.InvalidSafetensorsHeader,
                .end = std.math.cast(u64, off_arr[1].integer) orelse return error.InvalidSafetensorsHeader,
            };
            for (sh_arr, 0..) |d, i| {
                if (d != .integer) return error.InvalidSafetensorsHeader;
                entry.shape[i] = std.math.cast(usize, d.integer) orelse return error.InvalidSafetensorsHeader;
            }
            const kdup = try self.gpa.dupe(u8, name);
            try self.entries.put(self.gpa, kdup, entry);
        }
    }

    fn deinit(self: *ShardReader) void {
        for (self.shards.items) |sh| _ = std.c.close(sh.fd);
        self.shards.deinit(self.gpa);
        var it = self.entries.keyIterator();
        while (it.next()) |k| self.gpa.free(k.*);
        self.entries.deinit(self.gpa);
    }

    fn get(self: *const ShardReader, name: []const u8) ?TensorEntry {
        return self.entries.get(name);
    }

    fn readRawInto(self: *const ShardReader, entry: TensorEntry, dst: []u8) !void {
        const sh = self.shards.items[entry.shard_idx];
        const expected: usize = @intCast(entry.end - entry.start);
        if (dst.len != expected) return error.SafetensorSizeMismatch;
        try preadExact(sh.fd, dst, sh.data_base + entry.start);
    }

    fn loadArray(self: *const ShardReader, name: []const u8, s: S, target_dt: ?mlx.mlx_dtype) !A {
        return self.loadArrayAs(name, s, target_dt, null, true);
    }

    fn loadArrayAs(
        self: *const ShardReader,
        name: []const u8,
        s: S,
        target_dt: ?mlx.mlx_dtype,
        shape_override: ?[]const c_int,
        want_owned: bool,
    ) !A {
        const entry = self.entries.get(name) orelse {
            log.err("[dfly2] missing tensor: {s}\n", .{name});
            return error.MissingDfly2Tensor;
        };
        const nbytes: usize = @intCast(entry.end - entry.start);
        var cshape_buf: [5]c_int = undefined;
        const cshape: []const c_int = if (shape_override) |so| so else blk: {
            for (0..entry.rank) |i| cshape_buf[i] = @intCast(entry.shape[i]);
            break :blk cshape_buf[0..entry.rank];
        };
        const raw_dt = entry.dtype.mlxDtype();
        const needs_cast = if (target_dt) |dt| dt != raw_dt else false;
        if (want_owned and !needs_cast and mlx.engine.own_weights and nbytes >= model_mod.importFloor(true)) {
            var region: ?*model_mod.MappedRegion = try model_mod.ownedRegion(nbytes);
            errdefer if (region) |r| model_mod.destroyRegion(r);
            try self.readRawInto(entry, region.?.ptr[0..nbytes]);
            return try model_mod.wrapOwned(&region, cshape, raw_dt);
        }
        const buf = try self.gpa.alignedAlloc(u8, .@"16", nbytes);
        defer self.gpa.free(buf);
        try self.readRawInto(entry, buf);
        const host = mlx.engine.enter(s);
        defer host.end();
        const raw = try mlx.newData(buf.ptr, cshape, raw_dt);
        if (target_dt) |dt| {
            if (dt != raw_dt) {
                defer _ = mlx.mlx_array_free(raw);
                var cast = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(cast);
                try mlx.check(mlx.mlx_astype(&cast, raw, dt, s));
                try mlx.check(mlx.mlx_array_eval(cast));
                return cast;
            }
        }
        try mlx.check(mlx.mlx_array_eval(raw));
        return raw;
    }
};

fn preadExact(fd: std.posix.fd_t, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const rc = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(offset + done));
        if (rc < 0) return error.ReadFailed;
        if (rc == 0) return error.UnexpectedEof;
        done += @intCast(rc);
    }
}

// ── Weights ───────────────────────────────────────────────────────────────

/// Dense, affine-quantized, or STQ trellis linear projection (owned by `Dfly2Model.owned`).
const DflyLin = struct {
    w: A,
    s: A = none,
    b: A = none,
    bits: c_int = 0,
    group_size: c_int = 0,
    stq: ?dsv41.Stq = null,

    fn apply(self: *const DflyLin, sc: *Scope, x: A) !A {
        if (self.stq) |q| return q.apply(sc, x);
        if (self.s.ctx == null) return sc.matmul(x, try sc.t2(self.w));
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_quantized_matmul(
            &o,
            x,
            self.w,
            self.s,
            self.b,
            true,
            mlx.mlx_optional_int.some(self.group_size),
            mlx.mlx_optional_int.some(self.bits),
            "affine",
            sc.s,
        ), &o);
    }

    /// Grouped output projection `wo_a` `[og, ol, in]` over `x` `[og, L, in]` -> `[og, L, ol]`.
    fn applyGrouped(self: *const DflyLin, sc: *Scope, x: A) !A {
        if (self.stq) |q| return q.applyGrouped(sc, x);
        if (self.s.ctx == null) return sc.matmul(x, try sc.transpose(self.w, &.{ 0, 2, 1 }));
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_quantized_matmul(
            &o,
            x,
            self.w,
            self.s,
            self.b,
            true,
            mlx.mlx_optional_int.some(self.group_size),
            mlx.mlx_optional_int.some(self.bits),
            "affine",
            sc.s,
        ), &o);
    }
};

const HcW = struct {
    fn_w: A, // f32 [mix, hc * D]
    scale: A, // f32 [3]
    base: A, // f32 [mix]
};

const MtpFusionW = struct {
    enorm: A,
    hnorm: A,
    eh_proj: DflyLin,
    gate: A, // act [1, D]
};

const AttentiveCorrW = struct {
    q_in: DflyLin,
    q_norm: A,
    wq_b: DflyLin,
    kv_in: DflyLin,
    kv_norm: A,
    wo_a: DflyLin, // [og, ol, in]
    wo_b: DflyLin, // [D, og*ol]
    attn_sink: A, // f32 [1, H, 1]
    block_sink: A, // f32 [1, H, 1]
    block_rel_bias: [MAX_BLOCK_SLOTS]A = @splat(none), // [1, H, slot+1] f32
    block_gate_w: A, // act [H, 2*D] (kept dense for precision)
    block_gate_bias: [MAX_BLOCK_SLOTS]A = @splat(none), // [1, H] f32
};

const HiddenCorrW = struct {
    hidden_norm: A,
    embed_norm: A,
    gate_proj: DflyLin,
    up_proj: DflyLin,
    down_proj: DflyLin,
    attn: AttentiveCorrW,
};

const DraftLayerW = struct {
    attn_norm: A,
    ffn_norm: A,
    q_norm: A,
    kv_norm: A,
    hc_attn: HcW,
    hc_ffn: HcW,
    wq_a: DflyLin,
    wq_b: DflyLin,
    wkv: DflyLin,
    wo_a: DflyLin, // [og, ol, in]
    wo_b: DflyLin, // [D, og*ol]
    sink: A, // f32 [1, H, 1]
    gate_w: A, // f32 [E, D]
    gate_bias: A, // f32 [1, E]
    shared: [3]DflyLin, // w1 (gate), w3 (up), w2 (down)
    shared_lane: ?exl3.rate_groups.SharedLane = null,
    experts_gu: Bank = .{ .w = none, .s = none }, // fused [E, 2*inter, D] (w1 then w3)
    experts_down: Bank = .{ .w = none, .s = none }, // [E, D, inter]
    experts_stq: ?exl3.Ragged = null, // STQ PAIR1 pair_major ragged bank
};

pub const Dfly2Model = struct {
    gpa: std.mem.Allocator,
    cfg: DflyConfig,
    act: mlx.mlx_dtype,
    s: S,
    dense_bits: u8,
    topk_head: usize = 0,
    rope_yarn_freqs: A, // f32 [rd / 2]
    mtp_fusion: ?MtpFusionW = null,
    layers: []DraftLayerW,
    final_norm: A,
    hc: HiddenCorrW,
    owned: std.ArrayList(A) = .empty,

    pub fn draftCount(self: *const Dfly2Model) u32 {
        return @intCast(self.cfg.draftCount());
    }

    pub fn deinit(self: *Dfly2Model) void {
        for (self.layers) |*ly| {
            if (ly.experts_stq) |*rb| rb.deinit();
        }
        for (self.owned.items) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
        self.owned.deinit(self.gpa);
        if (self.layers.len > 0) self.gpa.free(self.layers);
        self.gpa.destroy(self);
    }

    fn own(self: *Dfly2Model, a: A) !A {
        if (mlx.engine.own_weights) model_mod.ownInPlace(a) catch |e| {
            _ = mlx.mlx_array_free(a);
            return e;
        };
        self.owned.append(self.gpa, a) catch |e| {
            _ = mlx.mlx_array_free(a);
            return e;
        };
        return a;
    }
};

fn fmtKey(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

fn loadStqLinear(dfly: *Dfly2Model, sr: *const ShardReader, base: []const u8) !?dsv41.Stq {
    var bt: [160]u8 = undefined;
    var bu: [160]u8 = undefined;
    var bv: [160]u8 = undefined;
    const tname = fmtKey(&bt, "{s}.trellis", .{base});
    const tr_e = sr.get(tname) orelse return null;
    const dec = dfly.cfg.drafter_dec orelse {
        log.err("[dfly2] {s}.trellis present but config.json has no drafter_quant\n", .{base});
        return error.InvalidDfly2Config;
    };
    const uname = fmtKey(&bu, "{s}.suh", .{base});
    const vname = fmtKey(&bv, "{s}.svh", .{base});
    const su_e = sr.get(uname) orelse return error.MissingDfly2Tensor;
    const sv_e = sr.get(vname) orelse return error.MissingDfly2Tensor;
    const one = tr_e.rank == 3;
    if ((!one and tr_e.rank != 4) or tr_e.dtype != .u16 or su_e.dtype != .f16 or sv_e.dtype != .f16) {
        log.err("[dfly2] {s} is not a valid STQ trellis bank\n", .{base});
        return error.InvalidDfly2Config;
    }
    const t4: [4]c_int = if (one)
        .{ 1, ci(tr_e.shape[0]), ci(tr_e.shape[1]), ci(tr_e.shape[2]) }
    else
        .{ ci(tr_e.shape[0]), ci(tr_e.shape[1]), ci(tr_e.shape[2]), ci(tr_e.shape[3]) };
    const g: c_int = t4[0];
    const in_dim: c_int = t4[1] * 16;
    const out_dim: c_int = t4[2] * 16;
    if (exl3.format.kFromPackedDim(@intCast(t4[3])) == null) {
        log.err("[dfly2] {s} has unsupported trellis packed dim {d}\n", .{ base, t4[3] });
        return error.InvalidDfly2Config;
    }
    const trellis = try dfly.own(try sr.loadArrayAs(tname, dfly.s, null, &t4, true));
    const suh = try dfly.own(try sr.loadArrayAs(uname, dfly.s, null, &.{ g, in_dim }, true));
    const svh = try dfly.own(try sr.loadArrayAs(vname, dfly.s, null, &.{ g, out_dim }, true));
    return .{
        .dec = dec,
        .geo = if (one) try exl3.linear.Geo.get(trellis, null, .{}) else null,
        .p = .{ .trellis = trellis, .suh = suh, .svh = svh },
    };
}

fn loadLinear(dfly: *Dfly2Model, sr: *const ShardReader, base: []const u8, allow_quant: bool) !DflyLin {
    if (try loadStqLinear(dfly, sr, base)) |q| return .{ .w = none, .stq = q };
    var wb: [160]u8 = undefined;
    const name = fmtKey(&wb, "{s}.weight", .{base});
    const raw = try sr.loadArray(name, dfly.s, dfly.act);
    if (allow_quant and (dfly.dense_bits == 4 or dfly.dense_bits == 8)) {
        const sh = mlx.getShape(raw);
        const last = sh[sh.len - 1];
        if (last >= 64 and @mod(last, 64) == 0) {
            defer _ = mlx.mlx_array_free(raw);
            const host = mlx.engine.enter(dfly.s);
            defer host.end();
            var vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_quantize(
                &vec,
                raw,
                mlx.mlx_optional_int.some(64),
                mlx.mlx_optional_int.some(dfly.dense_bits),
                "affine",
                none,
                dfly.s,
            ));
            var t: [3]A = .{ none, none, none };
            for (0..3) |i| {
                t[i] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(&t[i], vec, i));
            }
            try evalAll(&t);
            return .{
                .w = try dfly.own(t[0]),
                .s = try dfly.own(t[1]),
                .b = try dfly.own(t[2]),
                .bits = dfly.dense_bits,
                .group_size = 64,
            };
        }
    }
    return .{ .w = try dfly.own(raw) };
}

fn loadGroupedWoA(dfly: *Dfly2Model, sr: *const ShardReader, base: []const u8, og: usize, ol: usize) !DflyLin {
    if (try loadStqLinear(dfly, sr, base)) |q| return .{ .w = none, .stq = q };
    var wb: [160]u8 = undefined;
    const name = fmtKey(&wb, "{s}.weight", .{base});
    const raw = try sr.loadArray(name, dfly.s, dfly.act);
    defer _ = mlx.mlx_array_free(raw);
    const sh = mlx.getShape(raw);
    const in_dim: usize = @intCast(sh[sh.len - 1]);
    var reshaped = mlx.mlx_array_new();
    var keep_reshaped = true;
    errdefer if (keep_reshaped) {
        _ = mlx.mlx_array_free(reshaped);
    };
    const host = mlx.engine.enter(dfly.s);
    defer host.end();
    try mlx.check(mlx.mlx_reshape(&reshaped, raw, &[_]c_int{ ci(og), ci(ol), ci(in_dim) }, 3, dfly.s));
    try mlx.check(mlx.mlx_array_eval(reshaped));

    if (dfly.dense_bits == 4 or dfly.dense_bits == 8) {
        if (in_dim >= 64 and in_dim % 64 == 0) {
            keep_reshaped = false;
            defer _ = mlx.mlx_array_free(reshaped);
            var vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_quantize(
                &vec,
                reshaped,
                mlx.mlx_optional_int.some(64),
                mlx.mlx_optional_int.some(dfly.dense_bits),
                "affine",
                none,
                dfly.s,
            ));
            var t: [3]A = .{ none, none, none };
            for (0..3) |i| {
                t[i] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(&t[i], vec, i));
            }
            try evalAll(&t);
            return .{
                .w = try dfly.own(t[0]),
                .s = try dfly.own(t[1]),
                .b = try dfly.own(t[2]),
                .bits = dfly.dense_bits,
                .group_size = 64,
            };
        }
    }
    return .{ .w = try dfly.own(reshaped) };
}

fn loadHc(dfly: *Dfly2Model, sr: *const ShardReader, layer_pfx: []const u8, li: usize, comptime which: []const u8) !HcW {
    var nb: [128]u8 = undefined;
    const fn_w = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.{d}.hc_{s}_fn", .{ layer_pfx, li, which }), dfly.s, .float32));
    const scale = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.{d}.hc_{s}_scale", .{ layer_pfx, li, which }), dfly.s, .float32));
    const base_raw = try sr.loadArray(fmtKey(&nb, "{s}.{d}.hc_{s}_base", .{ layer_pfx, li, which }), dfly.s, .float32);
    defer _ = mlx.mlx_array_free(base_raw);
    var sc = Scope.plain(dfly.gpa, dfly.s);
    defer sc.deinit();
    const base = try sc.reshape(base_raw, &.{ci(mlx.mlx_array_size(base_raw))});
    try evalAll(&.{base});
    return .{
        .fn_w = fn_w,
        .scale = scale,
        .base = try dfly.own(sc.out(base)),
    };
}

/// Load a draft layer's STQ routed experts (`{layer_pfx}.{li}.mlp.switch_mlp.{gate,up,down}_proj[.gN].{trellis_pm|trellis,suh,svh}`).
fn loadStqExperts(dfly: *Dfly2Model, sr: *const ShardReader, layer_pfx: []const u8, li: usize, n_experts: usize) !exl3.Ragged {
    if (dfly.cfg.experts_dec == null) {
        log.err("[dfly2] layer {d} has STQ experts but config.json has no drafter_experts_quant\n", .{li});
        return error.InvalidDfly2Config;
    }
    const max_groups = exl3.group_layout.max_groups;
    var banks: [max_groups]exl3.Bank = undefined;
    var tmp: [max_groups][9]A = @splat(@splat(none));
    defer for (&tmp) |*g| for (g) |*a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
        a.* = none;
    };

    var pb: [160]u8 = undefined;
    const major = sr.get(fmtKey(&pb, "{s}.{d}.mlp.switch_mlp.gate_proj.g0.trellis_pm", .{ layer_pfx, li })) != null or
        sr.get(fmtKey(&pb, "{s}.{d}.mlp.switch_mlp.gate_proj.trellis_pm", .{ layer_pfx, li })) != null;
    const order: exl3.format.TileOrder = if (major) .pair_major else .pack;
    const leaves = [3][]const u8{ if (major) "trellis_pm" else "trellis", "suh", "svh" };
    const grouped = sr.get(fmtKey(&pb, "{s}.{d}.mlp.switch_mlp.gate_proj.g0.{s}", .{ layer_pfx, li, leaves[0] })) != null;

    var count: usize = 0;
    while (count < max_groups) : (count += 1) {
        if (grouped and sr.get(fmtKey(&pb, "{s}.{d}.mlp.switch_mlp.gate_proj.g{d}.{s}", .{ layer_pfx, li, count, leaves[0] })) == null) break;
        if (!grouped and count == 1) break;
        var gtag: [16]u8 = undefined;
        const tag = if (grouped) fmtKey(&gtag, ".g{d}", .{count}) else "";
        var slot_i: usize = 0;
        inline for (.{ "gate", "up", "down" }) |pn| {
            var parts: [3]A = undefined;
            for (leaves, 0..) |part, pi| {
                const name = fmtKey(&pb, "{s}.{d}.mlp.switch_mlp." ++ pn ++ "_proj{s}.{s}", .{ layer_pfx, li, tag, part });
                const arr = try sr.loadArrayAs(name, dfly.s, null, null, false);
                tmp[count][slot_i] = arr;
                slot_i += 1;
                parts[pi] = arr;
            }
            @field(banks[count], pn) = .{ .trellis = parts[0], .suh = parts[1], .svh = parts[2] };
        }
    }
    if (count == 0) return error.MissingDfly2Tensor;

    const drop_group = struct {
        fn run(raw: ?*anyopaque, g: usize) void {
            const arrs: *[max_groups][9]A = @ptrCast(@alignCast(raw.?));
            for (&arrs[g]) |*a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a.*);
                a.* = none;
            };
        }
    };
    var rb = try owned_mod.raggedOwned(dfly.s, banks[0..count], order, .{ .ctx = &tmp, .run = drop_group.run });
    errdefer rb.deinit();
    if (rb.experts != n_experts or rb.hidden != dfly.cfg.hidden_size or rb.inter != dfly.cfg.moe_intermediate_size) {
        log.err("[dfly2] layer {d} STQ experts are {d} of {d}x{d}, expected {d} of {d}x{d}\n", .{
            li, rb.experts, rb.hidden, rb.inter, n_experts, dfly.cfg.hidden_size, dfly.cfg.moe_intermediate_size,
        });
        return error.InvalidDfly2Config;
    }
    try evalAll(&rb.storage());
    return rb;
}

const FusedExperts = struct {
    gu: Bank,
    down: Bank,
};

/// Load a draft layer's routed experts into fused `gu` (`[E, 2*inter, D]`) and `down` (`[E, D, inter]`) banks.
/// Supports both MXFP4 (`I8` codes + `F8_E8M0` `.scale`, bit-identical to MLX `mxfp4`) and dense f32/bf16 (oracle test).
fn loadExperts(dfly: *Dfly2Model, sr: *const ShardReader, li: usize, n_experts: usize) !FusedExperts {
    const gpa = dfly.gpa;
    const d = dfly.cfg.hidden_size;
    const inter = dfly.cfg.moe_intermediate_size;
    var nb: [128]u8 = undefined;
    const e0_w1 = sr.get(fmtKey(&nb, "model.layers.{d}.ffn.experts.0.w1.weight", .{li})) orelse return error.MissingDfly2Tensor;
    const is_mxfp4 = e0_w1.dtype == .i8;

    const host = mlx.engine.enter(dfly.s);
    defer host.end();

    if (is_mxfp4) {
        // Direct-buffer fused [w1; w3] MXFP4 stack: cuts 9 -> 6 gather_qmm calls/draft and halves input reads.
        const gu_w_half = inter * (d / 2);
        const gu_s_half = inter * (d / 32);
        const gu_w_buf = try gpa.alignedAlloc(u8, .@"16", n_experts * 2 * gu_w_half);
        defer gpa.free(gu_w_buf);
        const gu_s_buf = try gpa.alignedAlloc(u8, .@"16", n_experts * 2 * gu_s_half);
        defer gpa.free(gu_s_buf);
        var kb: [128]u8 = undefined;
        for (0..n_experts) |ei| {
            const w1e = sr.get(fmtKey(&kb, "model.layers.{d}.ffn.experts.{d}.w1.weight", .{ li, ei })) orelse return error.MissingDfly2Tensor;
            const s1e = sr.get(fmtKey(&kb, "model.layers.{d}.ffn.experts.{d}.w1.scale", .{ li, ei })) orelse return error.MissingDfly2Tensor;
            const w3e = sr.get(fmtKey(&kb, "model.layers.{d}.ffn.experts.{d}.w3.weight", .{ li, ei })) orelse return error.MissingDfly2Tensor;
            const s3e = sr.get(fmtKey(&kb, "model.layers.{d}.ffn.experts.{d}.w3.scale", .{ li, ei })) orelse return error.MissingDfly2Tensor;
            try sr.readRawInto(w1e, gu_w_buf[(ei * 2) * gu_w_half ..][0..gu_w_half]);
            try sr.readRawInto(s1e, gu_s_buf[(ei * 2) * gu_s_half ..][0..gu_s_half]);
            try sr.readRawInto(w3e, gu_w_buf[(ei * 2 + 1) * gu_w_half ..][0..gu_w_half]);
            try sr.readRawInto(s3e, gu_s_buf[(ei * 2 + 1) * gu_s_half ..][0..gu_s_half]);
        }
        const gu_w = try mlx.newData(gu_w_buf.ptr, &[_]c_int{ ci(n_experts), ci(2 * inter), ci(d / 8) }, .uint32);
        var gu_w_owned = false;
        errdefer if (!gu_w_owned) {
            _ = mlx.mlx_array_free(gu_w);
        };
        const gu_s = try mlx.newData(gu_s_buf.ptr, &[_]c_int{ ci(n_experts), ci(2 * inter), ci(d / 32) }, .uint8);
        var gu_s_owned = false;
        errdefer if (!gu_s_owned) {
            _ = mlx.mlx_array_free(gu_s);
        };
        try evalAll(&.{ gu_w, gu_s });
        _ = try dfly.own(gu_w);
        gu_w_owned = true;
        _ = try dfly.own(gu_s);
        gu_s_owned = true;

        const dn_w_row = d * (inter / 2);
        const dn_s_row = d * (inter / 32);
        const dn_w_buf = try gpa.alignedAlloc(u8, .@"16", n_experts * dn_w_row);
        defer gpa.free(dn_w_buf);
        const dn_s_buf = try gpa.alignedAlloc(u8, .@"16", n_experts * dn_s_row);
        defer gpa.free(dn_s_buf);
        for (0..n_experts) |ei| {
            const w2e = sr.get(fmtKey(&kb, "model.layers.{d}.ffn.experts.{d}.w2.weight", .{ li, ei })) orelse return error.MissingDfly2Tensor;
            const s2e = sr.get(fmtKey(&kb, "model.layers.{d}.ffn.experts.{d}.w2.scale", .{ li, ei })) orelse return error.MissingDfly2Tensor;
            try sr.readRawInto(w2e, dn_w_buf[ei * dn_w_row ..][0..dn_w_row]);
            try sr.readRawInto(s2e, dn_s_buf[ei * dn_s_row ..][0..dn_s_row]);
        }
        const dn_w = try mlx.newData(dn_w_buf.ptr, &[_]c_int{ ci(n_experts), ci(d), ci(inter / 8) }, .uint32);
        var dn_w_owned = false;
        errdefer if (!dn_w_owned) {
            _ = mlx.mlx_array_free(dn_w);
        };
        const dn_s = try mlx.newData(dn_s_buf.ptr, &[_]c_int{ ci(n_experts), ci(d), ci(inter / 32) }, .uint8);
        var dn_s_owned = false;
        errdefer if (!dn_s_owned) {
            _ = mlx.mlx_array_free(dn_s);
        };
        try evalAll(&.{ dn_w, dn_s });
        _ = try dfly.own(dn_w);
        dn_w_owned = true;
        _ = try dfly.own(dn_s);
        dn_s_owned = true;

        return .{
            .gu = .{ .w = gu_w, .s = gu_s },
            .down = .{ .w = dn_w, .s = dn_s },
        };
    }

    // Dense experts (oracle fixture in f32/bf16)
    var sc = Scope.plain(gpa, dfly.s);
    defer sc.deinit();
    const gu_items = try gpa.alloc(A, n_experts);
    defer gpa.free(gu_items);
    const dn_items = try gpa.alloc(A, n_experts);
    defer gpa.free(dn_items);
    var kb: [128]u8 = undefined;
    for (0..n_experts) |ei| {
        const w1 = try sc.keep(try sr.loadArray(fmtKey(&kb, "model.layers.{d}.ffn.experts.{d}.w1.weight", .{ li, ei }), dfly.s, dfly.act));
        const w3 = try sc.keep(try sr.loadArray(fmtKey(&kb, "model.layers.{d}.ffn.experts.{d}.w3.weight", .{ li, ei }), dfly.s, dfly.act));
        gu_items[ei] = try sc.concat(&.{ w1, w3 }, 0);
        dn_items[ei] = try sc.keep(try sr.loadArray(fmtKey(&kb, "model.layers.{d}.ffn.experts.{d}.w2.weight", .{ li, ei }), dfly.s, dfly.act));
    }
    const gu_stacked = try sc.stack(gu_items, 0);
    const dn_stacked = try sc.stack(dn_items, 0);
    try evalAll(&.{ gu_stacked, dn_stacked });
    return .{
        .gu = .{ .w = try dfly.own(sc.out(gu_stacked)), .s = none },
        .down = .{ .w = try dfly.own(sc.out(dn_stacked)), .s = none },
    };
}

pub fn loadFromDir(gpa: std.mem.Allocator, dir_path: []const u8, s: S, act: mlx.mlx_dtype, dense_bits: u8) !*Dfly2Model {
    const cfg = try parseConfigFile(gpa, dir_path);
    var sr = try ShardReader.open(gpa, dir_path);
    defer sr.deinit();
    const dfly = try loadFromReader(gpa, &cfg, &sr, s, act, dense_bits);
    dfly.topk_head = topkHeadFromEnv();
    log.info("[dfly2] loaded {s} ({d} layers, stq={}, top_k={d}, target_kv={any}, block_size={d} -> {d} drafts, dense_bits={d}, topk_head={d})\n", .{
        dir_path, cfg.n_layers, cfg.experts_dec != null, cfg.top_k, cfg.target_kv_layers[0..cfg.n_layers], cfg.block_size, cfg.draftCount(), dense_bits, dfly.topk_head,
    });
    return dfly;
}

pub fn loadFromReader(gpa: std.mem.Allocator, cfg: *const DflyConfig, sr: *const ShardReader, s: S, act: mlx.mlx_dtype, dense_bits: u8) !*Dfly2Model {
    const dfly = try gpa.create(Dfly2Model);
    dfly.* = .{
        .gpa = gpa,
        .cfg = cfg.*,
        .act = act,
        .s = s,
        .dense_bits = dense_bits,
        .rope_yarn_freqs = none,
        .layers = &.{},
        .final_norm = none,
        .hc = undefined,
    };
    errdefer dfly.deinit();

    // YaRN RoPE inverse frequencies (shared by draft layers and attentive correction)
    {
        var freqs: [256]f32 = undefined;
        const half = cfg.rope_head_dim / 2;
        qat_mod.invFreqs(freqs[0..half], cfg.rope_head_dim, cfg.rope_orig_seq_len, cfg.rope_theta, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow);
        const host = mlx.engine.enter(s);
        defer host.end();
        dfly.rope_yarn_freqs = try dfly.own(try mlx.newData(&freqs, &[_]c_int{ci(half)}, .float32));
        try evalAll(&.{dfly.rope_yarn_freqs});
    }

    const is_dfly_pfx = sr.get("dfly.final_norm.weight") != null;
    const root_pfx: []const u8 = if (is_dfly_pfx) "dfly" else "model";
    const layer_pfx: []const u8 = if (is_dfly_pfx) "dfly" else "model.layers";
    var nb: [160]u8 = undefined;

    // 1. MTP fusion (`slot0`)
    const has_mtp_fusion = sr.get(fmtKey(&nb, "{s}.mtp_fusion.eh_proj.weight", .{root_pfx})) != null or
        sr.get(fmtKey(&nb, "{s}.mtp_fusion.eh_proj.trellis", .{root_pfx})) != null;
    if (cfg.mtp_fusion_slot0 and has_mtp_fusion) {
        const gate_raw = try sr.loadArray(fmtKey(&nb, "{s}.mtp_fusion.gate", .{root_pfx}), s, act);
        defer _ = mlx.mlx_array_free(gate_raw);
        var sc = Scope.plain(gpa, s);
        defer sc.deinit();
        const gate = try sc.reshape(gate_raw, &.{ 1, ci(cfg.hidden_size) });
        try evalAll(&.{gate});
        dfly.mtp_fusion = .{
            .enorm = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.mtp_fusion.enorm.weight", .{root_pfx}), s, act)),
            .hnorm = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.mtp_fusion.hnorm.weight", .{root_pfx}), s, act)),
            .eh_proj = try loadLinear(dfly, sr, fmtKey(&nb, "{s}.mtp_fusion.eh_proj", .{root_pfx}), true),
            .gate = try dfly.own(sc.out(gate)),
        };
    }

    // 2. Draft layers
    dfly.layers = try gpa.alloc(DraftLayerW, cfg.n_layers);
    @memset(dfly.layers, std.mem.zeroes(DraftLayerW));
    for (0..cfg.n_layers) |li| {
        const sink_raw = try sr.loadArray(fmtKey(&nb, "{s}.{d}.attn.attn_sink", .{ layer_pfx, li }), s, .float32);
        defer _ = mlx.mlx_array_free(sink_raw);
        const gate_w = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.{d}.ffn.gate.weight", .{ layer_pfx, li }), s, .float32));
        const n_experts = dim(gate_w, 0);
        const gate_bias_raw = try sr.loadArray(fmtKey(&nb, "{s}.{d}.ffn.gate.bias", .{ layer_pfx, li }), s, .float32);
        defer _ = mlx.mlx_array_free(gate_bias_raw);

        var sc = Scope.plain(gpa, s);
        defer sc.deinit();
        const sink = try sc.reshape(sink_raw, &.{ 1, ci(cfg.num_heads), 1 });
        const gate_bias = try sc.reshape(gate_bias_raw, &.{ 1, ci(n_experts) });
        try evalAll(&.{ sink, gate_bias });

        const shared: [3]DflyLin = .{
            try loadLinear(dfly, sr, fmtKey(&nb, "{s}.{d}.ffn.shared_experts.w1", .{ layer_pfx, li }), true),
            try loadLinear(dfly, sr, fmtKey(&nb, "{s}.{d}.ffn.shared_experts.w3", .{ layer_pfx, li }), true),
            try loadLinear(dfly, sr, fmtKey(&nb, "{s}.{d}.ffn.shared_experts.w2", .{ layer_pfx, li }), true),
        };
        const shared_lane: ?exl3.rate_groups.SharedLane = if (shared[0].stq != null and shared[1].stq != null and shared[2].stq != null)
            exl3.rate_groups.SharedLane.of(.{ .gate = shared[0].stq.?.p, .up = shared[1].stq.?.p, .down = shared[2].stq.?.p })
        else
            null;

        const has_stq_exp = sr.get(fmtKey(&nb, "{s}.{d}.mlp.switch_mlp.gate_proj.g0.trellis_pm", .{ layer_pfx, li })) != null or
            sr.get(fmtKey(&nb, "{s}.{d}.mlp.switch_mlp.gate_proj.trellis_pm", .{ layer_pfx, li })) != null or
            sr.get(fmtKey(&nb, "{s}.{d}.mlp.switch_mlp.gate_proj.g0.trellis", .{ layer_pfx, li })) != null or
            sr.get(fmtKey(&nb, "{s}.{d}.mlp.switch_mlp.gate_proj.trellis", .{ layer_pfx, li })) != null;

        var exp_gu: Bank = .{ .w = none, .s = none };
        var exp_down: Bank = .{ .w = none, .s = none };
        var exp_stq: ?exl3.Ragged = null;
        if (has_stq_exp) {
            exp_stq = try loadStqExperts(dfly, sr, layer_pfx, li, n_experts);
        } else {
            const exp = try loadExperts(dfly, sr, li, n_experts);
            exp_gu = exp.gu;
            exp_down = exp.down;
        }

        dfly.layers[li] = .{
            .attn_norm = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.{d}.attn_norm.weight", .{ layer_pfx, li }), s, act)),
            .ffn_norm = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.{d}.ffn_norm.weight", .{ layer_pfx, li }), s, act)),
            .q_norm = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.{d}.attn.q_norm.weight", .{ layer_pfx, li }), s, act)),
            .kv_norm = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.{d}.attn.kv_norm.weight", .{ layer_pfx, li }), s, act)),
            .hc_attn = try loadHc(dfly, sr, layer_pfx, li, "attn"),
            .hc_ffn = try loadHc(dfly, sr, layer_pfx, li, "ffn"),
            .wq_a = try loadLinear(dfly, sr, fmtKey(&nb, "{s}.{d}.attn.wq_a", .{ layer_pfx, li }), true),
            .wq_b = try loadLinear(dfly, sr, fmtKey(&nb, "{s}.{d}.attn.wq_b", .{ layer_pfx, li }), true),
            .wkv = try loadLinear(dfly, sr, fmtKey(&nb, "{s}.{d}.attn.wkv", .{ layer_pfx, li }), true),
            .wo_a = try loadGroupedWoA(dfly, sr, fmtKey(&nb, "{s}.{d}.attn.wo_a", .{ layer_pfx, li }), cfg.o_groups, cfg.o_lora_rank),
            .wo_b = try loadLinear(dfly, sr, fmtKey(&nb, "{s}.{d}.attn.wo_b", .{ layer_pfx, li }), true),
            .sink = try dfly.own(sc.out(sink)),
            .gate_w = gate_w,
            .gate_bias = try dfly.own(sc.out(gate_bias)),
            .shared = shared,
            .shared_lane = shared_lane,
            .experts_gu = exp_gu,
            .experts_down = exp_down,
            .experts_stq = exp_stq,
        };
    }

    // 3. Final norm + hidden_correction + DSV41AttentiveCorrection
    dfly.final_norm = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.final_norm.weight", .{root_pfx}), s, act));

    const ac_sink_raw = try sr.loadArray(fmtKey(&nb, "{s}.hidden_correction.attention.attn_sink", .{root_pfx}), s, .float32);
    defer _ = mlx.mlx_array_free(ac_sink_raw);
    const ac_bsink_raw = try sr.loadArray(fmtKey(&nb, "{s}.hidden_correction.attention.block_sink", .{root_pfx}), s, .float32);
    defer _ = mlx.mlx_array_free(ac_bsink_raw);
    const rel_raw = try sr.loadArray(fmtKey(&nb, "{s}.hidden_correction.attention.block_rel_bias", .{root_pfx}), s, .float32);
    defer _ = mlx.mlx_array_free(rel_raw);
    const bg_bias_raw = try sr.loadArray(fmtKey(&nb, "{s}.hidden_correction.attention.block_gate_bias", .{root_pfx}), s, .float32);
    defer _ = mlx.mlx_array_free(bg_bias_raw);

    var sc = Scope.plain(gpa, s);
    defer sc.deinit();
    const ac_sink = try sc.reshape(ac_sink_raw, &.{ 1, ci(cfg.num_heads), 1 });
    const ac_bsink = try sc.reshape(ac_bsink_raw, &.{ 1, ci(cfg.num_heads), 1 });
    try evalAll(&.{ ac_sink, ac_bsink });

    var rel_slots: [MAX_BLOCK_SLOTS]A = @splat(none);
    var gbias_slots: [MAX_BLOCK_SLOTS]A = @splat(none);
    for (1..cfg.block_size) |slot| {
        var back_ids: [MAX_BLOCK_SLOTS]i32 = undefined;
        for (0 .. slot + 1) |j| back_ids[j] = @intCast(slot - j);
        const took = try sc.reshape(try sc.take(rel_raw, try sc.ints(back_ids[0 .. slot + 1], &.{ci(slot + 1)}), 1), &.{ 1, ci(cfg.num_heads), ci(slot + 1) });
        const gb_sl = try sc.reshape(try sc.slice(bg_bias_raw, 1, slot, slot + 1), &.{ 1, ci(cfg.num_heads) });
        try evalAll(&.{ took, gb_sl });
        rel_slots[slot] = try dfly.own(sc.out(took));
        gbias_slots[slot] = try dfly.own(sc.out(gb_sl));
    }

    dfly.hc = .{
        .hidden_norm = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.hidden_correction.hidden_norm.weight", .{root_pfx}), s, act)),
        .embed_norm = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.hidden_correction.embed_norm.weight", .{root_pfx}), s, act)),
        .gate_proj = try loadLinear(dfly, sr, fmtKey(&nb, "{s}.hidden_correction.gate_proj", .{root_pfx}), true),
        .up_proj = try loadLinear(dfly, sr, fmtKey(&nb, "{s}.hidden_correction.up_proj", .{root_pfx}), true),
        .down_proj = try loadLinear(dfly, sr, fmtKey(&nb, "{s}.hidden_correction.down_proj", .{root_pfx}), true),
        .attn = .{
            .q_in = try loadLinear(dfly, sr, fmtKey(&nb, "{s}.hidden_correction.attention.q_in", .{root_pfx}), true),
            .q_norm = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.hidden_correction.attention.q_norm.weight", .{root_pfx}), s, act)),
            .wq_b = try loadLinear(dfly, sr, fmtKey(&nb, "{s}.hidden_correction.attention.wq_b", .{root_pfx}), true),
            .kv_in = try loadLinear(dfly, sr, fmtKey(&nb, "{s}.hidden_correction.attention.kv_in", .{root_pfx}), true),
            .kv_norm = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.hidden_correction.attention.kv_norm.weight", .{root_pfx}), s, act)),
            .wo_a = try loadGroupedWoA(dfly, sr, fmtKey(&nb, "{s}.hidden_correction.attention.wo_a", .{root_pfx}), cfg.o_groups, cfg.o_lora_rank),
            .wo_b = try loadLinear(dfly, sr, fmtKey(&nb, "{s}.hidden_correction.attention.wo_b", .{root_pfx}), true),
            .attn_sink = try dfly.own(sc.out(ac_sink)),
            .block_sink = try dfly.own(sc.out(ac_bsink)),
            .block_rel_bias = rel_slots,
            .block_gate_w = try dfly.own(try sr.loadArray(fmtKey(&nb, "{s}.hidden_correction.attention.block_gate.weight", .{root_pfx}), s, act)),
            .block_gate_bias = gbias_slots,
        },
    };
    return dfly;
}

// ── Forward primitives ────────────────────────────────────────────────────

const CtxKeys = struct {
    keys: A = none, // [K_ctx, hd] act
    mask: A = none, // [1, 1, K_ctx] bool (or none when all valid)
};

/// Build two-segment context keys `[comp_global[valid_picks], win[n - window .. n]]` (NOT deduplicated).
/// Handles both packed FP4 and dense compressed stores via `Rows.gather`.
fn buildContextKeys(sc: *Scope, m: *const Model, st: *const State, dfly: *const Dfly2Model, li: usize) !CtxKeys {
    const cfg = &dfly.cfg;
    const n = st.n;
    if (n == 0) return .{};

    const kv_l = cfg.target_kv_layers[li];
    const idx_l = cfg.target_index_layers[li];
    if (kv_l >= m.cfg.layers) return .{};
    const kv_src: ?usize = blk: {
        var j = kv_l + 1;
        while (j > 0) : (j -= 1) if (m.cfg.isKvSource(j - 1)) break :blk j - 1;
        break :blk null;
    };

    var parts: [2]A = undefined;
    var masks: [2]A = undefined;
    var np: usize = 0;
    var any_mask = false;

    // Segment 1: global compressed keys selected by target layer's top-k picks
    if (kv_src) |src_l| {
        if (idx_l < cfg_mod.max_layers and st.dfly_topk[idx_l].ctx != null) {
            if (st.layers[src_l].comp) |*r| {
                const avail = r.used;
                if (avail > 0) {
                    const picks = try sc.reshape(st.dfly_topk[idx_l], &.{-1}); // [K] int32
                    const k_len = dim(picks, 0);
                    const ge0 = try sc.ge(picks, try sc.i(0));
                    const lt_n = try sc.lt(picks, try sc.i(ci(avail)));
                    const valid = try sc.op2(mlx.mlx_logical_and, ge0, lt_n);
                    const safe_idx = try sc.where(valid, picks, try sc.i(0));
                    const comp_gathered = try r.gatherPub(sc, safe_idx); // [K, hd]
                    parts[np] = try sc.astype(comp_gathered, dfly.act);
                    masks[np] = try sc.reshape(valid, &.{ 1, 1, ci(k_len) });
                    np += 1;
                    any_mask = true;
                }
            }
        }
    }

    // Segment 2: local sliding window keys [n - win .. n)
    const win_len = @min(cfg.sliding_window, n);
    if (win_len > 0) {
        const win = try st.layers[kv_l].win.readPub(sc, n - win_len, n);
        parts[np] = try sc.astype(win, dfly.act);
        masks[np] = try sc.keep(blk: {
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&o, &[_]c_int{ 1, 1, ci(win_len) }, 3, .bool_, sc.s));
            break :blk o;
        });
        np += 1;
    }

    if (np == 0) return .{};
    const keys = if (np == 1) parts[0] else try sc.concat(parts[0..np], 0);
    const mask = if (!any_mask) none else if (np == 1) masks[0] else try sc.concat(masks[0..np], 2);
    return .{ .keys = keys, .mask = mask };
}

/// Sink-augmented latent attention in f32: `q` `[B, H, hd]`, `keys` `[K, hd]`, `mask` `[1, 1, K]` bool or none, `sink` `[1, H, 1]`.
fn latentAttnF32(sc: *Scope, q: A, keys: A, mask: A, sink: A, scale: f32) !A {
    const qf = try sc.astype(q, .float32);
    const kf = try sc.astype(keys, .float32);
    var logits = try sc.mul(try sc.matmul(qf, try sc.t2(kf)), try sc.f(scale));
    if (mask.ctx != null) {
        logits = try sc.where(mask, logits, try sc.f(-std.math.inf(f32)));
    }
    const mx = try sc.maximum(try sc.max(logits, -1, true), sink);
    const p = try sc.op1(mlx.mlx_exp, try sc.sub(logits, mx));
    const denom = try sc.add(try sc.sum(p, -1, true), try sc.op1(mlx.mlx_exp, try sc.sub(sink, mx)));
    return sc.div(try sc.matmul(p, kf), denom);
}

/// mHC mixes (`pre`, `post`, `comb`) via fused `qat_mod.hcSplit` Metal kernel (works on MLX & Sushi Cooler,
/// replacing ~120 unfused Sinkhorn ops per call with 1 fused kernel dispatch).
fn hcMixes(sc: *Scope, cfg: *const DflyConfig, x: A, hc: *const HcW) !qat_mod.Split {
    const L = dim(x, 0);
    const h = cfg.hc_mult;
    const flat = try sc.reshape(try sc.astype(x, .float32), &.{ ci(L), ci(h * cfg.hidden_size) });
    const rs = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, flat), -1, true), try sc.f(cfg.rms_norm_eps)));
    const mixes = try sc.mul(try sc.matmul(flat, try sc.t2(hc.fn_w)), rs);
    return qat_mod.hcSplit(sc, mixes, hc.scale, hc.base, @intCast(cfg.hc_sinkhorn_iters), cfg.hc_eps);
}

/// Grouped output projection `wo_a` -> `wo_b` on un-roped heads `[L, H, hd]`.
fn attnOutRoped(sc: *Scope, cfg: *const DflyConfig, wo_a: *const DflyLin, wo_b: *const DflyLin, o: A) !A {
    const L = dim(o, 0);
    const og = cfg.o_groups;
    const gin = cfg.num_heads * cfg.head_dim / og;
    const grouped = try sc.transpose(try sc.reshape(o, &.{ ci(L), ci(og), ci(gin) }), &.{ 1, 0, 2 }); // [og, L, gin]
    const oa = try wo_a.applyGrouped(sc, grouped); // [og, L, ol]
    const mid = try sc.reshape(try sc.transpose(oa, &.{ 1, 0, 2 }), &.{ ci(L), ci(og * cfg.o_lora_rank) });
    return wo_b.apply(sc, mid);
}

/// Route `h` `[L, D]` through `gate_w` `[E, D]` + `gate_bias` `[1, E]` (sqrt-softplus, normalized top-k, scaled).
fn routeLayer(sc: *Scope, cfg: *const DflyConfig, ly: *const DraftLayerW, h: A) !struct { idx: A, wts: A } {
    const logits = try sc.matmul(try sc.astype(h, .float32), try sc.t2(ly.gate_w));
    // sqrt(softplus(x)) = sqrt(log1p(exp(x))) = sqrt(logaddexp(0, x))
    const sp = try sc.op2(mlx.mlx_logaddexp, try sc.f(0.0), logits);
    const scores = try sc.op1(mlx.mlx_sqrt, sp);
    const biased = try sc.add(scores, ly.gate_bias);
    const idx = try sc.topkIdx(biased, cfg.top_k); // [L, top_k]
    var wts = try sc.takeAlong(scores, idx, -1); // [L, top_k]
    if (cfg.top_k > 1) {
        const denom = try sc.add(try sc.sum(wts, -1, true), try sc.f(1e-20));
        wts = try sc.div(wts, denom);
    }
    wts = try sc.mul(wts, try sc.f(cfg.routed_scaling_factor));
    return .{ .idx = idx, .wts = wts };
}

/// One DFly2 draft layer over block `x` (`[B, hc, D]`) at positions `[pos0, pos0 + B)`.
fn draftLayer(sc: *Scope, m: *const Model, dfly: *const Dfly2Model, li: usize, x: A, pre: *A, pos: A, ctx: CtxKeys) !A {
    const ly = &dfly.layers[li];
    const cfg = &dfly.cfg;
    const B = dim(x, 0);
    const hd = cfg.head_dim;
    const rd = cfg.rope_head_dim;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    // 1. mHC pre-norm -> MLA attention
    const sp_a = try hcMixes(sc, cfg, x, &ly.hc_attn);
    const ha = try sc.rms(try dsv41.hcCollapse(sc, x, pre.*), ly.attn_norm, cfg.rms_norm_eps);

    const qr = try sc.rms(try ly.wq_a.apply(sc, ha), ly.q_norm, cfg.rms_norm_eps);
    const q_raw = try sc.reshape(try ly.wq_b.apply(sc, qr), &.{ ci(B), ci(cfg.num_heads), ci(hd) });
    const q = try qat_mod.rotate(sc, q_raw, dfly.rope_yarn_freqs, pos, rd, false);

    // Draft block's own latents (NO FP8 QAT round-trip!)
    const kv_normed = try sc.rms(try ly.wkv.apply(sc, ha), ly.kv_norm, cfg.rms_norm_eps);
    const draft_kv = try qat_mod.rotate(sc, kv_normed, dfly.rope_yarn_freqs, pos, rd, false);

    const all_keys = if (ctx.keys.ctx != null) try sc.concat(&.{ ctx.keys, draft_kv }, 0) else draft_kv;
    const all_mask = if (ctx.mask.ctx != null) blk: {
        const d_ok = try sc.keep(blk2: {
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&o, &[_]c_int{ 1, 1, ci(B) }, 3, .bool_, sc.s));
            break :blk2 o;
        });
        break :blk try sc.concat(&.{ ctx.mask, d_ok }, 2);
    } else none;

    const attn_f32 = try latentAttnF32(sc, q, all_keys, all_mask, ly.sink, scale);
    const attn_unroped = try qat_mod.rotate(sc, try sc.astype(attn_f32, dfly.act), dfly.rope_yarn_freqs, pos, rd, true);
    const attn_out = try attnOutRoped(sc, cfg, &ly.wo_a, &ly.wo_b, attn_unroped);

    // 2. mHC expand + FFN pre-norm -> MoE (fused gu + down routed + shared)
    const x1 = try dsv41.hcExpand(sc, m, x, attn_out, sp_a.post, sp_a.comb);
    const sp_f = try hcMixes(sc, cfg, x1, &ly.hc_ffn);
    const hf = try sc.rms(try dsv41.hcCollapse(sc, x1, sp_a.pre), ly.ffn_norm, cfg.rms_norm_eps);

    const r = try routeLayer(sc, cfg, ly, hf);
    if (ly.experts_stq) |*rb| {
        const dec = cfg.experts_dec.?;
        const flat = try sc.reshape(try sc.astype(r.idx, .uint32), &.{ci(B * cfg.top_k)});
        const scores = try sc.reshape(try sc.astype(r.wts, .float32), &.{ci(B * cfg.top_k)});
        try dec.requireTable();
        exl3.kernels.setDecodeParams(dec);
        const lim: c_int = @intFromFloat(cfg.swiglu_limit);
        if (B <= exl3.kernels.DECODE_ROWS_MAX) {
            if (ly.shared[0].stq != null and ly.shared[1].stq != null and ly.shared[2].stq != null) {
                const sq = [3]dsv41.Stq{ ly.shared[0].stq.?, ly.shared[1].stq.?, ly.shared[2].stq.? };
                const se: exl3.rate_groups.SharedExpert = .{
                    .bank = .{ .gate = sq[0].p, .up = sq[1].p, .down = sq[2].p },
                    .dec = sq[0].dec,
                    .lane = if (ly.shared_lane) |*l| l else null,
                };
                const epi: exl3.rate_groups.StreamExpand = .{ .x = x1, .post = sp_f.post, .comb = sp_f.comb };
                if (try exl3.rate_groups.moeDecodeClampedSharedFusedExpand(sc.s, hf, rb, flat, scores, ci(cfg.top_k), .float32, se, lim, epi)) |y_exp| {
                    pre.* = sp_f.pre;
                    return sc.reshape(try sc.keep(y_exp), mlx.getShape(x1));
                }
            }
            const sh_gate = try ly.shared[0].apply(sc, hf);
            const sh_up = try ly.shared[1].apply(sc, hf);
            const sh_act = try sc.astype(try dsv41.clampedSwiglu(sc, sh_gate, sh_up, cfg.swiglu_limit), dfly.act);
            const sh_out = try ly.shared[2].apply(sc, sh_act);
            exl3.kernels.setDecodeParams(dec);
            const ffn_f32 = try sc.reshape(try sc.keep(try exl3.rate_groups.moeDecodeClamped(sc.s, hf, rb, flat, scores, ci(cfg.top_k), .float32, sh_out, null, lim)), &.{ ci(B), ci(cfg.hidden_size) });
            pre.* = sp_f.pre;
            return dsv41.hcExpand(sc, m, x1, try sc.astype(ffn_f32, dfly.act), sp_f.post, sp_f.comb);
        } else {
            const sh_gate = try ly.shared[0].apply(sc, hf);
            const sh_up = try ly.shared[1].apply(sc, hf);
            const sh_act = try sc.astype(try dsv41.clampedSwiglu(sc, sh_gate, sh_up, cfg.swiglu_limit), dfly.act);
            const sh_out = try ly.shared[2].apply(sc, sh_act);
            exl3.kernels.setDecodeParams(dec);
            const ro_f32 = try sc.astype(try sc.keep(try exl3.rate_groups.moePrefillEarly(sc.s, hf, rb, flat, scores, ci(cfg.top_k), lim, null)), .float32);
            const ffn_out = try sc.astype(try sc.add(ro_f32, try sc.astype(sh_out, .float32)), dfly.act);
            pre.* = sp_f.pre;
            return dsv41.hcExpand(sc, m, x1, ffn_out, sp_f.post, sp_f.comb);
        }
    }

    const uidx = try sc.astype(r.idx, .uint32);
    const xe = try sc.reshape(hf, &.{ ci(B), 1, 1, ci(cfg.hidden_size) });
    const gu = try dsv41.gatherQmm(sc, xe, ly.experts_gu, uidx); // [B, k, 1, 2*inter]
    const gate = try sc.slice(gu, -1, 0, cfg.moe_intermediate_size);
    const up = try sc.slice(gu, -1, cfg.moe_intermediate_size, 2 * cfg.moe_intermediate_size);
    const act_ro = try sc.astype(try sc.mul(try dsv41.clampedSwiglu(sc, gate, up, cfg.swiglu_limit), try sc.reshape(r.wts, &.{ ci(B), ci(cfg.top_k), 1, 1 })), dfly.act);
    const dn = try dsv41.gatherQmm(sc, act_ro, ly.experts_down, uidx); // [B, k, 1, D]
    const ro_f32 = try sc.sum(try sc.astype(try sc.reshape(dn, &.{ ci(B), ci(cfg.top_k), ci(cfg.hidden_size) }), .float32), 1, false);

    const sh_gate = try ly.shared[0].apply(sc, hf);
    const sh_up = try ly.shared[1].apply(sc, hf);
    const sh_act = try sc.astype(try dsv41.clampedSwiglu(sc, sh_gate, sh_up, cfg.swiglu_limit), dfly.act);
    const sh_out = try ly.shared[2].apply(sc, sh_act);
    const ffn_out = try sc.astype(try sc.add(ro_f32, try sc.astype(sh_out, .float32)), dfly.act);

    pre.* = sp_f.pre;
    return dsv41.hcExpand(sc, m, x1, ffn_out, sp_f.post, sp_f.comb);
}

pub const GraphOut = struct {
    toks: A, // int32 [n_draft]
    conf: A, // f32 [n_draft] (logit of max softmax prob)
    logits: A, // f32 [n_draft, V] when keep_logits else toks
    h_final: A, // [B, D] act
    h_corrected: A, // [n_draft, D] act
};

/// Build the full DFly2 draft graph for `[t1, mask, ..., mask]` at position `st.n`.
/// Emits `wanted_drafts` (`1..B-1`) draft tokens with zero mid-draft CPU syncs.
pub fn buildDraftGraph(
    sc: *Scope,
    m: *const Model,
    dfly: *const Dfly2Model,
    st: *const State,
    t1: u32,
    wanted_drafts: usize,
    keep_logits: bool,
) !GraphOut {
    const cfg = &dfly.cfg;
    const B = cfg.block_size;
    const n_draft = @min(@max(wanted_drafts, 1), cfg.draftCount());
    const d = cfg.hidden_size;
    const hc_mult = cfg.hc_mult;
    const hd = cfg.head_dim;
    const rd = cfg.rope_head_dim;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const pos0 = st.n;

    var in_ids: [MAX_BLOCK_SLOTS]i32 = undefined;
    for (0..B) |k| in_ids[k] = @intCast(if (k == 0) t1 else cfg.mask_token_id);
    var emb = try m.embed.rows(sc, try sc.ints(in_ids[0..B], &.{ci(B)}), dfly.act);

    // 1. MTP fusion (slot0) with target's post-norm final hidden at n - 1
    if (dfly.mtp_fusion) |*mf| {
        if (pos0 > 0 and st.dfly_last_hidden.ctx != null) {
            const emb0 = try sc.slice(emb, 0, 0, 1);
            const en = try sc.rms(emb0, mf.enorm, cfg.rms_norm_eps);
            const hn = try sc.rms(try sc.astype(st.dfly_last_hidden, dfly.act), mf.hnorm, cfg.rms_norm_eps);
            const fused = try mf.eh_proj.apply(sc, try sc.concat(&.{ en, hn }, -1));
            const new0 = try sc.add(emb0, try sc.mul(mf.gate, fused));
            emb = try sc.concat(&.{ new0, try sc.slice(emb, 0, 1, B) }, 0);
        }
    }

    // 2. 3 DFly2 MoE/MLA/mHC layers reading target KV + top-k picks
    var x = try sc.contiguous(try sc.broadcast(try sc.expand(emb, 1), &.{ ci(B), ci(hc_mult), ci(d) }));
    var pre = try sc.broadcast(try sc.astype(try sc.op2(mlx.mlx_equal, try sc.arange(0, hc_mult), try sc.i(0)), .float32), &.{ ci(B), ci(hc_mult) });
    var pos_arr: [MAX_BLOCK_SLOTS]i32 = undefined;
    for (0..B) |k| pos_arr[k] = @intCast(pos0 + k);
    const block_pos = try sc.ints(pos_arr[0..B], &.{ci(B)});

    var ac_ctx: CtxKeys = .{};
    for (0..cfg.n_layers) |li| {
        const ctx = try buildContextKeys(sc, m, st, dfly, li);
        if (li == cfg.ac_source_layer) ac_ctx = ctx;
        x = try draftLayer(sc, m, dfly, li, x, &pre, block_pos, ctx);
    }

    // 3. Final mHC collapse + RMSNorm
    const h_final = try sc.rms(try dsv41.hcCollapse(sc, x, pre), dfly.final_norm, cfg.rms_norm_eps);

    // 4. Sequential slot-by-slot hidden_correction + DSV41AttentiveCorrection + shared lm_head
    const hc = &dfly.hc;
    const ac = &hc.attn;
    const h_norm_all = try sc.rms(h_final, hc.hidden_norm, cfg.rms_norm_eps);

    var bk: [MAX_BLOCK_SLOTS]A = undefined;
    var toks: [MAX_BLOCK_SLOTS]A = undefined;
    var confs: [MAX_BLOCK_SLOTS]A = undefined;
    var rows_logits: [MAX_BLOCK_SLOTS]A = undefined;
    var rows_hcorr: [MAX_BLOCK_SLOTS]A = undefined;

    const t1_gpu = try sc.ints(&[_]i32{@intCast(t1)}, &.{1});
    const t1_embed_norm = try sc.rms(try m.embed.rows(sc, t1_gpu, dfly.act), hc.embed_norm, cfg.rms_norm_eps);

    // Slot 0 (anchor): only computes block_key[0] for slots 1..n_draft to attend over
    {
        const inp0 = try sc.concat(&.{ try sc.slice(h_norm_all, 0, 0, 1), t1_embed_norm }, -1);
        const kv0 = try sc.rms(try ac.kv_in.apply(sc, inp0), ac.kv_norm, cfg.rms_norm_eps);
        const p0_arr = try sc.ints(&[_]i32{@intCast(pos0)}, &.{1});
        bk[0] = try qat_mod.rotate(sc, kv0, dfly.rope_yarn_freqs, p0_arr, rd, false);
    }

    // Optional Top-K hybrid lm_head (AngelSpec wrap_dflash.py:2154-2158):
    // 1x batched full lm_head on h_final[1..n_draft+1] -> top-K candidate IDs per slot;
    // per-slot correction scores only those K rows (for Stq: 128-row Hadamard blocks) and scatters into base.
    const use_topk_head = dfly.topk_head > 0;
    var base_all: A = none;
    var top_all: A = none;
    var topk_k: usize = 0;
    if (use_topk_head) {
        const h_slots = try sc.astype(try sc.slice(h_final, 0, 1, n_draft + 1), .float32);
        base_all = try m.head.apply(sc, h_slots); // [n_draft, V] f32
        topk_k = @min(dfly.topk_head, dim(base_all, -1));
        top_all = try sc.astype(try sc.topkIdx(base_all, topk_k), .int32); // [n_draft, K] int32
    }

    var cur_tok = t1_gpu;
    for (1 .. n_draft + 1) |slot| {
        // Per-slot scope frees temporary head-block gathers (e.g. ~31 MB Stq slice) immediately on Cooler.
        var ssc = Scope.plain(sc.a, sc.s);
        defer ssc.deinit();
        ssc.rows = sc.rows;

        const slot_pos = try ssc.ints(&[_]i32{@intCast(pos0 + slot)}, &.{1});
        const e_n = if (slot == 1) t1_embed_norm else try ssc.rms(try m.embed.rows(&ssc, cur_tok, dfly.act), hc.embed_norm, cfg.rms_norm_eps);
        const h_s = try ssc.slice(h_final, 0, slot, slot + 1);
        const h_n = try ssc.slice(h_norm_all, 0, slot, slot + 1);
        const inp = try ssc.concat(&.{ h_n, e_n }, -1); // [1, 2*D]

        // Block key for this slot
        const kv_s = try ssc.rms(try ac.kv_in.apply(&ssc, inp), ac.kv_norm, cfg.rms_norm_eps);
        const bk_slot = try qat_mod.rotate(&ssc, kv_s, dfly.rope_yarn_freqs, slot_pos, rd, false);
        bk[slot] = try sc.keep(ssc.out(bk_slot));

        // Plain SwiGLU MLP correction (NO swiglu_limit clamp!)
        const g_f32 = try ssc.astype(try hc.gate_proj.apply(&ssc, inp), .float32);
        const u_f32 = try ssc.astype(try hc.up_proj.apply(&ssc, inp), .float32);
        const silu_g = try ssc.mul(g_f32, try ssc.sigmoid(g_f32));
        const delta_mlp = try hc.down_proj.apply(&ssc, try ssc.astype(try ssc.mul(silu_g, u_f32), dfly.act));

        // DSV41AttentiveCorrection
        const q_raw = try ssc.reshape(try ac.wq_b.apply(&ssc, try ssc.rms(try ac.q_in.apply(&ssc, inp), ac.q_norm, cfg.rms_norm_eps)), &.{ 1, ci(cfg.num_heads), ci(hd) });
        const q = try qat_mod.rotate(&ssc, q_raw, dfly.rope_yarn_freqs, slot_pos, rd, false);

        const ctx_read = if (ac_ctx.keys.ctx != null)
            try latentAttnF32(&ssc, q, ac_ctx.keys, ac_ctx.mask, ac.attn_sink, scale)
        else
            try ssc.zeros(&.{ 1, ci(cfg.num_heads), ci(hd) }, .float32);

        // Causal block keys [0..slot+1] with pre-indexed relative distance bias + block_sink
        const bk_cat = try ssc.concat(bk[0 .. slot + 1], 0); // [slot+1, hd]
        const qf = try ssc.astype(q, .float32);
        const bkf = try ssc.astype(bk_cat, .float32);
        const b_scores = try ssc.add(try ssc.mul(try ssc.matmul(qf, try ssc.t2(bkf)), try ssc.f(scale)), ac.block_rel_bias[slot]);
        const b_mx = try ssc.maximum(try ssc.max(b_scores, -1, true), ac.block_sink);
        const b_p = try ssc.op1(mlx.mlx_exp, try ssc.sub(b_scores, b_mx));
        const b_denom = try ssc.add(try ssc.sum(b_p, -1, true), try ssc.op1(mlx.mlx_exp, try ssc.sub(ac.block_sink, b_mx)));
        const blk_read = try ssc.div(try ssc.matmul(b_p, bkf), b_denom); // [1, H, hd] f32

        const gate_pre = try ssc.add(try ssc.astype(try ssc.matmul(inp, try ssc.t2(ac.block_gate_w)), .float32), ac.block_gate_bias[slot]);
        const gate = try ssc.op1(mlx.mlx_tanh, gate_pre); // [1, H] f32
        const read_f32 = try ssc.add(ctx_read, try ssc.mul(try ssc.expand(gate, -1), blk_read));
        const read_act = try ssc.astype(read_f32, dfly.act);
        const read_unroped = try qat_mod.rotate(&ssc, read_act, dfly.rope_yarn_freqs, slot_pos, rd, true);
        const delta_attn = try attnOutRoped(&ssc, cfg, &ac.wo_a, &ac.wo_b, read_unroped);

        const h_corr = try ssc.add(try ssc.add(h_s, delta_mlp), delta_attn); // [1, D]
        const h_corr_f32 = try ssc.astype(h_corr, .float32);

        const logits = if (use_topk_head) blk: {
            const base_s = try ssc.slice(base_all, 0, slot - 1, slot); // [1, V] f32
            const top_s_2d = try ssc.slice(top_all, 0, slot - 1, slot); // [1, K] int32
            const top_s_1d = try ssc.reshape(top_s_2d, &.{ci(topk_k)}); // [K] int32
            const corr_sub: A = if (m.head.stq) |q_stq| stq_blk: {
                // EXL3 uses independent 128-row Hadamard blocks (8 x 16-row tiles along axis 2).
                const in_t = dim(q_stq.p.trellis, 1);
                const out_t = dim(q_stq.p.trellis, 2);
                const nk = dim(q_stq.p.trellis, 3);
                const n_blk = out_t / 8;
                const blk_ids = try ssc.op2(mlx.mlx_floor_divide, top_s_1d, try ssc.i(128)); // [K]
                const blk_offs = try ssc.sub(top_s_1d, try ssc.mul(blk_ids, try ssc.i(128))); // [K]
                const tr_3d = try ssc.reshape(q_stq.p.trellis, &.{ ci(in_t), ci(n_blk), ci(8 * nk) });
                const tr_sub = try ssc.reshape(try ssc.take(tr_3d, blk_ids, 1), &.{ 1, ci(in_t), ci(topk_k * 8), ci(nk) });
                const svh_2d = try ssc.reshape(q_stq.p.svh, &.{ ci(n_blk), 128 });
                const svh_sub = try ssc.reshape(try ssc.take(svh_2d, blk_ids, 0), &.{ 1, ci(topk_k * 128) });
                const sub_proj: exl3.Proj = .{ .trellis = tr_sub, .suh = q_stq.p.suh, .svh = svh_sub };
                const sub_all = try ssc.keep(try exl3.linear.linearWith(ssc.s, h_corr_f32, sub_proj, q_stq.dec, .{ .rows = ssc.rows }));
                const g_idx = try ssc.add(try ssc.mul(try ssc.arange(0, topk_k), try ssc.i(128)), blk_offs);
                break :stq_blk try ssc.astype(try ssc.take(sub_all, g_idx, 1), .float32);
            } else if (m.head.s.ctx == null) dense_blk: {
                const w_sub = try ssc.astype(try ssc.take(m.head.w, top_s_1d, 0), .float32);
                break :dense_blk try ssc.matmul(h_corr_f32, try ssc.t2(w_sub));
            } else mxfp8_blk: {
                const w_sub = try ssc.take(m.head.w, top_s_1d, 0);
                const s_sub = try ssc.take(m.head.s, top_s_1d, 0);
                var qm = mlx.mlx_array_new();
                break :mxfp8_blk try ssc.res(mlx.mlx_quantized_matmul(&qm, h_corr_f32, w_sub, s_sub, none, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", ssc.s), &qm);
            };
            var put_o = mlx.mlx_array_new();
            break :blk try ssc.res(mlx.mlx_put_along_axis(&put_o, base_s, top_s_2d, corr_sub, -1, ssc.s), &put_o);
        } else try m.head.apply(&ssc, h_corr_f32); // [1, V] f32

        // Argmax token & calibrated confidence logit: logit(max_softmax(logits)) = -log(max(sum(exp(l - max_l)) - 1, 1e-6))
        var am = mlx.mlx_array_new();
        const tok_a = try ssc.astype(try ssc.reshape(try ssc.res(mlx.mlx_argmax_axis(&am, logits, -1, false, ssc.s), &am), &.{1}), .int32);
        const max_l = try ssc.max(logits, -1, true); // [1, 1]
        const sum_exp = try ssc.sum(try ssc.op1(mlx.mlx_exp, try ssc.sub(logits, max_l)), -1, false); // [1]
        const conf_logit = try ssc.op1(mlx.mlx_negative, try ssc.op1(mlx.mlx_log, try ssc.maximum(try ssc.sub(sum_exp, try ssc.f(1.0)), try ssc.f(1e-6))));

        const di = slot - 1;
        const tok_out = try sc.keep(ssc.out(tok_a));
        toks[di] = tok_out;
        confs[di] = try sc.keep(ssc.out(try ssc.reshape(conf_logit, &.{1})));
        rows_hcorr[di] = try sc.keep(ssc.out(h_corr));
        if (keep_logits) rows_logits[di] = try sc.keep(ssc.out(logits));
        cur_tok = tok_out;
    }

    const all_toks = try sc.concat(toks[0..n_draft], 0);
    const all_conf = try sc.concat(confs[0..n_draft], 0);
    return .{
        .toks = all_toks,
        .conf = all_conf,
        .logits = if (keep_logits) try sc.concat(rows_logits[0..n_draft], 0) else all_toks,
        .h_final = h_final,
        .h_corrected = try sc.concat(rows_hcorr[0..n_draft], 0),
    };
}

/// Run one DFly2 draft pass and return a `dsv41.Draft` (`ids[0] = t1`, `ids[1..] = drafts`).
pub fn draftMeasured(
    m: *Model,
    dfly: *const Dfly2Model,
    t1: u32,
    heads_wanted: dsv41.Heads,
    limit: ?u32,
    meter: ?*RoundMeter,
) !dsv41.Draft {
    const gpa = m.gpa;
    const st = try dsv41.ensureState(m);
    const B = @min(dfly.cfg.draftCount(), if (limit) |l| @as(usize, l) else dfly.cfg.draftCount());
    const with_conf = heads_wanted != .none;
    const with_heads = heads_wanted == .full;

    var sc = m.scope();
    defer sc.deinit();
    // DFly2 always runs at fixed block width (B=6) and never needs verify-width-exact trunk launches.
    sc.rows = .{};
    const out = try buildDraftGraph(&sc, m, dfly, st, t1, B, with_heads);
    if (meter) |timing| timing.mark(.markov);
    if (with_heads) {
        try evalAll(&.{ out.toks, out.conf, out.logits });
    } else if (with_conf) {
        try evalAll(&.{ out.toks, out.conf });
    } else {
        try evalAll(&.{out.toks});
    }

    var res: dsv41.Draft = .{ .gpa = gpa, .ids = &.{}, .logits = &.{}, .conf = &.{} };
    errdefer res.deinit();
    res.ids = try gpa.alloc(u32, B + 1);
    res.ids[0] = t1;
    for (try sc_mod.hostI32(out.toks), res.ids[1..]) |v, *o| o.* = @intCast(v);
    res.logits = try gpa.alloc(f32, if (with_heads) B * m.cfg.vocab else 0);
    res.conf = try gpa.alloc(f32, if (with_conf) B else 0);
    if (with_heads) @memcpy(res.logits, try sc_mod.hostF32(out.logits));
    if (with_conf) @memcpy(res.conf, try sc_mod.hostF32(out.conf));
    return res;
}

// ── Phase 0 PyTorch oracle unit test (tests BOTH MLX and Sushi Cooler) ───

const testing = std.testing;
extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

fn runOracleOnStream(path: []const u8, on_engine: bool) !void {
    const gpa = testing.allocator;
    const s: S = if (on_engine) mlx.engine.stream() else mlx.gpuStream();

    var sr = try ShardReader.openSingleFile(gpa, path);
    defer sr.deinit();

    const cfg: DflyConfig = .{
        .block_size = 6,
        .causal_block = false,
        .mask_token_id = 127,
        .n_layers = 3,
        .target_kv_layers = .{ 1, 2, 3, 0, 0, 0, 0, 0 },
        .target_index_layers = .{ 1, 2, 3, 0, 0, 0, 0, 0 },
        .index_topk = 4,
        .sliding_window = 6,
        .hidden_size = 64,
        .num_heads = 4,
        .head_dim = 64,
        .rope_head_dim = 16,
        .q_lora_rank = 32,
        .o_lora_rank = 16,
        .o_groups = 2,
        .moe_intermediate_size = 32,
        .top_k = 2,
        .hc_mult = 4,
        .hc_sinkhorn_iters = 20,
        .hc_eps = 1e-6,
        .rms_norm_eps = 1e-20,
        .swiglu_limit = 10.0,
        .routed_scaling_factor = 1.5,
        .rope_theta = 160000.0,
        .rope_orig_seq_len = 65536,
        .rope_factor = 16.0,
        .rope_beta_fast = 32.0,
        .rope_beta_slow = 1.0,
        .mtp_fusion_slot0 = true,
        .hc_intermediate_size = 64,
        .ac_source_layer = 2,
        .ac_block_keys = true,
        .ac_block_gated = true,
        .ac_block_kv_in_embed = true,
        .ac_max_block_slots = 16,
    };

    const dfly = try loadFromReader(gpa, &cfg, &sr, s, .float32, 0);
    defer dfly.deinit();

    var mcfg: cfg_mod.Config = .{
        .vocab = 128,
        .dim = 64,
        .layers = 4,
        .heads = 4,
        .head_dim = 64,
        .rope_dim = 16,
        .q_lora = 32,
        .o_lora = 16,
        .o_groups = 2,
        .window = 6,
        .eps = 1e-20,
        .experts = 8,
        .top_k = 2,
        .moe_inter = 32,
        .swiglu_limit = 10.0,
        .route_scale = 1.5,
        .hc_mult = 4,
        .hc_iters = 20,
        .hc_eps = 1e-6,
        .kv_sources = 1, // layer 0 is the shared KV source
    };
    for (0..4) |li| mcfg.ratios[li] = 1;

    const embed_w = try sr.loadArray("target.embed_tokens.weight", s, .float32);
    const head_w = try sr.loadArray("target.lm_head.weight", s, .float32);
    const m = try dsv41.initMinimalForDflyTest(gpa, mcfg, embed_w, head_w, s, on_engine);
    defer m.deinit();

    var st = try dsv41.newState(m);
    defer st.deinit();

    const meta_a = try sr.loadArray("in.meta", s, .int32);
    defer _ = mlx.mlx_array_free(meta_a);
    const meta = try sc_mod.hostI32(meta_a);
    const pos0: usize = @intCast(meta[0]);
    const t1: u32 = @intCast(meta[1]);
    st.n = pos0;

    {
        var sc = Scope.plain(gpa, s);
        defer sc.deinit();
        const comp_k = try sc.keep(try sr.loadArray("in.comp_global", s, .float32));
        try st.layers[0].comp.?.append(&sc, comp_k);
        var nb: [64]u8 = undefined;
        for (0..3) |li| {
            const tl = cfg.target_kv_layers[li];
            const win_k = try sc.keep(try sr.loadArray(fmtKey(&nb, "in.win.{d}", .{li}), s, .float32));
            try st.layers[tl].win.writePub(win_k, pos0 - cfg.sliding_window, s);
            const pk = try sr.loadArray(fmtKey(&nb, "in.picks.{d}", .{li}), s, .int32);
            st.dfly_topk[cfg.target_index_layers[li]] = pk;
        }
        st.dfly_last_hidden = try sr.loadArray("in.prev_hidden", s, .float32);
        try evalAll(&.{ st.layers[0].comp.?.buf.array, st.layers[1].win.buf.array, st.layers[2].win.buf.array, st.layers[3].win.buf.array });
    }

    var sc = Scope.plain(gpa, s);
    defer sc.deinit();
    const out = try buildDraftGraph(&sc, m, dfly, &st, t1, 5, true);
    try evalAll(&.{ out.toks, out.conf, out.logits, out.h_final, out.h_corrected });

    const cases = [_]struct { label: []const u8, ref: []const u8, got: A, tol: f32 }{
        .{ .label = "h_final", .ref = "ref.h_final", .got = out.h_final, .tol = 1e-3 },
        .{ .label = "h_corrected", .ref = "ref.h_corrected", .got = out.h_corrected, .tol = 1e-3 },
        .{ .label = "draft_logits", .ref = "ref.draft_logits", .got = out.logits, .tol = 1e-3 },
    };
    for (cases) |c| {
        const ref_a = try sc.keep(try sr.loadArray(c.ref, s, .float32));
        const got = try sc_mod.hostF32(c.got);
        const want = try sc_mod.hostF32(ref_a);
        try testing.expectEqual(want.len, got.len);
        var max_err: f32 = 0;
        for (got, want) |g, w| {
            const e = @abs(g - w);
            if (e > max_err) max_err = e;
        }
        std.debug.print("sushi dfly2 oracle ({s}) {s}: max_abs_err = {e:.3}\n", .{ if (on_engine) "cooler" else "mlx", c.label, max_err });
        try testing.expect(max_err <= c.tol);
    }

    const ref_toks_a = try sc.keep(try sr.loadArray("ref.draft_tokens", s, .int32));
    const got_toks = try sc_mod.hostI32(out.toks);
    const ref_toks = try sc_mod.hostI32(ref_toks_a);
    std.debug.print("sushi dfly2 oracle ({s}) draft_tokens: got={any} want={any}\n", .{ if (on_engine) "cooler" else "mlx", got_toks, ref_toks });
    try testing.expectEqualSlices(i32, ref_toks, got_toks);

    // Sanity check confidence logits are finite and positive/reasonable for peaked logits
    const got_conf = try sc_mod.hostF32(out.conf);
    try testing.expectEqual(@as(usize, 5), got_conf.len);
    for (got_conf) |cf| try testing.expect(std.math.isFinite(cf));

    // Verify Top-K lm_head gather + scatter matches full vocab identically when K == V (128).
    dfly.topk_head = 128;
    const out_tk = try buildDraftGraph(&sc, m, dfly, &st, t1, 5, true);
    try evalAll(&.{ out_tk.toks, out_tk.logits });
    const tk_toks = try sc_mod.hostI32(out_tk.toks);
    try testing.expectEqualSlices(i32, ref_toks, tk_toks);
    const ref_lg = try sc.keep(try sr.loadArray("ref.draft_logits", s, .float32));
    const got_tk_lg = try sc_mod.hostF32(out_tk.logits);
    const want_lg = try sc_mod.hostF32(ref_lg);
    var tk_err: f32 = 0;
    for (got_tk_lg, want_lg) |g, w| tk_err = @max(tk_err, @abs(g - w));
    try testing.expect(tk_err <= 1e-3);
}

test "dsv41 dfly2 config parse: AngelSlim DS-V4.1-Flash-DFly2-B6 schema" {
    const raw =
        \\{
        \\  "architectures": ["DFlyDeepseekV41DraftModel"],
        \\  "text_config": { "hidden_size": 5120, "n_routed_experts": 384, "num_experts_per_tok": 6, "sliding_window": 128, "routed_scaling_factor": 1.5 },
        \\  "dfly_config": {
        \\    "block_size": 6,
        \\    "target_kv_layers": [28, 32, 36],
        \\    "target_index_layers": [28, 32, 36],
        \\    "index_topk": 512,
        \\    "mask_token_id": 128799,
        \\    "rope": { "theta": 160000.0, "original_seq_len": 65536, "factor": 16.0, "beta_fast": 32.0, "beta_slow": 1.0 },
        \\    "mtp_fusion": "slot0",
        \\    "hidden_correction": { "intermediate_size": 5120 },
        \\    "attentive_correction": { "source_layer": -1, "block_keys": true, "block_mode": "gated", "block_kv_in": "hidden_embed", "max_block_slots": 16 }
        \\  }
        \\}
    ;
    const cfg = try parseConfigJson(testing.allocator, raw);
    try testing.expectEqual(@as(usize, 3), cfg.top_k);
    try testing.expectEqual(@as(usize, 3), cfg.n_layers);
    try testing.expectEqualSlices(usize, &.{ 28, 32, 36 }, cfg.target_kv_layers[0..3]);
    try testing.expectEqualSlices(usize, &.{ 28, 32, 36 }, cfg.target_index_layers[0..3]);
    try testing.expectEqual(@as(u32, 128799), cfg.mask_token_id);
    try testing.expectEqual(@as(usize, 512), cfg.index_topk);
    try testing.expectEqual(@as(usize, 2), cfg.ac_source_layer);
    try testing.expect(cfg.mtp_fusion_slot0);
    try testing.expectEqual(@as(f64, 160000.0), cfg.rope_theta);
    try testing.expect(cfg.drafter_dec == null);
    try testing.expect(cfg.experts_dec == null);
}

test "dsv41 dfly2 config parse: beamster STQ-DFly2 schema" {
    const raw =
        \\{
        \\  "architectures": ["DFlyDeepseekV41DraftModel"],
        \\  "text_config": { "hidden_size": 5120, "n_routed_experts": 384, "num_experts_per_tok": 6, "sliding_window": 128, "routed_scaling_factor": 1.5 },
        \\  "dfly_config": {
        \\    "block_size": 6,
        \\    "target_kv_layers": [28, 32, 36],
        \\    "target_index_layers": [28, 32, 36],
        \\    "index_topk": 512,
        \\    "mask_token_id": 128799,
        \\    "rope": { "theta": 160000, "original_seq_len": 65536, "factor": 16, "beta_fast": 32, "beta_slow": 1 },
        \\    "mtp_fusion": "slot0",
        \\    "hidden_correction": { "intermediate_size": 5120 },
        \\    "attentive_correction": { "source_layer": -1, "block_keys": true, "block_mode": "gated", "block_kv_in": "hidden_embed", "max_block_slots": 16 }
        \\  },
        \\  "drafter_quant": { "format": "stq", "k": 6, "codebook": "spec1", "window": 15, "codebook_table": "spec1-w15", "codebook_digest": "37f72431" },
        \\  "drafter_experts_quant": { "tile_order": "pair_major", "format": "stq", "k": 2.5, "codebook": "pair1", "window": 16, "codebook_table": "pair1-w16-v1", "codebook_digest": "c089b4eb" }
        \\}
    ;
    const cfg = try parseConfigJson(testing.allocator, raw);
    try testing.expectEqual(@as(usize, 3), cfg.top_k);
    try testing.expectEqual(exl3.format.Codebook.spec1, cfg.drafter_dec.?.codebook);
    try testing.expectEqual(exl3.format.Window.w15, cfg.drafter_dec.?.window);
    try testing.expectEqual(exl3.format.Codebook.pair1, cfg.experts_dec.?.codebook);
    try testing.expectEqual(exl3.format.Window.w16, cfg.experts_dec.?.window);
}

test "dsv41 dfly2 oracle: MLX and Sushi Cooler match PyTorch reference (DFLY2_ORACLE)" {
    const path = std.mem.span(std.c.getenv("DFLY2_ORACLE") orelse return error.SkipZigTest);
    _ = setenv("MLX_ENABLE_TF32", "0", 1);
    try mlx.requireGpu();
    try runOracleOnStream(path, false);
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    try runOracleOnStream(path, true);
}
