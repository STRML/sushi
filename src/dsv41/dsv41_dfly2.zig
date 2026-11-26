//! DeepSeek-V4.1 DFly2 speculative drafter (`DFlyDeepseekV41DraftModel`, AngelSlim/DS-V4.1-Flash-DFly2-B6).
//!
//! Architecture (arXiv:2611.34776 / Tencent AngelSpec):
//! - `block_size = 6` (`sample_from_anchor = false`): 1 anchor (`t1`) + 5 masked slots -> 5 draft tokens.
//! - `mtp_fusion` (`slot0`): fuses `embed(t1)` with target's post-norm final hidden at `n - 1`.
//! - 3 MoE + MLA + mHC draft layers (128 MXFP4 routed experts, `top_k = 6`, 1 shared expert, `swiglu_limit = 10.0`)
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
const RoundMeter = @import("../round_meter.zig").RoundMeter;

const A = sc_mod.A;
const S = sc_mod.S;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const dim = sc_mod.dim;
const ci = sc_mod.ci;
const evalAll = sc_mod.evalAll;
const Bank = dsv41.Bank;
const BankSet = dsv41.BankSet;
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
    top_k: usize = 6,
    hc_mult: usize = 4,
    hc_sinkhorn_iters: usize = 20,
    hc_eps: f32 = 1e-6,
    rms_norm_eps: f32 = 1e-20,
    swiglu_limit: f32 = 10.0,
    routed_scaling_factor: f32 = 2.5,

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
    cfg.top_k = @intCast(jInt(tc, "num_experts_per_tok", 6));
    cfg.hc_mult = @intCast(jInt(tc, "hc_mult", 4));
    cfg.hc_sinkhorn_iters = @intCast(jInt(tc, "hc_sinkhorn_iters", 20));
    cfg.hc_eps = @floatCast(jFloat(tc, "hc_eps", 1e-6));
    cfg.rms_norm_eps = @floatCast(jFloat(tc, "rms_norm_eps", 1e-20));
    cfg.swiglu_limit = @floatCast(jFloat(tc, "swiglu_limit", 10.0));
    cfg.routed_scaling_factor = @floatCast(jFloat(tc, "routed_scaling_factor", 2.5));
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
    return cfg;
}

// ── Direct safetensors shard reader (supports F32/BF16/F16/I32/I8/F8_E8M0/U8) ─

const StDtype = enum {
    f32,
    bf16,
    f16,
    i32,
    i8,
    u8,
    f8_e8m0,

    fn elemBytes(self: StDtype) usize {
        return switch (self) {
            .f32, .i32 => 4,
            .bf16, .f16 => 2,
            .i8, .u8, .f8_e8m0 => 1,
        };
    }

    fn mlxDtype(self: StDtype) mlx.mlx_dtype {
        return switch (self) {
            .f32 => .float32,
            .bf16 => .bfloat16,
            .f16 => .float16,
            .i32 => .int32,
            .i8 => .int8,
            .u8, .f8_e8m0 => .uint8,
        };
    }

    fn parse(s: []const u8) !StDtype {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "F8_E8M0")) return .f8_e8m0;
        return error.UnsupportedSafetensorDtype;
    }
};

const TensorEntry = struct {
    shard_idx: usize,
    dtype: StDtype,
    shape: [4]usize = .{ 0, 0, 0, 0 },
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
            if (sh_arr.len > 4 or off_arr.len != 2) continue;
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
        const entry = self.entries.get(name) orelse {
            log.err("[dfly2] missing tensor: {s}\n", .{name});
            return error.MissingDfly2Tensor;
        };
        const nbytes: usize = @intCast(entry.end - entry.start);
        const buf = try self.gpa.alignedAlloc(u8, .@"16", nbytes);
        defer self.gpa.free(buf);
        try self.readRawInto(entry, buf);
        var cshape: [4]c_int = undefined;
        for (0..entry.rank) |i| cshape[i] = @intCast(entry.shape[i]);
        const host = mlx.engine.enter(s);
        defer host.end();
        const raw = try mlx.newData(buf.ptr, cshape[0..entry.rank], entry.dtype.mlxDtype());
        if (target_dt) |dt| {
            if (dt != entry.dtype.mlxDtype()) {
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

/// Dense or affine-quantized linear projection (owned by `Dfly2Model.owned`).
const DflyLin = struct {
    w: A,
    s: A = none,
    b: A = none,
    bits: c_int = 0,
    group_size: c_int = 0,

    fn apply(self: *const DflyLin, sc: *Scope, x: A) !A {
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
    experts: BankSet,
};

pub const Dfly2Model = struct {
    gpa: std.mem.Allocator,
    cfg: DflyConfig,
    act: mlx.mlx_dtype,
    s: S,
    dense_bits: u8,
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
        for (self.owned.items) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
        self.owned.deinit(self.gpa);
        if (self.layers.len > 0) self.gpa.free(self.layers);
        self.gpa.destroy(self);
    }

    fn own(self: *Dfly2Model, a: A) !A {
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

fn loadLinear(dfly: *Dfly2Model, sr: *const ShardReader, name: []const u8, allow_quant: bool) !DflyLin {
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

fn loadGroupedWoA(dfly: *Dfly2Model, sr: *const ShardReader, name: []const u8, og: usize, ol: usize) !DflyLin {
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

fn loadHc(dfly: *Dfly2Model, sr: *const ShardReader, li: usize, comptime which: []const u8) !HcW {
    var nb: [128]u8 = undefined;
    const fn_w = try dfly.own(try sr.loadArray(fmtKey(&nb, "model.layers.{d}.hc_{s}_fn", .{ li, which }), dfly.s, .float32));
    const scale = try dfly.own(try sr.loadArray(fmtKey(&nb, "model.layers.{d}.hc_{s}_scale", .{ li, which }), dfly.s, .float32));
    const base_raw = try sr.loadArray(fmtKey(&nb, "model.layers.{d}.hc_{s}_base", .{ li, which }), dfly.s, .float32);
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

/// Load a draft layer's routed experts into a `BankSet` (`gate`, `up`, `down`).
/// Supports both MXFP4 (`I8` codes + `F8_E8M0` `.scale`, bit-identical to MLX `mxfp4`) and dense f32/bf16 (oracle test).
fn loadExperts(dfly: *Dfly2Model, sr: *const ShardReader, li: usize, n_experts: usize) !BankSet {
    const gpa = dfly.gpa;
    const d = dfly.cfg.hidden_size;
    const inter = dfly.cfg.moe_intermediate_size;
    var nb: [128]u8 = undefined;
    const e0_w1 = sr.get(fmtKey(&nb, "model.layers.{d}.ffn.experts.0.w1.weight", .{li})) orelse return error.MissingDfly2Tensor;
    const is_mxfp4 = e0_w1.dtype == .i8;

    const host = mlx.engine.enter(dfly.s);
    defer host.end();

    if (is_mxfp4) {
        // Direct-buffer MXFP4 stack: zero double-buffering, bit-identical to MLX uint32 + uint8 mxfp4.
        const loadBank = struct {
            fn go(
                g: std.mem.Allocator,
                r: *const ShardReader,
                layer_i: usize,
                ne: usize,
                comptime wname: []const u8,
                out_rows: usize,
                in_cols: usize,
            ) !Bank {
                const row_w_bytes = out_rows * (in_cols / 2);
                const row_s_bytes = out_rows * (in_cols / 32);
                const w_buf = try g.alignedAlloc(u8, .@"16", ne * row_w_bytes);
                defer g.free(w_buf);
                const s_buf = try g.alignedAlloc(u8, .@"16", ne * row_s_bytes);
                defer g.free(s_buf);
                var kb: [128]u8 = undefined;
                for (0..ne) |ei| {
                    const we = r.get(fmtKey(&kb, "model.layers.{d}.ffn.experts.{d}.{s}.weight", .{ layer_i, ei, wname })) orelse return error.MissingDfly2Tensor;
                    const se = r.get(fmtKey(&kb, "model.layers.{d}.ffn.experts.{d}.{s}.scale", .{ layer_i, ei, wname })) orelse return error.MissingDfly2Tensor;
                    try r.readRawInto(we, w_buf[ei * row_w_bytes ..][0..row_w_bytes]);
                    try r.readRawInto(se, s_buf[ei * row_s_bytes ..][0..row_s_bytes]);
                }
                const w_arr = try mlx.newData(w_buf.ptr, &[_]c_int{ ci(ne), ci(out_rows), ci(in_cols / 8) }, .uint32);
                errdefer _ = mlx.mlx_array_free(w_arr);
                const s_arr = try mlx.newData(s_buf.ptr, &[_]c_int{ ci(ne), ci(out_rows), ci(in_cols / 32) }, .uint8);
                errdefer _ = mlx.mlx_array_free(s_arr);
                try evalAll(&.{ w_arr, s_arr });
                return .{ .w = w_arr, .s = s_arr };
            }
        }.go;

        const g_bank = try loadBank(gpa, sr, li, n_experts, "w1", inter, d);
        errdefer {
            _ = mlx.mlx_array_free(g_bank.w);
            _ = mlx.mlx_array_free(g_bank.s);
        }
        const u_bank = try loadBank(gpa, sr, li, n_experts, "w3", inter, d);
        errdefer {
            _ = mlx.mlx_array_free(u_bank.w);
            _ = mlx.mlx_array_free(u_bank.s);
        }
        const d_bank = try loadBank(gpa, sr, li, n_experts, "w2", d, inter);
        errdefer {
            _ = mlx.mlx_array_free(d_bank.w);
            _ = mlx.mlx_array_free(d_bank.s);
        }
        return .{
            .gate = .{ .w = try dfly.own(g_bank.w), .s = try dfly.own(g_bank.s) },
            .up = .{ .w = try dfly.own(u_bank.w), .s = try dfly.own(u_bank.s) },
            .down = .{ .w = try dfly.own(d_bank.w), .s = try dfly.own(d_bank.s) },
        };
    }

    // Dense experts (oracle fixture in f32/bf16)
    const stackDense = struct {
        fn go(df: *Dfly2Model, r: *const ShardReader, layer_i: usize, ne: usize, comptime wname: []const u8) !Bank {
            var sc = Scope.plain(df.gpa, df.s);
            defer sc.deinit();
            const items = try df.gpa.alloc(A, ne);
            defer df.gpa.free(items);
            var kb: [128]u8 = undefined;
            for (0..ne) |ei| {
                items[ei] = try sc.keep(try r.loadArray(fmtKey(&kb, "model.layers.{d}.ffn.experts.{d}.{s}.weight", .{ layer_i, ei, wname }), df.s, df.act));
            }
            const stacked = try sc.stack(items, 0);
            try evalAll(&.{stacked});
            return .{ .w = try df.own(sc.out(stacked)), .s = none };
        }
    }.go;

    return .{
        .gate = try stackDense(dfly, sr, li, n_experts, "w1"),
        .up = try stackDense(dfly, sr, li, n_experts, "w3"),
        .down = try stackDense(dfly, sr, li, n_experts, "w2"),
    };
}

pub fn loadFromDir(gpa: std.mem.Allocator, dir_path: []const u8, s: S, act: mlx.mlx_dtype, dense_bits: u8) !*Dfly2Model {
    const cfg = try parseConfigFile(gpa, dir_path);
    var sr = try ShardReader.open(gpa, dir_path);
    defer sr.deinit();
    const dfly = try loadFromReader(gpa, &cfg, &sr, s, act, dense_bits);
    log.info("[dfly2] loaded {s} ({d} layers, target_kv={any}, block_size={d} -> {d} drafts, dense_bits={d})\n", .{
        dir_path, cfg.n_layers, cfg.target_kv_layers[0..cfg.n_layers], cfg.block_size, cfg.draftCount(), dense_bits,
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

    // 1. MTP fusion (`slot0`)
    if (cfg.mtp_fusion_slot0 and sr.get("model.mtp_fusion.eh_proj.weight") != null) {
        const gate_raw = try sr.loadArray("model.mtp_fusion.gate", s, act);
        defer _ = mlx.mlx_array_free(gate_raw);
        var sc = Scope.plain(gpa, s);
        defer sc.deinit();
        const gate = try sc.reshape(gate_raw, &.{ 1, ci(cfg.hidden_size) });
        try evalAll(&.{gate});
        dfly.mtp_fusion = .{
            .enorm = try dfly.own(try sr.loadArray("model.mtp_fusion.enorm.weight", s, act)),
            .hnorm = try dfly.own(try sr.loadArray("model.mtp_fusion.hnorm.weight", s, act)),
            .eh_proj = try loadLinear(dfly, sr, "model.mtp_fusion.eh_proj.weight", true),
            .gate = try dfly.own(sc.out(gate)),
        };
    }

    // 2. Draft layers
    dfly.layers = try gpa.alloc(DraftLayerW, cfg.n_layers);
    var nb: [128]u8 = undefined;
    for (0..cfg.n_layers) |li| {
        const sink_raw = try sr.loadArray(fmtKey(&nb, "model.layers.{d}.attn.attn_sink", .{li}), s, .float32);
        defer _ = mlx.mlx_array_free(sink_raw);
        const gate_w = try dfly.own(try sr.loadArray(fmtKey(&nb, "model.layers.{d}.ffn.gate.weight", .{li}), s, .float32));
        const n_experts = dim(gate_w, 0);
        const gate_bias_raw = try sr.loadArray(fmtKey(&nb, "model.layers.{d}.ffn.gate.bias", .{li}), s, .float32);
        defer _ = mlx.mlx_array_free(gate_bias_raw);

        var sc = Scope.plain(gpa, s);
        defer sc.deinit();
        const sink = try sc.reshape(sink_raw, &.{ 1, ci(cfg.num_heads), 1 });
        const gate_bias = try sc.reshape(gate_bias_raw, &.{ 1, ci(n_experts) });
        try evalAll(&.{ sink, gate_bias });

        dfly.layers[li] = .{
            .attn_norm = try dfly.own(try sr.loadArray(fmtKey(&nb, "model.layers.{d}.attn_norm.weight", .{li}), s, act)),
            .ffn_norm = try dfly.own(try sr.loadArray(fmtKey(&nb, "model.layers.{d}.ffn_norm.weight", .{li}), s, act)),
            .q_norm = try dfly.own(try sr.loadArray(fmtKey(&nb, "model.layers.{d}.attn.q_norm.weight", .{li}), s, act)),
            .kv_norm = try dfly.own(try sr.loadArray(fmtKey(&nb, "model.layers.{d}.attn.kv_norm.weight", .{li}), s, act)),
            .hc_attn = try loadHc(dfly, sr, li, "attn"),
            .hc_ffn = try loadHc(dfly, sr, li, "ffn"),
            .wq_a = try loadLinear(dfly, sr, fmtKey(&nb, "model.layers.{d}.attn.wq_a.weight", .{li}), true),
            .wq_b = try loadLinear(dfly, sr, fmtKey(&nb, "model.layers.{d}.attn.wq_b.weight", .{li}), true),
            .wkv = try loadLinear(dfly, sr, fmtKey(&nb, "model.layers.{d}.attn.wkv.weight", .{li}), true),
            .wo_a = try loadGroupedWoA(dfly, sr, fmtKey(&nb, "model.layers.{d}.attn.wo_a.weight", .{li}), cfg.o_groups, cfg.o_lora_rank),
            .wo_b = try loadLinear(dfly, sr, fmtKey(&nb, "model.layers.{d}.attn.wo_b.weight", .{li}), true),
            .sink = try dfly.own(sc.out(sink)),
            .gate_w = gate_w,
            .gate_bias = try dfly.own(sc.out(gate_bias)),
            .shared = .{
                try loadLinear(dfly, sr, fmtKey(&nb, "model.layers.{d}.ffn.shared_experts.w1.weight", .{li}), true),
                try loadLinear(dfly, sr, fmtKey(&nb, "model.layers.{d}.ffn.shared_experts.w3.weight", .{li}), true),
                try loadLinear(dfly, sr, fmtKey(&nb, "model.layers.{d}.ffn.shared_experts.w2.weight", .{li}), true),
            },
            .experts = try loadExperts(dfly, sr, li, n_experts),
        };
    }

    // 3. Final norm + hidden_correction + DSV41AttentiveCorrection
    dfly.final_norm = try dfly.own(try sr.loadArray("model.final_norm.weight", s, act));

    const ac_sink_raw = try sr.loadArray("model.hidden_correction.attention.attn_sink", s, .float32);
    defer _ = mlx.mlx_array_free(ac_sink_raw);
    const ac_bsink_raw = try sr.loadArray("model.hidden_correction.attention.block_sink", s, .float32);
    defer _ = mlx.mlx_array_free(ac_bsink_raw);
    const rel_raw = try sr.loadArray("model.hidden_correction.attention.block_rel_bias", s, .float32);
    defer _ = mlx.mlx_array_free(rel_raw);
    const bg_bias_raw = try sr.loadArray("model.hidden_correction.attention.block_gate_bias", s, .float32);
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
        .hidden_norm = try dfly.own(try sr.loadArray("model.hidden_correction.hidden_norm.weight", s, act)),
        .embed_norm = try dfly.own(try sr.loadArray("model.hidden_correction.embed_norm.weight", s, act)),
        .gate_proj = try loadLinear(dfly, sr, "model.hidden_correction.gate_proj.weight", true),
        .up_proj = try loadLinear(dfly, sr, "model.hidden_correction.up_proj.weight", true),
        .down_proj = try loadLinear(dfly, sr, "model.hidden_correction.down_proj.weight", true),
        .attn = .{
            .q_in = try loadLinear(dfly, sr, "model.hidden_correction.attention.q_in.weight", true),
            .q_norm = try dfly.own(try sr.loadArray("model.hidden_correction.attention.q_norm.weight", s, act)),
            .wq_b = try loadLinear(dfly, sr, "model.hidden_correction.attention.wq_b.weight", true),
            .kv_in = try loadLinear(dfly, sr, "model.hidden_correction.attention.kv_in.weight", true),
            .kv_norm = try dfly.own(try sr.loadArray("model.hidden_correction.attention.kv_norm.weight", s, act)),
            .wo_a = try loadGroupedWoA(dfly, sr, "model.hidden_correction.attention.wo_a.weight", cfg.o_groups, cfg.o_lora_rank),
            .wo_b = try loadLinear(dfly, sr, "model.hidden_correction.attention.wo_b.weight", true),
            .attn_sink = try dfly.own(sc.out(ac_sink)),
            .block_sink = try dfly.own(sc.out(ac_bsink)),
            .block_rel_bias = rel_slots,
            .block_gate_w = try dfly.own(try sr.loadArray("model.hidden_correction.attention.block_gate.weight", s, act)),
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

/// mHC mixes (`pre`, `post`, `comb`) in f32 for `[L, hc, D]`, matching `dsv41_model.hcMixes` exactly.
fn hcMixes(sc: *Scope, cfg: *const DflyConfig, x: A, hc: *const HcW) !qat_mod.Split {
    const L = dim(x, 0);
    const h = cfg.hc_mult;
    const flat = try sc.reshape(try sc.astype(x, .float32), &.{ ci(L), ci(h * cfg.hidden_size) });
    const n2 = try sc.mean(try sc.mul(flat, flat), -1, true);
    const norm = try sc.div(flat, try sc.op1(mlx.mlx_sqrt, try sc.add(n2, try sc.f(cfg.rms_norm_eps))));
    const z = try sc.matmul(norm, try sc.t2(hc.fn_w)); // [L, 2h + h*h]
    const s0 = try sc.slice(hc.scale, 0, 0, 1);
    const s1 = try sc.slice(hc.scale, 0, 1, 2);
    const s2 = try sc.slice(hc.scale, 0, 2, 3);
    const b0 = try sc.slice(hc.base, 0, 0, h);
    const b1 = try sc.slice(hc.base, 0, h, 2 * h);
    const b2 = try sc.slice(hc.base, 0, 2 * h, 2 * h + h * h);

    const pre = try sc.sigmoid(try sc.add(try sc.mul(s0, try sc.slice(z, -1, 0, h)), b0));
    const post = try sc.mul(try sc.f(2.0), try sc.sigmoid(try sc.add(try sc.mul(s1, try sc.slice(z, -1, h, 2 * h)), b1)));
    const comb_raw = try sc.reshape(try sc.add(try sc.mul(s2, try sc.slice(z, -1, 2 * h, 2 * h + h * h)), b2), &.{ ci(L), ci(h), ci(h) });

    // Sinkhorn-Knopp normalization (`hc_sinkhorn_iters` iterations)
    const eps_a = try sc.f(cfg.hc_eps);
    const mx = try sc.max(comb_raw, -1, true);
    var p = try sc.op1(mlx.mlx_exp, try sc.sub(comb_raw, mx));
    for (0..cfg.hc_sinkhorn_iters) |_| {
        p = try sc.div(p, try sc.add(try sc.sum(p, -1, true), eps_a));
        p = try sc.div(p, try sc.add(try sc.sum(p, -2, true), eps_a));
    }
    return .{ .pre = pre, .post = post, .comb = p };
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
fn draftLayer(sc: *Scope, dfly: *const Dfly2Model, li: usize, x: A, pre: *A, pos: A, ctx: CtxKeys) !A {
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

    // 2. mHC expand + FFN pre-norm -> MoE (routed + shared)
    const x1 = try dsv41.hcExpandOps(sc, x, attn_out, sp_a.post, sp_a.comb);
    const sp_f = try hcMixes(sc, cfg, x1, &ly.hc_ffn);
    const hf = try sc.rms(try dsv41.hcCollapse(sc, x1, sp_a.pre), ly.ffn_norm, cfg.rms_norm_eps);

    const r = try routeLayer(sc, cfg, ly, hf);
    const ro_f32 = try dsv41.routedSum(sc, &.{ .moe_inter = @intCast(cfg.moe_intermediate_size), .swiglu_limit = cfg.swiglu_limit }, dfly.act, hf, ly.experts, r.idx, r.wts);
    const sh_gate = try ly.shared[0].apply(sc, hf);
    const sh_up = try ly.shared[1].apply(sc, hf);
    const sh_act = try sc.astype(try dsv41.clampedSwiglu(sc, sh_gate, sh_up, cfg.swiglu_limit), dfly.act);
    const sh_out = try ly.shared[2].apply(sc, sh_act);
    const ffn_out = try sc.astype(try sc.add(ro_f32, try sc.astype(sh_out, .float32)), dfly.act);

    pre.* = sp_f.pre;
    return dsv41.hcExpandOps(sc, x1, ffn_out, sp_f.post, sp_f.comb);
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
        x = try draftLayer(sc, dfly, li, x, &pre, block_pos, ctx);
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

    var cur_tok = t1_gpu;
    for (1 .. n_draft + 1) |slot| {
        const slot_pos = try sc.ints(&[_]i32{@intCast(pos0 + slot)}, &.{1});
        const e_n = if (slot == 1) t1_embed_norm else try sc.rms(try m.embed.rows(sc, cur_tok, dfly.act), hc.embed_norm, cfg.rms_norm_eps);
        const h_s = try sc.slice(h_final, 0, slot, slot + 1);
        const h_n = try sc.slice(h_norm_all, 0, slot, slot + 1);
        const inp = try sc.concat(&.{ h_n, e_n }, -1); // [1, 2*D]

        // Block key for this slot
        const kv_s = try sc.rms(try ac.kv_in.apply(sc, inp), ac.kv_norm, cfg.rms_norm_eps);
        bk[slot] = try qat_mod.rotate(sc, kv_s, dfly.rope_yarn_freqs, slot_pos, rd, false);

        // Plain SwiGLU MLP correction (NO swiglu_limit clamp!)
        const g_f32 = try sc.astype(try hc.gate_proj.apply(sc, inp), .float32);
        const u_f32 = try sc.astype(try hc.up_proj.apply(sc, inp), .float32);
        const silu_g = try sc.mul(g_f32, try sc.sigmoid(g_f32));
        const delta_mlp = try hc.down_proj.apply(sc, try sc.astype(try sc.mul(silu_g, u_f32), dfly.act));

        // DSV41AttentiveCorrection
        const q_raw = try sc.reshape(try ac.wq_b.apply(sc, try sc.rms(try ac.q_in.apply(sc, inp), ac.q_norm, cfg.rms_norm_eps)), &.{ 1, ci(cfg.num_heads), ci(hd) });
        const q = try qat_mod.rotate(sc, q_raw, dfly.rope_yarn_freqs, slot_pos, rd, false);

        const ctx_read = if (ac_ctx.keys.ctx != null)
            try latentAttnF32(sc, q, ac_ctx.keys, ac_ctx.mask, ac.attn_sink, scale)
        else
            try sc.zeros(&.{ 1, ci(cfg.num_heads), ci(hd) }, .float32);

        // Causal block keys [0..slot+1] with pre-indexed relative distance bias + block_sink
        const bk_cat = try sc.concat(bk[0 .. slot + 1], 0); // [slot+1, hd]
        const qf = try sc.astype(q, .float32);
        const bkf = try sc.astype(bk_cat, .float32);
        const b_scores = try sc.add(try sc.mul(try sc.matmul(qf, try sc.t2(bkf)), try sc.f(scale)), ac.block_rel_bias[slot]);
        const b_mx = try sc.maximum(try sc.max(b_scores, -1, true), ac.block_sink);
        const b_p = try sc.op1(mlx.mlx_exp, try sc.sub(b_scores, b_mx));
        const b_denom = try sc.add(try sc.sum(b_p, -1, true), try sc.op1(mlx.mlx_exp, try sc.sub(ac.block_sink, b_mx)));
        const blk_read = try sc.div(try sc.matmul(b_p, bkf), b_denom); // [1, H, hd] f32

        const gate_pre = try sc.add(try sc.astype(try sc.matmul(inp, try sc.t2(ac.block_gate_w)), .float32), ac.block_gate_bias[slot]);
        const gate = try sc.op1(mlx.mlx_tanh, gate_pre); // [1, H] f32
        const read_f32 = try sc.add(ctx_read, try sc.mul(try sc.expand(gate, -1), blk_read));
        const read_act = try sc.astype(read_f32, dfly.act);
        const read_unroped = try qat_mod.rotate(sc, read_act, dfly.rope_yarn_freqs, slot_pos, rd, true);
        const delta_attn = try attnOutRoped(sc, cfg, &ac.wo_a, &ac.wo_b, read_unroped);

        const h_corr = try sc.add(try sc.add(h_s, delta_mlp), delta_attn); // [1, D]
        const logits = try m.head.apply(sc, try sc.astype(h_corr, .float32)); // [1, V] f32

        // Argmax token & calibrated confidence logit: logit(max_softmax(logits)) = -log(max(sum(exp(l - max_l)) - 1, 1e-6))
        var am = mlx.mlx_array_new();
        const tok_a = try sc.astype(try sc.reshape(try sc.res(mlx.mlx_argmax_axis(&am, logits, -1, false, sc.s), &am), &.{1}), .int32);
        const max_l = try sc.max(logits, -1, true); // [1, 1]
        const sum_exp = try sc.sum(try sc.op1(mlx.mlx_exp, try sc.sub(logits, max_l)), -1, false); // [1]
        const conf_logit = try sc.op1(mlx.mlx_negative, try sc.op1(mlx.mlx_log, try sc.maximum(try sc.sub(sum_exp, try sc.f(1.0)), try sc.f(1e-6))));

        const di = slot - 1;
        toks[di] = tok_a;
        confs[di] = try sc.reshape(conf_logit, &.{1});
        rows_hcorr[di] = h_corr;
        if (keep_logits) rows_logits[di] = logits;
        cur_tok = tok_a;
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
}

test "dsv41 dfly2 config parse: AngelSlim DS-V4.1-Flash-DFly2-B6 schema" {
    const raw =
        \\{
        \\  "architectures": ["DFlyDeepseekV41DraftModel"],
        \\  "text_config": { "hidden_size": 5120, "sliding_window": 128, "routed_scaling_factor": 1.5 },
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
    try testing.expectEqual(@as(usize, 3), cfg.n_layers);
    try testing.expectEqualSlices(usize, &.{ 28, 32, 36 }, cfg.target_kv_layers[0..3]);
    try testing.expectEqualSlices(usize, &.{ 28, 32, 36 }, cfg.target_index_layers[0..3]);
    try testing.expectEqual(@as(u32, 128799), cfg.mask_token_id);
    try testing.expectEqual(@as(usize, 512), cfg.index_topk);
    try testing.expectEqual(@as(usize, 2), cfg.ac_source_layer);
    try testing.expect(cfg.mtp_fusion_slot0);
    try testing.expectEqual(@as(f64, 160000.0), cfg.rope_theta);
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
