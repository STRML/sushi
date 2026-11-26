//! DeepSeek-V4.1's own load (the `load` slot of `arch.zig`): its resident trunk from the release's shards, read by name.
const std = @import("std");
const model = @import("../model.zig");
const log = @import("../log.zig");
const expert_quant = @import("../expert_quant.zig");
const source = @import("dsv41_source.zig");
const dfly2 = @import("dsv41_dfly2.zig");
const mlx = @import("../mlx.zig");
const ModelConfig = model.ModelConfig;

/// The resident trunk, and the vision tower when asked for; the routed experts stream.
pub fn weights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) !?model.Weights {
    const stq = config.dsv41.?.expert_dec != null;
    if (config.expert_layout != (if (stq) expert_quant.Layout.exl3_k4 else .mxfp4_w123)) {
        log.err("deepseek_v41: model.safetensors.index.json does not list every routed expert (layout {s}); the download is incomplete\n", .{@tagName(config.expert_layout)});
        return error.ExpertLayoutUnsupported;
    }
    pipelines_before = mlx.engine.pipelinesMade().count;
    const load_dspark = config.stream_mtp_head and config.dsv41.?.dfly_dir == null;
    return try source.loadResident(io, allocator, model_dir, .{ .dspark = load_dspark, .vision = load_vision and config.has_vision });
}

/// Detect an external DFly2 checkpoint on `--drafter <path>` and stamp it onto `config.dsv41` so built-in `mtp.*` DSpark is skipped.
pub fn bindNativeDrafter(io: std.Io, allocator: std.mem.Allocator, config: *ModelConfig, drafter_dir: []const u8, no_drafter: bool) !void {
    if (no_drafter or drafter_dir.len == 0) return;
    const c = &(config.dsv41 orelse return);
    if (c.dfly_dir != null) return;
    if (!dfly2.probeIsDfly2(io, allocator, drafter_dir)) return;
    const bits = dfly2.denseBitsFromEnv();
    c.dfly_dir = drafter_dir;
    c.dfly_bytes = try dfly2.residentBytes(io, allocator, drafter_dir, bits);
    config.stream_mtp_head = true;
    log.info("[dfly2] using external DFly2 drafter {s} ({d:.2} GB, dense_bits={d}); skipping built-in mtp.* DSpark stages\n", .{
        drafter_dir, @as(f64, @floatFromInt(c.dfly_bytes)) / 1e9, bits,
    });
}

pub fn nativeDrafterOn(config: *const ModelConfig) bool {
    const c = config.dsv41 orelse return false;
    return c.dfly_dir != null;
}

pub fn nativeDrafterBytes(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, drafter_dir: []const u8, no_drafter: bool) !?u64 {
    if (no_drafter) return null;
    if (config.dsv41) |c| {
        if (c.dfly_bytes > 0) return c.dfly_bytes;
    }
    if (drafter_dir.len == 0) return null;
    if (!dfly2.probeIsDfly2(io, allocator, drafter_dir)) return null;
    return try dfly2.residentBytes(io, allocator, drafter_dir, dfly2.denseBitsFromEnv());
}

/// Skip the generic DFlash2 sidecar loader when DFly2 is loaded natively inside `dsv41_model`.
pub fn drafterOff(config: *const ModelConfig, _: []const u8) !bool {
    return nativeDrafterOn(config);
}

/// The engine's pipelines before this load wrapped its first weight: the load's own ops on its weights make some, and
/// the load line counts them with the warm's.
var pipelines_before: ?u64 = null;

/// `pipelines_before`, once: the model init that follows a weight load takes it.
pub fn takePipelinesBefore() ?u64 {
    defer pipelines_before = null;
    return pipelines_before;
}

/// Whether the pack ships the DSpark stages its drafter runs on.
pub fn shipsHead(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) bool {
    return source.shipsDspark(io, allocator, model_dir);
}

pub const refusals = struct {
    pub const SsdBudgetBelowVision = "--ssd-budget-gb cannot hold the vision tower (--vision, or the default on DeepSeek-V4.1) beside the minimum expert cache. Raise the budget or pass --no-vision.";
};
