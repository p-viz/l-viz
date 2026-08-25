use nseel2::Program;

use crate::nseel2_bridge::scope_get_or;
use crate::vertex_types::WarpVertex;

/// D-02: Generate a fullscreen-quad mesh (4 vertices) for the warp pass.
///
/// Previously this function generated a 32x24 grid (4608 vertices) where
/// the per_vertex AST ran on the CPU and the warp fragment shader
/// rendered the displaced grid. This has been replaced with a static
/// fullscreen quad — the per_vertex program is still evaluated on the CPU
/// (preserved for any other consumer), but its output is no longer used
/// to build the warp mesh. Instead, the warp fragment shader now reads
/// per_pixel writes (dx, dy, zoom, rot, etc.) from the q_vars storage
/// buffer and applies the displacement per-pixel.
///
/// The per_vertex program is still evaluated to maintain backward compat —
/// any preset that writes to e.g. `zoom = ...` in per_vertex will still
/// set zoom in the CPU scope, which feeds into the q_vars storage
/// buffer upload. R-series presets that only use per_pixel_* won't be
/// affected by this change (per_vertex is empty for them).
pub fn generate_warp_mesh(
    per_vertex_prog: &Program,
    context: &mut nseel2::Scope,
    grid_w: u32,
    grid_h: u32,
) -> Vec<WarpVertex> {
    // D-02: ignore the grid parameters; we always emit 6 fullscreen-quad
    // vertices. The parameters are kept in the signature so callers don't
    // need to change, and they are documented as unused.
    let _ = (grid_w, grid_h);

    if !per_vertex_prog.0.is_empty() {
        // Use a representative vertex position (center of the screen)
        // so the per_vertex program has well-defined x, y, rad, ang values.
        let vx = 0.5_f64;
        let vy = 0.5_f64;
        let aspectx = scope_get_or(context, "aspectx", 1.0);
        let aspecty = scope_get_or(context, "aspecty", 1.0);
        let dx_c = vx - scope_get_or(context, "cx", 0.5);
        let dy_c = vy - scope_get_or(context, "cy", 0.5);
        let dx_c_scaled = dx_c * aspectx;
        let dy_c_scaled = dy_c * aspecty;
        let rad = (dx_c_scaled * dx_c_scaled + dy_c_scaled * dy_c_scaled).sqrt();
        let ang = dy_c_scaled.atan2(dx_c_scaled);

        let mut local = nseel2::Scope::new();
        local.set("x", vx);
        local.set("y", vy);
        local.set("rad", rad);
        local.set("ang", ang);

        // Reads chain to the parent scope; writes stay vertex-local.
        let mut interp = nseel2::Interpreter::new();
        for e in interp.eval_program_chained_tolerant(per_vertex_prog, &mut local, context) {
            tracing::warn!("per_vertex statement error: {e}");
        }

        // Propagate per_vertex writes back to the parent scope so that
        // warp parameter changes (zoom, rot, dx, dy, sx, sy, cx, cy, warp)
        // are visible to the engine's q_vars upload. Vertex-local variables
        // (x, y, rad, ang) are NOT propagated — they represent a single
        // representative vertex position (center of screen) and don't belong
        // in the per-frame scope.
        let propagate_keys = ["zoom", "rot", "warp", "dx", "dy", "sx", "sy", "cx", "cy"];
        for key in propagate_keys {
            if let Some(val) = local.get_opt(key) {
                context.set(key, val);
            }
        }
    }

    // Emit a fullscreen quad: 6 vertices (2 triangles) at clip-space corners.
    vec![
        WarpVertex {
            position: [-1.0, 1.0],
            uv: [0.0, 0.0],
        },
        WarpVertex {
            position: [-1.0, -1.0],
            uv: [0.0, 1.0],
        },
        WarpVertex {
            position: [1.0, 1.0],
            uv: [1.0, 0.0],
        },
        WarpVertex {
            position: [1.0, 1.0],
            uv: [1.0, 0.0],
        },
        WarpVertex {
            position: [-1.0, -1.0],
            uv: [0.0, 1.0],
        },
        WarpVertex {
            position: [1.0, -1.0],
            uv: [1.0, 1.0],
        },
    ]
}
