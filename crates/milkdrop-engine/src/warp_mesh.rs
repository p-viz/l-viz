use nseel2::Program;

use crate::motion_vectors::{WARP_FIELD_NX, WARP_FIELD_NY};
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

/// Build the per-vertex warp DISPLACEMENT field — the CPU analogue of
/// MilkDrop2's `GenerateWarpMesh`: the per_vertex program runs at every node
/// of an [`WARP_FIELD_NX`]×[`WARP_FIELD_NY`] grid (reads chain to `context`,
/// writes stay node-local), and each node stores the first-order warp flow
/// computed from its EVOLVED `dx dy cx cy zoom rot` values.
///
/// Motion vectors bilinearly interpolate this field exactly like MilkDrop2's
/// mesh propagation. Appends [`crate::motion_vectors::WARP_FIELD_FLOATS`]
/// f32s to `out`; does nothing when the preset has no per_vertex program
/// (callers fall back to the pointwise analytic flow).
pub fn generate_warp_field(per_vertex_prog: &Program, context: &nseel2::Scope, out: &mut Vec<f32>) {
    if per_vertex_prog.0.is_empty() {
        return;
    }
    let aspectx = scope_get_or(context, "aspectx", 1.0);
    let aspecty = scope_get_or(context, "aspecty", 1.0);
    let cx = scope_get_or(context, "cx", 0.5);
    let cy = scope_get_or(context, "cy", 0.5);

    let mut interp = nseel2::Interpreter::new();
    for j in 0..WARP_FIELD_NY {
        let y = j as f64 / (WARP_FIELD_NY - 1) as f64;
        for i in 0..WARP_FIELD_NX {
            let x = i as f64 / (WARP_FIELD_NX - 1) as f64;

            // Node rad/ang: same center-offset + aspect scaling convention
            // as the representative-vertex evaluation above.
            let dx_c = (x - cx) * aspectx;
            let dy_c = (y - cy) * aspecty;
            let rad = (dx_c * dx_c + dy_c * dy_c).sqrt();
            let ang = dy_c.atan2(dx_c);

            let mut local = nseel2::Scope::new();
            local.set("x", x);
            local.set("y", y);
            local.set("rad", rad);
            local.set("ang", ang);
            for e in interp.eval_program_chained_tolerant(per_vertex_prog, &mut local, context) {
                tracing::warn!("per_vertex field statement error: {e}");
            }

            // Evolved nine: touched names hold their evolved value; untouched
            // names hold the seeded (post-per-frame context) value.
            let evolved = |key: &str| -> f64 {
                local.get_opt(key).unwrap_or_else(|| {
                    scope_get_or(context, key, crate::defaults::get_milkdrop_default(key))
                })
            };
            let e_dx = evolved("dx");
            let e_dy = evolved("dy");
            let e_cx = evolved("cx");
            let e_cy = evolved("cy");
            let e_sx = evolved("sx");
            let e_sy = evolved("sy");
            let e_zoom = evolved("zoom");
            let e_rot = evolved("rot");

            // Exact per-vertex UV warp matching the analytic warp formula so
            // `uv - flow` equals the evolved MilkDrop2 warp UV (including
            // nonlinear zoom/rot, per-vertex sx/sy, and MilkDrop dy sign).
            let tw_x = x - e_cx;
            let tw_y = y - e_cy;
            let tc = e_rot.cos();
            let ts = e_rot.sin();
            let trot_x = tw_x * tc - tw_y * ts;
            let trot_y = tw_x * ts + tw_y * tc;
            let z = if e_zoom.abs() < 0.001 { 0.001 } else { e_zoom };
            let mut tzoom_x = trot_x / z;
            let mut tzoom_y = trot_y / z;
            if e_sx != 0.0 {
                tzoom_x /= e_sx;
            }
            if e_sy != 0.0 {
                tzoom_y /= e_sy;
            }
            let uv_new_x = tzoom_x + e_cx - e_dx;
            let uv_new_y = tzoom_y + e_cy - e_dy;
            let flow_x = x - uv_new_x;
            let flow_y = y - uv_new_y;
            out.push(flow_x as f32);
            out.push(flow_y as f32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_zoom_mirrors_instead_of_clamping_to_tiny_positive() {
        let prog = nseel2::parse("zoom = -1.0;").unwrap();
        let mut ctx = nseel2::Scope::new();
        ctx.set("cx", 0.5);
        ctx.set("cy", 0.5);
        let mut field = Vec::new();
        generate_warp_field(&prog, &ctx, &mut field);
        assert_eq!(field.len(), WARP_FIELD_NX * WARP_FIELD_NY * 2);
        // At corner (x=0, y=0), zoom=-1 mirrors around (0.5, 0.5) to uv_new=(1, 1),
        // giving flow = (0 - 1, 0 - 1) = (-1, -1) rather than exploding to ~+500.
        assert!((field[0] - (-1.0)).abs() < 1e-4, "flow_x = {}", field[0]);
        assert!((field[1] - (-1.0)).abs() < 1e-4, "flow_y = {}", field[1]);
    }

    #[test]
    fn positive_dy_scrolls_downward_matching_dx_sign() {
        let prog = nseel2::parse("dx = 0.05; dy = 0.05;").unwrap();
        let mut ctx = nseel2::Scope::new();
        ctx.set("cx", 0.5);
        ctx.set("cy", 0.5);
        let mut field = Vec::new();
        generate_warp_field(&prog, &ctx, &mut field);
        // With zoom=1, rot=0, uv_new = uv - (dx, dy), so flow = uv - uv_new = (+dx, +dy).
        assert!((field[0] - 0.05).abs() < 1e-4, "flow_x = {}", field[0]);
        assert!((field[1] - 0.05).abs() < 1e-4, "flow_y = {}", field[1]);
    }
}
