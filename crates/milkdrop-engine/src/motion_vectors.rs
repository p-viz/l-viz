use crate::nseel2_bridge::scope_get_or;
use crate::vertex_types::{DynamicDrawCall, GeometryVertex};

/// Warp-field grid dimensions (MilkDrop2's default 32x24 mesh) shared by the
/// CPU engine, the per-frame compute module and the motion-vector kernels.
pub const WARP_FIELD_NX: usize = 32;
pub const WARP_FIELD_NY: usize = 24;
/// Number of f32 values in the displacement field (`NX * NY * 2`).
pub const WARP_FIELD_FLOATS: usize = WARP_FIELD_NX * WARP_FIELD_NY * 2;

/// Bilinearly sample the displacement field at `(fx, fy)` in UV space.
///
/// `field` holds `WARP_FIELD_FLOATS` values laid out row-major
/// (`[j * NX * 2 + i * 2]` = displacement of node `(i, j)`). Coordinates
/// outside `[0,1]` clamp to the border, matching texel-edge sampling.
pub fn sample_warp_field(field: &[f32], fx: f64, fy: f64) -> (f64, f64) {
    let last_x = (WARP_FIELD_NX - 1) as f64;
    let last_y = (WARP_FIELD_NY - 1) as f64;
    let u = (fx.clamp(0.0, 1.0)) * last_x;
    let v = (fy.clamp(0.0, 1.0)) * last_y;
    let iu = (u.floor() as usize).min(WARP_FIELD_NX - 2);
    let iv = (v.floor() as usize).min(WARP_FIELD_NY - 2);
    let du = u - iu as f64;
    let dv = v - iv as f64;

    let at = |i: usize, j: usize| -> (f64, f64) {
        let base = (j * WARP_FIELD_NX + i) * 2;
        (
            field[base] as f64,
            field[base + 1] as f64,
        )
    };
    let (a0, a1) = at(iu, iv);
    let (b0, b1) = at(iu + 1, iv);
    let (c0, c1) = at(iu, iv + 1);
    let (d0, d1) = at(iu + 1, iv + 1);
    let top0 = a0 * (1.0 - du) + b0 * du;
    let top1 = a1 * (1.0 - du) + b1 * du;
    let bot0 = c0 * (1.0 - du) + d0 * du;
    let bot1 = c1 * (1.0 - du) + d1 * du;
    (
        top0 * (1.0 - dv) + bot0 * dv,
        top1 * (1.0 - dv) + bot1 * dv,
    )
}

/// Motion-vector field, matching MilkDrop's `DrawMotionVectors` +
/// `ReversePropagatePoint` conventions:
///
/// * grid points sit at `(i + 0.25) / (n + frac + 0.25 - 1)` with the
///   fractional part of mv_x/mv_y folded into the denominator,
/// * mv_dx offsets X positively, mv_dy offsets Y NEGATIVELY,
/// * out-of-range vectors are skipped — but emitted as zero-length
///   (degenerate) segments so vertex counts stay deterministic for GPU
///   plan synthesis,
/// * each trail shows where the point came from: the displacement is the
///   REVERSE of the warp flow, scaled by mv_l,
/// * trails shorter than one texel are stretched to minimum length,
/// * positions map to NDC directly (`*2-1`, no aspect correction),
/// * the flow is looked up by BILINEAR INTERPOLATION of the real warp
///   field (MilkDrop2's mesh propagation) whenever the engine provides
///   one; otherwise the first-order analytic flow at the point stands in.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_motion_vectors(
    context: &nseel2::Scope,
    aspectx: f64,
    aspecty: f64,
    warp_field: Option<&[f32]>,
    out_vertices: &mut Vec<GeometryVertex>,
    out_draw_calls: &mut Vec<DynamicDrawCall>,
    sources: &mut Vec<crate::math_engine::GeomDrawSource>,
) {
    // Aspect multipliers are accepted for signature stability with the other
    // generators; MilkDrop does NOT aspect-correct motion vectors.
    let _ = (aspectx, aspecty);

    let default_of = |name: &str| crate::defaults::get_milkdrop_default(name);
    let mv_a = scope_get_or(context, "mv_a", default_of("mv_a"));
    if mv_a < 0.001 {
        return;
    }

    // Reference grid: integer counts + fractional remainders (clamped).
    let mv_x_raw = scope_get_or(context, "mv_x", default_of("mv_x"));
    let mv_y_raw = scope_get_or(context, "mv_y", default_of("mv_y"));
    let mut n_x = mv_x_raw.trunc().max(0.0) as usize;
    let mut n_y = mv_y_raw.trunc().max(0.0) as usize;
    let mut frac_x = mv_x_raw - n_x as f64;
    let mut frac_y = mv_y_raw - n_y as f64;
    if n_x > 64 {
        n_x = 64;
        frac_x = 0.0;
    }
    if n_y > 48 {
        n_y = 48;
        frac_y = 0.0;
    }
    // Reference clamps the fractional remainders into [0,1].
    frac_x = frac_x.clamp(0.0, 1.0);
    frac_y = frac_y.clamp(0.0, 1.0);
    if n_x == 0 || n_y == 0 {
        return;
    }

    let mv_l = scope_get_or(context, "mv_l", default_of("mv_l"));
    let mv_r = scope_get_or(context, "mv_r", default_of("mv_r")) as f32;
    let mv_g = scope_get_or(context, "mv_g", default_of("mv_g")) as f32;
    let mv_b = scope_get_or(context, "mv_b", default_of("mv_b")) as f32;
    let mv_a = mv_a as f32;

    let dx = scope_get_or(context, "dx", default_of("dx"));
    let dy = scope_get_or(context, "dy", default_of("dy"));
    let cx = scope_get_or(context, "cx", default_of("cx"));
    let cy = scope_get_or(context, "cy", default_of("cy"));
    let zoom = scope_get_or(context, "zoom", default_of("zoom"));
    let rot = scope_get_or(context, "rot", default_of("rot"));

    let mv_dx = scope_get_or(context, "mv_dx", default_of("mv_dx"));
    let mv_dy = scope_get_or(context, "mv_dy", default_of("mv_dy"));

    // Minimum trail length: one texel of the render target.
    let resolution_w = scope_get_or(context, "resolution_w", 320.0).max(1.0);
    let min_len = 1.0 / resolution_w;

    let start_offset = out_vertices.len() as u32;

    for gy in 0..n_y {
        // fy: inset grid position, then shifted by the (negated) Y offset.
        let mut fy =
            (gy as f64 + 0.25) / (n_y as f64 + frac_y + 0.25 - 1.0);
        fy -= mv_dy;
        let row_visible = fy > 0.0001 && fy < 0.9999;
        if !row_visible {
            // Whole row off-screen: emit collapsed segments at each grid
            // column so the pair count stays n_x * n_y (GPU plan parity).
            for gx in 0..n_x {
                let fx =
                    (gx as f64 + 0.25) / (n_x as f64 + frac_x + 0.25 - 1.0)
                        + mv_dx;
                push_pair(out_vertices, fx, fy, fx, fy, mv_r, mv_g, mv_b, mv_a);
            }
            continue;
        }
        for gx in 0..n_x {
            let mut fx =
                (gx as f64 + 0.25) / (n_x as f64 + frac_x + 0.25 - 1.0);
            fx += mv_dx;
            if fx <= 0.0001 || fx >= 0.9999 {
                // Skipped vector: emit a collapsed pair so the segment count
                // stays mx*my regardless of offsets (GPU plan parity).
                push_pair(out_vertices, fx, fy, fx, fy, mv_r, mv_g, mv_b, mv_a);
                continue;
            }

            // Warp flow at this point: bilinear lookup of the REAL
            // per-vertex-evolved displacement field when the engine built
            // one (MilkDrop2 mesh propagation), else the first-order
            // zoom/rot/shift flow around the rotation center. The trail
            // points WHERE THE PIXEL CAME FROM, i.e. against the flow.
            let (flow_x, flow_y) = match warp_field {
                Some(field) if field.len() >= WARP_FIELD_FLOATS => {
                    sample_warp_field(field, fx, fy)
                }
                _ => {
                    let fx_flow =
                        dx + (fx - cx) * (zoom - 1.0) - (fy - cy) * rot;
                    let fy_flow =
                        dy + (fy - cy) * (zoom - 1.0) + (fx - cx) * rot;
                    (fx_flow, fy_flow)
                }
            };

            let mut d_x = -flow_x * mv_l;
            let mut d_y = -flow_y * mv_l;

            // Enforce a minimum trail length so near-static fields still
            // show visible dots/short lines.
            let len = (d_x * d_x + d_y * d_y).sqrt();
            if len <= min_len {
                if len > 1e-8 {
                    let scale = min_len / len;
                    d_x *= scale;
                    d_y *= scale;
                } else {
                    d_x = min_len;
                    d_y = min_len;
                }
            }

            push_pair(
                out_vertices,
                fx,
                fy,
                fx + d_x,
                fy + d_y,
                mv_r,
                mv_g,
                mv_b,
                mv_a,
            );
        }
    }

    let end_offset = out_vertices.len() as u32;
    let count = end_offset - start_offset;
    if count > 0 {
        out_draw_calls.push(DynamicDrawCall {
            pipeline_type: "line".to_string(), // drawn as standard lines
            vertex_offset: start_offset,
            vertex_count: count,
        });
        sources.push(crate::math_engine::GeomDrawSource::MotionVectors);
    }
}

#[allow(clippy::too_many_arguments)]
fn push_pair(
    out_vertices: &mut Vec<GeometryVertex>,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
) {
    out_vertices.push(GeometryVertex {
        position: [(x0 * 2.0 - 1.0) as f32, (y0 * 2.0 - 1.0) as f32],
        color: [r, g, b, a],
        uv: [0.0, 0.0],
    });
    out_vertices.push(GeometryVertex {
        position: [(x1 * 2.0 - 1.0) as f32, (y1 * 2.0 - 1.0) as f32],
        color: [r, g, b, a],
        uv: [0.0, 0.0],
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope_with(pairs: &[(&str, f64)]) -> nseel2::Scope {
        let mut s = nseel2::Scope::new();
        for (k, v) in pairs {
            s.set(k, *v);
        }
        s
    }

    fn base_pairs() -> Vec<(&'static str, f64)> {
        vec![
            ("mv_a", 1.0),
            ("mv_r", 1.0),
            ("mv_g", 1.0),
            ("mv_b", 1.0),
            ("mv_l", 1.0),
            ("zoom", 1.0),
            ("rot", 0.0),
            ("dx", 0.0),
            ("dy", 0.0),
            ("cx", 0.5),
            ("cy", 0.5),
            ("mv_dx", 0.0),
            ("mv_dy", 0.0),
            ("resolution_w", 1000.0),
        ]
    }

    #[test]
    fn grid_layout_and_collapsed_offscreen_pairs() {
        // 2x2 grid: denominators are (2 + 0 + 0.25 - 1) = 1.25, so the
        // second row/column lands exactly at 1.0 -> off-screen -> collapsed.
        let mut pairs = base_pairs();
        pairs.push(("mv_x", 2.0));
        pairs.push(("mv_y", 2.0));
        let ctx = scope_with(&pairs);
        let mut verts = Vec::new();
        let mut calls = Vec::new();
        let mut sources = Vec::new();
        evaluate_motion_vectors(
            &ctx,
            1.0,
            1.0,
            None,
            &mut verts, &mut calls, &mut sources);

        // Always mx*my pairs regardless of skips.
        assert_eq!(verts.len(), 8);
        // Visible point (0.2, 0.2): static field stretches to min length.
        assert!((verts[0].position[0] - (-0.6)).abs() < 1e-6);
        let min_ndc = ((0.001) * 2.0) as f32;
        assert!((verts[1].position[0] - (-0.6 + min_ndc)).abs() < 1e-5);
        // Collapsed pair keeps both endpoints identical.
        assert_eq!(verts[2].position, verts[3].position);
        assert!((verts[2].position[0] - 1.0).abs() < 1e-6);
        assert!(calls.len() == 1 && calls[0].vertex_count == 8);
    }

    #[test]
    fn trails_point_against_the_flow() {
        // Zoom-in > 1 pushes content outward; trails must point inward.
        let mut pairs = base_pairs();
        pairs.push(("mv_x", 3.0));
        pairs.push(("mv_y", 3.0));
        pairs.push(("zoom", 1.21));
        let ctx = scope_with(&pairs);
        let mut verts = Vec::new();
        let mut calls = Vec::new();
        let mut sources = Vec::new();
        evaluate_motion_vectors(
            &ctx,
            1.0,
            1.0,
            None,
            &mut verts, &mut calls, &mut sources);

        // Center-ish grid point i=1: fx = 1.25/2.25 ≈ 0.5556 (right of
        // center) — its trail end must sit LEFT of its start.
        let idx = 4; // row 1, col 1 of the 3x3 grid
        let start = verts[idx * 2].position[0];
        let end = verts[idx * 2 + 1].position[0];
        assert!(end < start, "inward trail expected: {start} -> {end}");
    }

    #[test]
    fn zero_alpha_emits_nothing() {
        let mut pairs = base_pairs();
        pairs.push(("mv_x", 4.0));
        pairs.push(("mv_y", 4.0));
        pairs.push(("mv_a", 0.0));
        let ctx = scope_with(&pairs);
        let mut verts = Vec::new();
        let mut calls = Vec::new();
        let mut sources = Vec::new();
        evaluate_motion_vectors(
            &ctx,
            1.0,
            1.0,
            None,
            &mut verts, &mut calls, &mut sources);
        assert!(verts.is_empty() && calls.is_empty());
    }
}
