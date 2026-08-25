use crate::nseel2_bridge::scope_get_or;
use crate::vertex_types::{DynamicDrawCall, GeometryVertex};

pub fn evaluate_motion_vectors(
    context: &nseel2::Scope,
    aspectx: f64,
    aspecty: f64,
    out_vertices: &mut Vec<GeometryVertex>,
    out_draw_calls: &mut Vec<DynamicDrawCall>,
    sources: &mut Vec<crate::math_engine::GeomDrawSource>,
) {
    let mv_a = scope_get_or(
        context,
        "mv_a",
        crate::defaults::get_milkdrop_default("mv_a"),
    );
    if mv_a <= 0.0 {
        return;
    }

    let mv_x = scope_get_or(
        context,
        "mv_x",
        crate::defaults::get_milkdrop_default("mv_x"),
    ) as usize;
    let mv_y = scope_get_or(
        context,
        "mv_y",
        crate::defaults::get_milkdrop_default("mv_y"),
    ) as usize;
    let mv_l = scope_get_or(
        context,
        "mv_l",
        crate::defaults::get_milkdrop_default("mv_l"),
    );

    let mv_r = scope_get_or(
        context,
        "mv_r",
        crate::defaults::get_milkdrop_default("mv_r"),
    ) as f32;
    let mv_g = scope_get_or(
        context,
        "mv_g",
        crate::defaults::get_milkdrop_default("mv_g"),
    ) as f32;
    let mv_b = scope_get_or(
        context,
        "mv_b",
        crate::defaults::get_milkdrop_default("mv_b"),
    ) as f32;
    let mv_a = mv_a as f32;

    let dx = scope_get_or(context, "dx", crate::defaults::get_milkdrop_default("dx"));
    let dy = scope_get_or(context, "dy", crate::defaults::get_milkdrop_default("dy"));
    let cx = scope_get_or(context, "cx", crate::defaults::get_milkdrop_default("cx"));
    let cy = scope_get_or(context, "cy", crate::defaults::get_milkdrop_default("cy"));
    let zoom = scope_get_or(
        context,
        "zoom",
        crate::defaults::get_milkdrop_default("zoom"),
    );
    let rot = scope_get_or(context, "rot", crate::defaults::get_milkdrop_default("rot"));

    let mv_dx = scope_get_or(
        context,
        "mv_dx",
        crate::defaults::get_milkdrop_default("mv_dx"),
    );
    let mv_dy = scope_get_or(
        context,
        "mv_dy",
        crate::defaults::get_milkdrop_default("mv_dy"),
    );

    if mv_x == 0 || mv_y == 0 {
        return;
    }

    let start_offset = out_vertices.len() as u32;

    for gy in 0..mv_y {
        let y_base = if mv_y > 1 {
            gy as f64 / (mv_y - 1) as f64
        } else {
            0.5
        };
        let y = (y_base + mv_dy).clamp(0.0, 1.0);
        for gx in 0..mv_x {
            let x_base = if mv_x > 1 {
                gx as f64 / (mv_x - 1) as f64
            } else {
                0.5
            };
            let x = (x_base + mv_dx).clamp(0.0, 1.0);

            // Compute displacements
            let vx = dx + (x - cx) * (zoom - 1.0) - (y - cy) * rot;
            let vy = dy + (y - cy) * (zoom - 1.0) + (x - cx) * rot;

            // Start and end points in NDC space, corrected for aspect ratio
            let start_x = (x * 2.0 - 1.0) * aspectx;
            let start_y = (y * 2.0 - 1.0) * aspecty;
            let end_x = ((x + vx * mv_l) * 2.0 - 1.0) * aspectx;
            let end_y = ((y + vy * mv_l) * 2.0 - 1.0) * aspecty;

            out_vertices.push(GeometryVertex {
                position: [start_x as f32, start_y as f32],
                color: [mv_r, mv_g, mv_b, mv_a],
                uv: [0.0, 0.0],
            });
            out_vertices.push(GeometryVertex {
                position: [end_x as f32, end_y as f32],
                color: [mv_r, mv_g, mv_b, mv_a],
                uv: [0.0, 0.0],
            });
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
