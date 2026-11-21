use crate::nseel2_bridge::{scope_get_or, scrub_readonly_inputs};
use crate::vertex_types::{DynamicDrawCall, GeometryVertex};

const T_VAR_NAMES: [&str; 8] = ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8"];

// Signature mirrors the MilkDrop shape pipeline (4 slots, init/live state,
// vertex + draw-call outputs); bundling into a struct would obscure callers.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_shapes(
    context: &nseel2::Scope,
    interp: &mut nseel2::Interpreter,
    shape_per_frame_prog: &[nseel2::Program; 4],
    shape_init_states: &[nseel2::Scope],
    shape_states: &mut [Vec<nseel2::Scope>],
    out_vertices: &mut Vec<GeometryVertex>,
    out_draw_calls: &mut Vec<DynamicDrawCall>,
    sources: &mut Vec<crate::math_engine::GeomDrawSource>,
) {
    let aspectx = scope_get_or(context, "aspectx", 1.0);
    let aspecty = scope_get_or(context, "aspecty", 1.0);

    for s_idx in 0..4 {
        let enabled_key = format!("shapecode_{}_enabled", s_idx);
        let enabled = scope_get_or(context, &enabled_key, 0.0) != 0.0;
        if !enabled {
            continue;
        }

        let s_x = scope_get_or(context, &format!("shapecode_{}_x", s_idx), 0.5);
        let s_y = scope_get_or(context, &format!("shapecode_{}_y", s_idx), 0.5);
        let s_rad = scope_get_or(context, &format!("shapecode_{}_rad", s_idx), 0.1);
        let s_ang = scope_get_or(context, &format!("shapecode_{}_ang", s_idx), 0.0);
        // Defaults are MilkDrop2's baked CState values (center red, edge
        // green) — secondaries do NOT fall back to the center color.
        let s_r = scope_get_or(context, &format!("shapecode_{}_r", s_idx), 1.0);
        let s_g = scope_get_or(context, &format!("shapecode_{}_g", s_idx), 0.0);
        let s_b = scope_get_or(context, &format!("shapecode_{}_b", s_idx), 0.0);
        let s_a = scope_get_or(context, &format!("shapecode_{}_a", s_idx), 1.0);

        let s_r2 = scope_get_or(context, &format!("shapecode_{}_r2", s_idx), 0.0);
        let s_g2 = scope_get_or(context, &format!("shapecode_{}_g2", s_idx), 1.0);
        let s_b2 = scope_get_or(context, &format!("shapecode_{}_b2", s_idx), 0.0);
        let s_a2 = scope_get_or(context, &format!("shapecode_{}_a2", s_idx), 0.0);

        let s_border_r = scope_get_or(context, &format!("shapecode_{}_border_r", s_idx), 1.0);
        let s_border_g = scope_get_or(context, &format!("shapecode_{}_border_g", s_idx), 1.0);
        let s_border_b = scope_get_or(context, &format!("shapecode_{}_border_b", s_idx), 1.0);
        let s_border_a = scope_get_or(context, &format!("shapecode_{}_border_a", s_idx), 0.1);

        let s_textured =
            scope_get_or(context, &format!("shapecode_{}_textured", s_idx), 0.0) != 0.0;
        let s_tex_ang = scope_get_or(context, &format!("shapecode_{}_tex_ang", s_idx), 0.0);
        let s_tex_zoom = scope_get_or(context, &format!("shapecode_{}_tex_zoom", s_idx), 1.0);
        let mut sides = scope_get_or(context, &format!("shapecode_{}_sides", s_idx), 4.0) as usize;
        sides = sides.clamp(3, 100);
        let num_inst =
            scope_get_or(context, &format!("shapecode_{}_num_inst", s_idx), 1.0) as usize;
        let num_inst = num_inst.clamp(1, 1024);
        let additive = scope_get_or(context, &format!("shapecode_{}_additive", s_idx), 0.0) != 0.0;
        let thick_outline =
            scope_get_or(context, &format!("shapecode_{}_thickoutline", s_idx), 0.0) != 0.0;

        // MilkDrop2/projectM parity: ONE variable store per shape SLOT,
        // shared across all instances within a frame. Instances execute in
        // order and each sees the previous instance's writes — preset
        // authors rely on this for roam/smear effects (and use
        // megabuf(instance) when they need per-instance memory). Only the
        // seeded builtins (x/y/rad/ang/colors/..., `instance`) are refreshed
        // per instance, mirroring projectM's per-instance LoadStateVariables
        // over a single per-shape context.
        if shape_states[s_idx].is_empty() {
            shape_states[s_idx].push(shape_init_states[s_idx].clone());
        }
        let mut local_vars = shape_states[s_idx][0].clone();

        // Clear standard read-only inputs so they don't shadow updates from parent context
        scrub_readonly_inputs(&mut local_vars);

        #[allow(clippy::needless_range_loop)]
        for inst in 0..num_inst {
            local_vars.set("instance", inst as f64);
            local_vars.set("num_inst", num_inst as f64);
            local_vars.set("x", s_x);
            local_vars.set("y", s_y);
            local_vars.set("rad", s_rad);
            local_vars.set("ang", s_ang);
            local_vars.set("r", s_r);
            local_vars.set("g", s_g);
            local_vars.set("b", s_b);
            local_vars.set("a", s_a);
            local_vars.set("r2", s_r2);
            local_vars.set("g2", s_g2);
            local_vars.set("b2", s_b2);
            local_vars.set("a2", s_a2);
            local_vars.set("border_r", s_border_r);
            local_vars.set("border_g", s_border_g);
            local_vars.set("border_b", s_border_b);
            local_vars.set("border_a", s_border_a);
            local_vars.set("sides", sides as f64);
            local_vars.set("textured", if s_textured { 1.0 } else { 0.0 });
            local_vars.set("tex_ang", s_tex_ang);
            local_vars.set("tex_zoom", s_tex_zoom);

            for t_key in T_VAR_NAMES {
                let val = scope_get_or(context, t_key, 0.0);
                local_vars.set(t_key, val);
            }

            let errs = interp.eval_program_chained_tolerant(
                &shape_per_frame_prog[s_idx],
                &mut local_vars,
                context,
            );
            for e in &errs {
                tracing::warn!("custom shape {s_idx} per-frame statement error: {e}");
            }

            let fx = scope_get_or(&local_vars, "x", s_x);
            let fy = scope_get_or(&local_vars, "y", s_y);
            let frad = scope_get_or(&local_vars, "rad", s_rad);
            let fang = scope_get_or(&local_vars, "ang", s_ang);
            let fr = scope_get_or(&local_vars, "r", s_r);
            let fg = scope_get_or(&local_vars, "g", s_g);
            let fb = scope_get_or(&local_vars, "b", s_b);
            let fa = scope_get_or(&local_vars, "a", s_a);
            let fr2 = scope_get_or(&local_vars, "r2", s_r2);
            let fg2 = scope_get_or(&local_vars, "g2", s_g2);
            let fb2 = scope_get_or(&local_vars, "b2", s_b2);
            let fa2 = scope_get_or(&local_vars, "a2", s_a2);
            let fborder_r = scope_get_or(&local_vars, "border_r", s_border_r);
            let fborder_g = scope_get_or(&local_vars, "border_g", s_border_g);
            let fborder_b = scope_get_or(&local_vars, "border_b", s_border_b);
            let fborder_a = scope_get_or(&local_vars, "border_a", s_border_a);
            let fsides = scope_get_or(&local_vars, "sides", sides as f64) as usize;
            let fsides = fsides.clamp(3, 100);
            let ftextured =
                scope_get_or(&local_vars, "textured", if s_textured { 1.0 } else { 0.0 }) != 0.0;
            let ftex_ang = scope_get_or(&local_vars, "tex_ang", s_tex_ang);
            let ftex_zoom = scope_get_or(&local_vars, "tex_zoom", s_tex_zoom);

            let cx = fx * 2.0 - 1.0;
            let cy = fy * -2.0 + 1.0;

            // MilkDrop's exact corner/UV conventions (the source marks them
            // "DON'T TOUCH"): corners are rotated by ang + PI/4, the radius
            // is used directly (no doubling), and textured UVs are computed
            // from each corner's own angle as
            //   uv = 0.5 + 0.5 * cos/sin(corner_angle) / tex_zoom (*aspectY on U).
            const SHAPE_PHASE: f64 = std::f64::consts::FRAC_PI_4;
            let corner_theta = |j: usize| {
                fang + SHAPE_PHASE + (j as f64) * 2.0 * std::f64::consts::PI / (fsides as f64)
            };
            let uv_theta = |j: usize| {
                ftex_ang + SHAPE_PHASE + (j as f64) * 2.0 * std::f64::consts::PI / (fsides as f64)
            };
            let corner_uv = |j: usize| -> [f32; 2] {
                if !ftextured {
                    return [0.0, 0.0];
                }
                let t = uv_theta(j);
                [
                    (0.5 + 0.5 * t.cos() / ftex_zoom * aspectx) as f32,
                    (0.5 + 0.5 * t.sin() / ftex_zoom) as f32,
                ]
            };

            let center_vertex = GeometryVertex {
                position: [cx as f32, cy as f32],
                color: [fr as f32, fg as f32, fb as f32, fa as f32],
                uv: if ftextured { [0.5, 0.5] } else { [0.0, 0.0] },
            };

            let mut perimeter = Vec::with_capacity(fsides);
            for j in 0..fsides {
                let theta = corner_theta(j);
                let vx = cx + frad * theta.cos() * aspectx;
                let vy = cy + frad * theta.sin() * aspecty;
                perimeter.push(GeometryVertex {
                    position: [vx as f32, vy as f32],
                    color: [fr2 as f32, fg2 as f32, fb2 as f32, fa2 as f32],
                    uv: corner_uv(j),
                });
            }

            let mut shape_vertices = Vec::with_capacity(fsides * 3);
            for j in 0..fsides {
                shape_vertices.push(center_vertex);
                shape_vertices.push(perimeter[j]);
                shape_vertices.push(perimeter[(j + 1) % fsides]);
            }

            let fill_pipeline = match (ftextured, additive) {
                (true, true) => "shape_fill_textured_additive",
                (true, false) => "shape_fill_textured",
                (false, true) => "shape_fill_additive",
                (false, false) => "shape_fill",
            };
            let fill_offset = out_vertices.len() as u32;
            let fill_count = shape_vertices.len() as u32;
            out_vertices.extend(shape_vertices);

            out_draw_calls.push(DynamicDrawCall {
                pipeline_type: fill_pipeline.to_string(),
                vertex_offset: fill_offset,
                vertex_count: fill_count,
            });
            sources.push(crate::math_engine::GeomDrawSource::Shape(s_idx));

            if fborder_a > 0.0 {
                // project-m draws shape borders as a closed triangle strip wrapping
                // the perimeter, with an outward offset so the outline has actual
                // visual width (not the 1px hardware line the prior code produced).
                // The thickness scales with the shape radius so the border stays
                // proportional to the shape rather than to screen pixels.
                let thickness = ((frad * 0.05) as f32).max(0.002);
                let mut border_vertices = Vec::with_capacity(2 * (fsides + 1));
                let border_color = [
                    fborder_r as f32,
                    fborder_g as f32,
                    fborder_b as f32,
                    fborder_a as f32,
                ];
                for j in 0..=fsides {
                    let idx = j % fsides;
                    let inner_pos = perimeter[idx].position;
                    let theta = corner_theta(idx);
                    let ox = (theta.cos() as f32) * thickness * aspectx as f32;
                    let oy = (theta.sin() as f32) * thickness * aspecty as f32;
                    border_vertices.push(GeometryVertex {
                        position: [inner_pos[0], inner_pos[1]],
                        color: border_color,
                        uv: [0.0, 0.0],
                    });
                    border_vertices.push(GeometryVertex {
                        position: [inner_pos[0] + ox, inner_pos[1] + oy],
                        color: border_color,
                        uv: [0.0, 0.0],
                    });
                }

                let border_pipeline = if additive {
                    "border_additive"
                } else {
                    "border"
                };
                let border_offset = out_vertices.len() as u32;
                let border_count = border_vertices.len() as u32;
                out_vertices.extend(border_vertices);

                out_draw_calls.push(DynamicDrawCall {
                    pipeline_type: border_pipeline.to_string(),
                    vertex_offset: border_offset,
                    vertex_count: border_count,
                });
                sources.push(crate::math_engine::GeomDrawSource::Shape(s_idx));

                // thick_outline: draw a second offset strip slightly further out so
                // the outline visually doubles in width without increasing vertex count
                // of the primary strip (preserves the project-m aesthetic without
                // ballooning the geometry buffer).
                if thick_outline {
                    let thick = thickness * 2.0;
                    let mut thick_vertices = Vec::with_capacity(2 * (fsides + 1));
                    for j in 0..=fsides {
                        let idx = j % fsides;
                        let inner_pos = perimeter[idx].position;
                        let theta = corner_theta(idx);
                        let ox = (theta.cos() as f32) * thick * aspectx as f32;
                        let oy = (theta.sin() as f32) * thick * aspecty as f32;
                        thick_vertices.push(GeometryVertex {
                            position: [inner_pos[0] + ox, inner_pos[1] + oy],
                            color: border_color,
                            uv: [0.0, 0.0],
                        });
                        thick_vertices.push(GeometryVertex {
                            position: [inner_pos[0] + ox * 1.5, inner_pos[1] + oy * 1.5],
                            color: border_color,
                            uv: [0.0, 0.0],
                        });
                    }
                    let thick_offset = out_vertices.len() as u32;
                    let thick_count = thick_vertices.len() as u32;
                    out_vertices.extend(thick_vertices);

                    out_draw_calls.push(DynamicDrawCall {
                        pipeline_type: border_pipeline.to_string(),
                        vertex_offset: thick_offset,
                        vertex_count: thick_count,
                    });
                    sources.push(crate::math_engine::GeomDrawSource::Shape(s_idx));
                }
            }
            // Persist the shared slot scope once all instances ran.
            shape_states[s_idx][0] = local_vars.clone();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shape_center_y_flip() {
        let mut context = nseel2::Scope::new();
        context.set("shapecode_0_enabled", 1.0);
        context.set("shapecode_0_x", 0.5);
        context.set("shapecode_0_y", 0.2); // near top
        context.set("shapecode_0_sides", 3.0);
        context.set("shapecode_0_rad", 0.1);
        let mut interp = nseel2::Interpreter::new();
        let empty_prog = || nseel2::Program(vec![]);
        let per_frame_prog = [empty_prog(), empty_prog(), empty_prog(), empty_prog()];
        let init_states = vec![nseel2::Scope::new()];
        let mut states = [vec![nseel2::Scope::new()], vec![], vec![], vec![]];
        let mut vertices = Vec::new();
        let mut draw_calls = Vec::new();
        let mut sources = Vec::new();

        evaluate_shapes(
            &context,
            &mut interp,
            &per_frame_prog,
            &init_states,
            &mut states,
            &mut vertices,
            &mut draw_calls,
            &mut sources,
        );

        // Center vertex (vertex 0):
        // x = 0.5 * 2.0 - 1.0 = 0.0
        // y = 0.2 * -2.0 + 1.0 = 0.6 (top in NDC is positive)
        assert!(!vertices.is_empty());
        assert!((vertices[0].position[0] - 0.0).abs() < 1e-6);
        assert!(
            (vertices[0].position[1] - 0.6).abs() < 1e-6,
            "center y should be y * -2.0 + 1.0 = 0.6, got {}",
            vertices[0].position[1]
        );
    }

    #[test]
    fn test_shape_textured_uv_aspect_scaling() {
        let mut context = nseel2::Scope::new();
        context.set("shapecode_0_enabled", 1.0);
        context.set("shapecode_0_textured", 1.0);
        context.set("shapecode_0_tex_zoom", 1.0);
        context.set("shapecode_0_tex_ang", 0.0);
        context.set("shapecode_0_sides", 4.0);
        context.set("aspectx", 0.75); // landscape aspect ratio
        context.set("aspecty", 1.0);
        let mut interp = nseel2::Interpreter::new();
        let empty_prog = || nseel2::Program(vec![]);
        let per_frame_prog = [empty_prog(), empty_prog(), empty_prog(), empty_prog()];
        let init_states = vec![nseel2::Scope::new()];
        let mut states = [vec![nseel2::Scope::new()], vec![], vec![], vec![]];
        let mut vertices = Vec::new();
        let mut draw_calls = Vec::new();
        let mut sources = Vec::new();

        evaluate_shapes(
            &context,
            &mut interp,
            &per_frame_prog,
            &init_states,
            &mut states,
            &mut vertices,
            &mut draw_calls,
            &mut sources,
        );

        // In a 4-sided shape, the first perimeter vertex (vertex 1) has angle PI/4:
        // cos(PI/4) = sqrt(2)/2 ~= 0.70710678.
        // U should scale by aspectx (0.75): 0.5 + 0.5 * cos(PI/4) / 1.0 * 0.75
        let expected_u = (0.5 + 0.5 * (std::f64::consts::FRAC_PI_4).cos() * 0.75) as f32;
        assert!(!vertices.is_empty());
        assert!(
            (vertices[1].uv[0] - expected_u).abs() < 1e-5,
            "textured U should be scaled by aspectx (0.75), expected {}, got {}",
            expected_u,
            vertices[1].uv[0]
        );
    }
}
