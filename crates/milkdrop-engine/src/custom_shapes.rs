use std::collections::HashMap;

use evalexpr::*;

use crate::math_context::{eval_node_with_fallback, get_context_f64, get_map_f64, upsert};
use crate::vertex_context::VertexContext;
use crate::vertex_types::{DynamicDrawCall, GeometryVertex};

const T_VAR_NAMES: [&str; 8] = ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8"];

pub fn evaluate_shapes(
    context: &HashMapContext,
    shape_per_frame_ast: &[Vec<Node>; 4],
    shape_init_states: &[HashMap<String, Value>],
    shape_states: &mut [Vec<HashMap<String, Value>>],
    out_vertices: &mut Vec<GeometryVertex>,
    out_draw_calls: &mut Vec<DynamicDrawCall>,
) {
    let aspectx = get_context_f64(context, "aspectx", 1.0);
    let aspecty = get_context_f64(context, "aspecty", 1.0);

    for s_idx in 0..4 {
        let enabled_key = format!("shapecode_{}_enabled", s_idx);
        let enabled = get_context_f64(context, &enabled_key, 0.0) != 0.0;
        if !enabled {
            continue;
        }

        let s_x = get_context_f64(context, &format!("shapecode_{}_x", s_idx), 0.5);
        let s_y = get_context_f64(context, &format!("shapecode_{}_y", s_idx), 0.5);
        let s_rad = get_context_f64(context, &format!("shapecode_{}_rad", s_idx), 0.1);
        let s_ang = get_context_f64(context, &format!("shapecode_{}_ang", s_idx), 0.0);
        let s_r = get_context_f64(context, &format!("shapecode_{}_r", s_idx), 1.0);
        let s_g = get_context_f64(context, &format!("shapecode_{}_g", s_idx), 1.0);
        let s_b = get_context_f64(context, &format!("shapecode_{}_b", s_idx), 1.0);
        let s_a = get_context_f64(context, &format!("shapecode_{}_a", s_idx), 1.0);

        let s_r2 = get_context_f64(context, &format!("shapecode_{}_r2", s_idx), s_r);
        let s_g2 = get_context_f64(context, &format!("shapecode_{}_g2", s_idx), s_g);
        let s_b2 = get_context_f64(context, &format!("shapecode_{}_b2", s_idx), s_b);
        let s_a2 = get_context_f64(context, &format!("shapecode_{}_a2", s_idx), s_a);

        let s_border_r = get_context_f64(context, &format!("shapecode_{}_border_r", s_idx), 1.0);
        let s_border_g = get_context_f64(context, &format!("shapecode_{}_border_g", s_idx), 1.0);
        let s_border_b = get_context_f64(context, &format!("shapecode_{}_border_b", s_idx), 1.0);
        let s_border_a = get_context_f64(context, &format!("shapecode_{}_border_a", s_idx), 0.0);

        let s_textured =
            get_context_f64(context, &format!("shapecode_{}_textured", s_idx), 0.0) != 0.0;
        let s_tex_ang = get_context_f64(context, &format!("shapecode_{}_tex_ang", s_idx), 0.0);
        let s_tex_zoom = get_context_f64(context, &format!("shapecode_{}_tex_zoom", s_idx), 1.0);
        let mut sides =
            get_context_f64(context, &format!("shapecode_{}_sides", s_idx), 4.0) as usize;
        sides = sides.clamp(3, 100);
        let num_inst =
            get_context_f64(context, &format!("shapecode_{}_num_inst", s_idx), 1.0) as usize;
        let num_inst = num_inst.clamp(1, 1024);
        let additive =
            get_context_f64(context, &format!("shapecode_{}_additive", s_idx), 0.0) != 0.0;
        let thick_outline =
            get_context_f64(context, &format!("shapecode_{}_thickoutline", s_idx), 0.0) != 0.0;

        let states_len = shape_states[s_idx].len();
        if states_len < num_inst {
            shape_states[s_idx].resize(num_inst, shape_init_states[s_idx].clone());
        }

        #[allow(clippy::needless_range_loop)]
        for inst in 0..num_inst {
            let mut local_vars = shape_states[s_idx][inst].clone();

            // Clear standard read-only inputs so they don't shadow updates from parent context
            local_vars.retain(|k, _| {
                if k.len() > 1
                    && k.as_bytes()[0] == b'q'
                    && let Ok(n) = k[1..].parse::<u32>()
                {
                    return !(1..=32).contains(&n);
                }
                !matches!(
                    k.as_str(),
                    "time"
                        | "fps"
                        | "frame"
                        | "bass"
                        | "mid"
                        | "treble"
                        | "treb"
                        | "bass_att"
                        | "mid_att"
                        | "treble_att"
                        | "treb_att"
                        | "aspectx"
                        | "aspecty"
                        | "pixelsx"
                        | "pixelsy"
                        | "resolution_w"
                        | "resolution_h"
                        | "meshx"
                        | "meshy"
                )
            });

            upsert(&mut local_vars, "instance", Value::Float(inst as f64));
            upsert(&mut local_vars, "num_inst", Value::Float(num_inst as f64));
            upsert(&mut local_vars, "x", Value::Float(s_x));
            upsert(&mut local_vars, "y", Value::Float(s_y));
            upsert(&mut local_vars, "rad", Value::Float(s_rad));
            upsert(&mut local_vars, "ang", Value::Float(s_ang));
            upsert(&mut local_vars, "r", Value::Float(s_r));
            upsert(&mut local_vars, "g", Value::Float(s_g));
            upsert(&mut local_vars, "b", Value::Float(s_b));
            upsert(&mut local_vars, "a", Value::Float(s_a));
            upsert(&mut local_vars, "r2", Value::Float(s_r2));
            upsert(&mut local_vars, "g2", Value::Float(s_g2));
            upsert(&mut local_vars, "b2", Value::Float(s_b2));
            upsert(&mut local_vars, "a2", Value::Float(s_a2));
            upsert(&mut local_vars, "border_r", Value::Float(s_border_r));
            upsert(&mut local_vars, "border_g", Value::Float(s_border_g));
            upsert(&mut local_vars, "border_b", Value::Float(s_border_b));
            upsert(&mut local_vars, "border_a", Value::Float(s_border_a));
            upsert(&mut local_vars, "sides", Value::Float(sides as f64));
            upsert(
                &mut local_vars,
                "textured",
                Value::Float(if s_textured { 1.0 } else { 0.0 }),
            );
            upsert(&mut local_vars, "tex_ang", Value::Float(s_tex_ang));
            upsert(&mut local_vars, "tex_zoom", Value::Float(s_tex_zoom));

            for t_key in T_VAR_NAMES {
                let val = get_context_f64(context, t_key, 0.0);
                upsert(&mut local_vars, t_key, Value::Float(val));
            }

            {
                let mut shape_ctx = VertexContext {
                    local_vars: &mut local_vars,
                    parent: context,
                };

                for node in &shape_per_frame_ast[s_idx] {
                    // D-04: AST walker enables loop()/while() in custom_shape
                    // per_frame expressions. Transparent for other statements.
                    let _ = eval_node_with_fallback(node, &mut shape_ctx);
                }
            }

            shape_states[s_idx][inst] = local_vars.clone();

            let fx = get_map_f64(&local_vars, "x", s_x);
            let fy = get_map_f64(&local_vars, "y", s_y);
            let frad = get_map_f64(&local_vars, "rad", s_rad);
            let fang = get_map_f64(&local_vars, "ang", s_ang);
            let fr = get_map_f64(&local_vars, "r", s_r);
            let fg = get_map_f64(&local_vars, "g", s_g);
            let fb = get_map_f64(&local_vars, "b", s_b);
            let fa = get_map_f64(&local_vars, "a", s_a);
            let fr2 = get_map_f64(&local_vars, "r2", s_r2);
            let fg2 = get_map_f64(&local_vars, "g2", s_g2);
            let fb2 = get_map_f64(&local_vars, "b2", s_b2);
            let fa2 = get_map_f64(&local_vars, "a2", s_a2);
            let fborder_r = get_map_f64(&local_vars, "border_r", s_border_r);
            let fborder_g = get_map_f64(&local_vars, "border_g", s_border_g);
            let fborder_b = get_map_f64(&local_vars, "border_b", s_border_b);
            let fborder_a = get_map_f64(&local_vars, "border_a", s_border_a);
            let fsides = get_map_f64(&local_vars, "sides", sides as f64) as usize;
            let fsides = fsides.clamp(3, 100);
            let _ftextured =
                get_map_f64(&local_vars, "textured", if s_textured { 1.0 } else { 0.0 }) != 0.0;
            let _ftex_ang = get_map_f64(&local_vars, "tex_ang", s_tex_ang);
            let _ftex_zoom = get_map_f64(&local_vars, "tex_zoom", s_tex_zoom);

            let cx = fx * 2.0 - 1.0;
            let cy = fy * 2.0 - 1.0;

            let center_vertex = GeometryVertex {
                position: [cx as f32, cy as f32],
                color: [fr as f32, fg as f32, fb as f32, fa as f32],
            };

            let mut perimeter = Vec::with_capacity(fsides);
            for j in 0..fsides {
                let theta = fang + (j as f64) * 2.0 * std::f64::consts::PI / (fsides as f64);
                let vx = cx + frad * 2.0 * theta.cos() * aspectx;
                let vy = cy + frad * 2.0 * theta.sin() * aspecty;
                perimeter.push(GeometryVertex {
                    position: [vx as f32, vy as f32],
                    color: [fr2 as f32, fg2 as f32, fb2 as f32, fa2 as f32],
                });
            }

            let mut shape_vertices = Vec::with_capacity(fsides * 3);
            for j in 0..fsides {
                shape_vertices.push(center_vertex);
                shape_vertices.push(perimeter[j]);
                shape_vertices.push(perimeter[(j + 1) % fsides]);
            }

            let fill_pipeline = if additive {
                "shape_fill_additive"
            } else {
                "shape_fill"
            };
            let fill_offset = out_vertices.len() as u32;
            let fill_count = shape_vertices.len() as u32;
            out_vertices.extend(shape_vertices);

            out_draw_calls.push(DynamicDrawCall {
                pipeline_type: fill_pipeline.to_string(),
                vertex_offset: fill_offset,
                vertex_count: fill_count,
            });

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
                    let theta = fang + (idx as f64) * 2.0 * std::f64::consts::PI / (fsides as f64);
                    let ox = (theta.cos() as f32) * thickness * aspectx as f32;
                    let oy = (theta.sin() as f32) * thickness * aspecty as f32;
                    border_vertices.push(GeometryVertex {
                        position: [inner_pos[0], inner_pos[1]],
                        color: border_color,
                    });
                    border_vertices.push(GeometryVertex {
                        position: [inner_pos[0] + ox, inner_pos[1] + oy],
                        color: border_color,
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
                        let theta =
                            fang + (idx as f64) * 2.0 * std::f64::consts::PI / (fsides as f64);
                        let ox = (theta.cos() as f32) * thick * aspectx as f32;
                        let oy = (theta.sin() as f32) * thick * aspecty as f32;
                        thick_vertices.push(GeometryVertex {
                            position: [inner_pos[0] + ox, inner_pos[1] + oy],
                            color: border_color,
                        });
                        thick_vertices.push(GeometryVertex {
                            position: [inner_pos[0] + ox * 1.5, inner_pos[1] + oy * 1.5],
                            color: border_color,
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
                }
            }
        }
    }
}
