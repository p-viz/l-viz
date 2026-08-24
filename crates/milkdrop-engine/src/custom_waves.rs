use std::collections::HashMap;

use evalexpr::*;

use crate::EngineAudio as AudioFeatures;
use crate::math_context::{eval_node_with_fallback, get_context_f64, get_map_f64, upsert};
use crate::vertex_context::VertexContext;
use crate::vertex_types::{DynamicDrawCall, GeometryVertex};

const T_VAR_NAMES: [&str; 8] = ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8"];

#[allow(clippy::too_many_arguments)]
pub fn evaluate_waves(
    context: &HashMapContext,
    features: &AudioFeatures,
    custom_wave_per_frame_ast: &[Vec<Node>; 4],
    custom_wave_per_point_ast: &[Vec<Node>; 4],
    custom_wave_states: &mut [HashMap<String, Value>; 4],
    custom_wave_t_vars: &mut [[f64; 8]; 4],
    out_vertices: &mut Vec<GeometryVertex>,
    out_draw_calls: &mut Vec<DynamicDrawCall>,
) {
    for w_idx in 0..4 {
        let enabled_key = format!("wavecode_{}_enabled", w_idx);
        let enabled = get_context_f64(context, &enabled_key, 0.0) != 0.0;
        if !enabled {
            continue;
        }

        let w_r = get_context_f64(context, &format!("wavecode_{}_r", w_idx), 1.0);
        let w_g = get_context_f64(context, &format!("wavecode_{}_g", w_idx), 1.0);
        let w_b = get_context_f64(context, &format!("wavecode_{}_b", w_idx), 1.0);
        let w_a = get_context_f64(context, &format!("wavecode_{}_a", w_idx), 1.0);
        let w_x = get_context_f64(context, &format!("wavecode_{}_x", w_idx), 0.5);
        let w_y = get_context_f64(context, &format!("wavecode_{}_y", w_idx), 0.5);
        let samples =
            get_context_f64(context, &format!("wavecode_{}_samples", w_idx), 512.0) as usize;
        let samples = samples.clamp(1, 1024);
        let b_spectrum =
            get_context_f64(context, &format!("wavecode_{}_bspectrum", w_idx), 0.0) != 0.0;
        let w_mode = get_context_f64(context, &format!("wavecode_{}_mode", w_idx), 1.0) as usize;
        let b_use_dots = if w_mode == 0 {
            true
        } else {
            get_context_f64(context, &format!("wavecode_{}_busedots", w_idx), 0.0) != 0.0
        };
        let b_draw_thick =
            get_context_f64(context, &format!("wavecode_{}_bdrawthick", w_idx), 0.0) != 0.0;
        let b_additive =
            get_context_f64(context, &format!("wavecode_{}_badditive", w_idx), 0.0) != 0.0;
        let scaling = get_context_f64(context, &format!("wavecode_{}_scaling", w_idx), 1.0);
        let smoothing = get_context_f64(context, &format!("wavecode_{}_smoothing", w_idx), 0.0);
        let sep = get_context_f64(context, &format!("wavecode_{}_sep", w_idx), 1.0) as usize;

        let mut wave_frame_vars = custom_wave_states[w_idx].clone();

        // Clear standard read-only inputs so they don't shadow updates from parent context
        wave_frame_vars.retain(|k, _| {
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

        upsert(&mut wave_frame_vars, "r", Value::Float(w_r));
        upsert(&mut wave_frame_vars, "g", Value::Float(w_g));
        upsert(&mut wave_frame_vars, "b", Value::Float(w_b));
        upsert(&mut wave_frame_vars, "a", Value::Float(w_a));
        upsert(&mut wave_frame_vars, "x", Value::Float(w_x));
        upsert(&mut wave_frame_vars, "y", Value::Float(w_y));
        for t_key in T_VAR_NAMES {
            let val = get_context_f64(context, t_key, 0.0);
            upsert(&mut wave_frame_vars, t_key, Value::Float(val));
        }

        {
            let mut wave_frame_ctx = VertexContext {
                local_vars: &mut wave_frame_vars,
                parent: context,
            };

            for node in &custom_wave_per_frame_ast[w_idx] {
                // D-04: AST walker enables loop()/while() in custom_wave
                // per_frame expressions. Transparent for other statements.
                let _ = eval_node_with_fallback(node, &mut wave_frame_ctx);
            }
        }

        custom_wave_states[w_idx] = wave_frame_vars.clone();

        let f_r = get_map_f64(&wave_frame_vars, "r", w_r);
        let f_g = get_map_f64(&wave_frame_vars, "g", w_g);
        let f_b = get_map_f64(&wave_frame_vars, "b", w_b);
        let f_a = get_map_f64(&wave_frame_vars, "a", w_a);
        for i in 1..=8 {
            custom_wave_t_vars[w_idx][i - 1] =
                get_map_f64(&wave_frame_vars, T_VAR_NAMES[i - 1], 0.0);
        }

        let samples_val = get_map_f64(&wave_frame_vars, "samples", samples as f64);
        let sample_count = (samples_val as usize).clamp(1, 512);

        if (b_use_dots && sample_count < 1) || (!b_use_dots && sample_count < 2) {
            continue;
        }

        let sep = sep.min(511);
        let offset1 = if b_spectrum {
            0
        } else {
            ((512 - sample_count) as isize / 2 - sep as isize / 2).max(0) as usize
        };
        let offset2 = if b_spectrum {
            0
        } else {
            ((512 - sample_count) as isize / 2 + sep as isize / 2).max(0) as usize
        };
        let t_val = if b_spectrum {
            (512 - sep) as f64 / sample_count as f64
        } else {
            1.0
        };

        let mut raw_audio_l = vec![0.0f64; sample_count];
        let mut raw_audio_r = vec![0.0f64; sample_count];

        for i in 0..sample_count {
            let idx1 = if b_spectrum {
                (i as f64 * t_val) as usize + offset1
            } else {
                i + offset1
            };
            let idx2 = if b_spectrum {
                (i as f64 * t_val) as usize + offset2
            } else {
                i + offset2
            };
            let idx1 = idx1.min(511);
            let idx2 = idx2.min(511);

            if b_spectrum {
                raw_audio_l[i] = features.milkdrop_bins_l[idx1] as f64;
                raw_audio_r[i] = features.milkdrop_bins_r[idx2] as f64;
            } else {
                raw_audio_l[i] = features.waveform_l[idx1] as f64;
                raw_audio_r[i] = features.waveform_r[idx2] as f64;
            }
        }

        let mix1 = (smoothing * 0.98).powf(0.5);
        let mix2 = 1.0 - mix1;

        let mut smoothed_val_l = vec![0.0f64; sample_count];
        let mut smoothed_val_r = vec![0.0f64; sample_count];

        smoothed_val_l[0] = raw_audio_l[0];
        smoothed_val_r[0] = raw_audio_r[0];

        // Smooth forward
        for i in 1..sample_count {
            smoothed_val_l[i] = raw_audio_l[i] * mix2 + smoothed_val_l[i - 1] * mix1;
            smoothed_val_r[i] = raw_audio_r[i] * mix2 + smoothed_val_r[i - 1] * mix1;
        }

        // Smooth backwards
        if sample_count >= 2 {
            for i in (0..=(sample_count - 2)).rev() {
                smoothed_val_l[i] = smoothed_val_l[i] * mix2 + smoothed_val_l[i + 1] * mix1;
                smoothed_val_r[i] = smoothed_val_r[i] * mix2 + smoothed_val_r[i + 1] * mix1;
            }
        }

        let wave_scale = get_context_f64(context, "fwavescale", 1.0);
        // In projectM, PCM data is in [-128, 128] range and spectrum data is
        // FFT magnitude * equalization. The base multipliers (0.004 for PCM,
        // 0.15 for spectrum) are designed for projectM's ranges. Since our PCM
        // data is in [-1, 1], we multiply by 128.0 to normalize. Spectrum data
        // already has its own scaling (gain * 32.0 + equalization) and should
        // not receive the 128.0 factor.
        let pcm_normalization = 128.0;
        let mult = scaling
            * wave_scale
            * (if b_spectrum {
                0.15
            } else {
                0.004 * pcm_normalization
            });

        for i in 0..sample_count {
            smoothed_val_l[i] *= mult;
            smoothed_val_r[i] *= mult;
        }

        let mut point_vars = wave_frame_vars.clone();
        upsert(&mut point_vars, "r", Value::Float(f_r));
        upsert(&mut point_vars, "g", Value::Float(f_g));
        upsert(&mut point_vars, "b", Value::Float(f_b));
        upsert(&mut point_vars, "a", Value::Float(f_a));
        upsert(&mut point_vars, "x", Value::Float(w_x));
        upsert(&mut point_vars, "y", Value::Float(w_y));
        for t_key in T_VAR_NAMES {
            if !point_vars.contains_key(t_key) {
                upsert(
                    &mut point_vars,
                    t_key,
                    Value::Float(
                        custom_wave_t_vars[w_idx][t_key[1..].parse::<usize>().unwrap() - 1],
                    ),
                );
            }
        }

        let mut wave_vertices = Vec::with_capacity(sample_count);

        for i in 0..sample_count {
            let sample_val = i as f64 / (sample_count.max(2) - 1) as f64;

            upsert(&mut point_vars, "sample", Value::Float(sample_val));
            upsert(&mut point_vars, "value1", Value::Float(smoothed_val_l[i]));
            upsert(&mut point_vars, "value2", Value::Float(smoothed_val_r[i]));

            upsert(&mut point_vars, "x", Value::Float(0.5 + smoothed_val_l[i]));
            upsert(&mut point_vars, "y", Value::Float(0.5 + smoothed_val_r[i]));

            {
                let mut point_ctx = VertexContext {
                    local_vars: &mut point_vars,
                    parent: context,
                };

                for node in &custom_wave_per_point_ast[w_idx] {
                    // D-04: AST walker enables loop()/while() in custom_wave
                    // per_point expressions. Transparent for other statements.
                    let _ = eval_node_with_fallback(node, &mut point_ctx);
                }
            }

            let px = get_map_f64(&point_vars, "x", 0.5);
            let py = get_map_f64(&point_vars, "y", 0.5);
            let pr = get_map_f64(&point_vars, "r", f_r);
            let pg = get_map_f64(&point_vars, "g", f_g);
            let pb = get_map_f64(&point_vars, "b", f_b);
            let pa = get_map_f64(&point_vars, "a", f_a);

            let position_x = (px * 2.0 - 1.0) as f32;
            let position_y = (py * 2.0 - 1.0) as f32;

            wave_vertices.push(GeometryVertex {
                position: [position_x, position_y],
                color: [pr as f32, pg as f32, pb as f32, pa as f32],
            });
        }

        custom_wave_states[w_idx] = point_vars;

        if !wave_vertices.is_empty() {
            let pipeline_type = match (b_use_dots, b_additive) {
                (true, true) => "point_additive",
                (true, false) => "point",
                (false, true) => "line_additive",
                (false, false) => "line",
            }
            .to_string();

            let offset = out_vertices.len() as u32;
            let count = wave_vertices.len() as u32;
            out_vertices.extend(wave_vertices);

            let pt_name = pipeline_type.clone();
            out_draw_calls.push(DynamicDrawCall {
                pipeline_type: pt_name.clone(),
                vertex_offset: offset,
                vertex_count: count,
            });

            if b_draw_thick && !b_use_dots {
                out_draw_calls.push(DynamicDrawCall {
                    pipeline_type: pt_name,
                    vertex_offset: offset,
                    vertex_count: count,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EngineAudio as AudioFeatures;
    use crate::math_engine::MathEngine;
    use crate::math_expr::parse_equations;
    use std::collections::HashMap;

    fn features_with_waveform(value: f32) -> AudioFeatures {
        AudioFeatures {
            waveform: [value; 512],
            waveform_l: [value; 512],
            waveform_r: [value; 512],
            ..Default::default()
        }
    }

    fn make_engine_with_smoothing(smoothing: f32) -> MathEngine {
        let mut initial = HashMap::new();
        initial.insert("wavecode_0_enabled".to_string(), 1.0);
        initial.insert("wavecode_0_smoothing".to_string(), smoothing);
        initial.insert("wavecode_0_samples".to_string(), 4.0);
        let empty = [vec![], vec![], vec![], vec![]];
        MathEngine::new(
            &[],
            &[],
            &[],
            &empty,
            &empty,
            &[vec!["x = value1".to_string()], vec![], vec![], vec![]],
            &empty,
            &empty,
            initial,
        )
    }

    #[test]
    fn test_smoothing_zero_returns_current_value() {
        let engine = make_engine_with_smoothing(0.0);
        let features = features_with_waveform(0.7);
        let mut vertices = Vec::new();
        let mut draw_calls = Vec::new();
        let mut states = [
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
        ];
        let mut t_vars = [[0.0; 8]; 4];
        let per_frame_ast = [vec![], vec![], vec![], vec![]];
        let per_point_ast = [
            parse_equations(&["x = value1".to_string()]),
            vec![],
            vec![],
            vec![],
        ];

        evaluate_waves(
            &engine.context,
            &features,
            &per_frame_ast,
            &per_point_ast,
            &mut states,
            &mut t_vars,
            &mut vertices,
            &mut draw_calls,
        );
        // smoothing=0 → smoothed = 0.7, value1 = 0.7 * 0.004 * 128.0 = 0.3584
        // x = 0.3584, position = (0.3584 * 2.0 - 1.0) = -0.2832
        assert!(
            (vertices[0].position[0] - -0.2832).abs() < 1e-6,
            "smoothing=0 should pass current value through, got {}",
            vertices[0].position[0]
        );
    }

    #[test]
    fn test_smoothing_one_seeds_with_first_sample() {
        // smoothing=1.0 must NOT latch to 0; first raw sample is the warmup seed.
        let engine = make_engine_with_smoothing(1.0);
        let features = features_with_waveform(0.5);
        let mut vertices = Vec::new();
        let mut draw_calls = Vec::new();
        let mut states = [
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
        ];
        let mut t_vars = [[0.0; 8]; 4];
        let per_frame_ast = [vec![], vec![], vec![], vec![]];
        let per_point_ast = [
            parse_equations(&["x = value1".to_string()]),
            vec![],
            vec![],
            vec![],
        ];

        evaluate_waves(
            &engine.context,
            &features,
            &per_frame_ast,
            &per_point_ast,
            &mut states,
            &mut t_vars,
            &mut vertices,
            &mut draw_calls,
        );
        // First sample seeded with raw=0.5, value1 = 0.5 * 0.004 * 128.0 = 0.256
        // x=0.256, position = (0.256 * 2.0 - 1.0) = -0.488
        assert!(
            (vertices[0].position[0] - -0.488).abs() < 1e-6,
            "smoothing=1.0 should warmup with first sample, got position={}",
            vertices[0].position[0]
        );
    }
}
