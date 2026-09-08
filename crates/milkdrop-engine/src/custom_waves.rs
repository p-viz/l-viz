use crate::EngineAudio as AudioFeatures;
use crate::nseel2_bridge::{scope_get_or, scrub_readonly_inputs};
use crate::vertex_types::{DynamicDrawCall, GeometryVertex};

const T_VAR_NAMES: [&str; 8] = ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8"];

/// MilkDrop's `SmoothWave` tessellation for custom waves: roughly doubles the
/// point count with a Catmull-Rom spline over positions; interpolated
/// midpoints carry the LEFT point's color (plugin.cpp parity).
fn smooth_wave_vertices(input: &[GeometryVertex]) -> Vec<GeometryVertex> {
    let n = input.len();
    if n < 2 {
        return input.to_vec();
    }
    let c1 = -0.15f64;
    let c2 = 1.15f64;
    let c3 = 1.15f64;
    let c4 = -0.15f64;
    let inverse_sum = 1.0 / (c1 + c2 + c3 + c4);

    let mut out = Vec::with_capacity(2 * n - 1);
    let mut below = 0usize;
    let mut above2 = 1usize;

    for i in 0..n - 1 {
        let above = above2;
        above2 = (n - 1).min(i + 2);
        out.push(input[i]);

        let mix_axis = |axis: usize| -> f32 {
            ((c1 * input[below].position[axis] as f64
                + c2 * input[i].position[axis] as f64
                + c3 * input[above].position[axis] as f64
                + c4 * input[above2].position[axis] as f64)
                * inverse_sum) as f32
        };
        out.push(GeometryVertex {
            position: [mix_axis(0), mix_axis(1)],
            color: input[i].color,
            uv: [0.0, 0.0],
        });
        below = i;
    }

    out.push(input[n - 1]);
    out
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_waves(
    context: &nseel2::Scope,
    features: &AudioFeatures,
    interp: &mut nseel2::Interpreter,
    custom_wave_per_frame_prog: &[nseel2::Program; 4],
    custom_wave_per_point_prog: &[nseel2::Program; 4],
    custom_wave_states: &mut [nseel2::Scope; 4],
    custom_wave_t_vars: &mut [[f64; 8]; 4],
    out_vertices: &mut Vec<GeometryVertex>,
    out_draw_calls: &mut Vec<DynamicDrawCall>,
    sources: &mut Vec<crate::math_engine::GeomDrawSource>,
) {
    for w_idx in 0..4 {
        let enabled_key = format!("wavecode_{}_enabled", w_idx);
        let enabled = scope_get_or(context, &enabled_key, 0.0) != 0.0;
        if !enabled {
            continue;
        }

        let w_r = scope_get_or(context, &format!("wavecode_{}_r", w_idx), 1.0);
        let w_g = scope_get_or(context, &format!("wavecode_{}_g", w_idx), 1.0);
        let w_b = scope_get_or(context, &format!("wavecode_{}_b", w_idx), 1.0);
        let w_a = scope_get_or(context, &format!("wavecode_{}_a", w_idx), 1.0);
        let w_x = scope_get_or(context, &format!("wavecode_{}_x", w_idx), 0.5);
        let w_y = scope_get_or(context, &format!("wavecode_{}_y", w_idx), 0.5);
        let samples = scope_get_or(context, &format!("wavecode_{}_samples", w_idx), 512.0) as usize;
        let samples = samples.clamp(1, 1024);
        let b_spectrum =
            scope_get_or(context, &format!("wavecode_{}_bspectrum", w_idx), 0.0) != 0.0;
        let w_mode = scope_get_or(context, &format!("wavecode_{}_mode", w_idx), 1.0) as usize;
        let b_use_dots = if w_mode == 0 {
            true
        } else {
            scope_get_or(context, &format!("wavecode_{}_busedots", w_idx), 0.0) != 0.0
        };
        let b_draw_thick =
            scope_get_or(context, &format!("wavecode_{}_bdrawthick", w_idx), 0.0) != 0.0;
        let b_additive =
            scope_get_or(context, &format!("wavecode_{}_badditive", w_idx), 0.0) != 0.0;
        let scaling = scope_get_or(context, &format!("wavecode_{}_scaling", w_idx), 1.0);
        let smoothing = scope_get_or(context, &format!("wavecode_{}_smoothing", w_idx), 0.5);
        // MilkDrop2 CState defaults: sep=0, smoothing=0.5.
        let sep = scope_get_or(context, &format!("wavecode_{}_sep", w_idx), 0.0) as usize;

        // Persistent per-wave state shadowed over the parent scope: reads
        // chain through, writes stay local.
        let mut wave_frame_vars = custom_wave_states[w_idx].clone();
        scrub_readonly_inputs(&mut wave_frame_vars);

        wave_frame_vars.set("r", w_r);
        wave_frame_vars.set("g", w_g);
        wave_frame_vars.set("b", w_b);
        wave_frame_vars.set("a", w_a);
        wave_frame_vars.set("x", w_x);
        wave_frame_vars.set("y", w_y);
        for t_key in T_VAR_NAMES {
            let val = scope_get_or(context, t_key, 0.0);
            wave_frame_vars.set(t_key, val);
        }

        let errs = interp.eval_program_chained_tolerant(
            &custom_wave_per_frame_prog[w_idx],
            &mut wave_frame_vars,
            context,
        );
        for e in &errs {
            tracing::warn!("custom wave {w_idx} per-frame statement error: {e}");
        }

        custom_wave_states[w_idx] = wave_frame_vars.clone();

        let f_r = scope_get_or(&wave_frame_vars, "r", w_r);
        let f_g = scope_get_or(&wave_frame_vars, "g", w_g);
        let f_b = scope_get_or(&wave_frame_vars, "b", w_b);
        let f_a = scope_get_or(&wave_frame_vars, "a", w_a);
        for i in 1..=8 {
            custom_wave_t_vars[w_idx][i - 1] =
                scope_get_or(&wave_frame_vars, T_VAR_NAMES[i - 1], 0.0);
        }

        let samples_val = scope_get_or(&wave_frame_vars, "samples", samples as f64);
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

        let wave_scale = scope_get_or(context, "fwavescale", 1.0);
        if std::env::var("L_VIZ_DEBUG_WAVE").is_ok() {
            eprintln!(
                "[wave-debug] sc={sample_count} sep={sep} scaling={scaling} smoothing={smoothing} fwavescale={wave_scale} off1={offset1} off2={offset2} spectrum={b_spectrum}"
            );
            eprintln!(
                "[wave-debug] raw_l[0..4]={:?}",
                &raw_audio_l[..raw_audio_l.len().min(4)]
            );
            eprintln!(
                "[wave-debug] smoothed[0..4]={:?}",
                &smoothed_val_l[..smoothed_val_l.len().min(4)]
            );
            eprintln!(
                "[wave-debug] mult={}",
                0.004f64 * 128.0 * scaling * wave_scale
            );
        }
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
        point_vars.set("r", f_r);
        point_vars.set("g", f_g);
        point_vars.set("b", f_b);
        point_vars.set("a", f_a);
        point_vars.set("x", w_x);
        point_vars.set("y", w_y);
        for t_key in T_VAR_NAMES {
            if point_vars.get_opt(t_key).is_none() {
                point_vars.set(
                    t_key,
                    custom_wave_t_vars[w_idx][t_key[1..].parse::<usize>().unwrap() - 1],
                );
            }
        }

        let mut wave_vertices = Vec::with_capacity(sample_count);

        let w = scope_get_or(context, "resolution_w", 0.0);
        let h = scope_get_or(context, "resolution_h", 0.0);
        let inv_aspect_x = if w > 0.0 && h > 0.0 {
            (h / w).max(1.0)
        } else {
            1.0
        };
        let inv_aspect_y = if w > 0.0 && h > 0.0 {
            (w / h).max(1.0)
        } else {
            1.0
        };

        for i in 0..sample_count {
            let sample_val = i as f64 / (sample_count.max(2) - 1) as f64;

            point_vars.set("sample", sample_val);
            point_vars.set("value1", smoothed_val_l[i]);
            point_vars.set("value2", smoothed_val_r[i]);

            point_vars.set("x", 0.5 + smoothed_val_l[i]);
            point_vars.set("y", 0.5 + smoothed_val_r[i]);

            let errs = interp.eval_program_chained_tolerant(
                &custom_wave_per_point_prog[w_idx],
                &mut point_vars,
                context,
            );
            for e in &errs {
                tracing::warn!("custom wave {w_idx} per-point statement error: {e}");
            }

            let px = scope_get_or(&point_vars, "x", 0.5);
            let py = scope_get_or(&point_vars, "y", 0.5);
            let pr = scope_get_or(&point_vars, "r", f_r);
            let pg = scope_get_or(&point_vars, "g", f_g);
            let pb = scope_get_or(&point_vars, "b", f_b);
            let pa = scope_get_or(&point_vars, "a", f_a);

            // MilkDrop / projectM convention: x is scaled by invAspectX, and
            // y is y-flipped (* -2 + 1) and scaled by invAspectY.
            let position_x = ((px * 2.0 - 1.0) * inv_aspect_x) as f32;
            let position_y = ((py * -2.0 + 1.0) * inv_aspect_y) as f32;

            wave_vertices.push(GeometryVertex {
                position: [position_x, position_y],
                color: [pr as f32, pg as f32, pb as f32, pa as f32],
                uv: [0.0, 0.0],
            });
        }

        custom_wave_states[w_idx] = point_vars;

        // MilkDrop smooths (tessellates) custom waves drawn as lines —
        // roughly doubling the vertex count. Dots draw unsmoothed.
        let wave_vertices = if !b_use_dots && wave_vertices.len() >= 2 {
            smooth_wave_vertices(&wave_vertices)
        } else {
            wave_vertices
        };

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
            sources.push(crate::math_engine::GeomDrawSource::Wave(w_idx));

            if b_draw_thick && !b_use_dots {
                out_draw_calls.push(DynamicDrawCall {
                    pipeline_type: pt_name,
                    vertex_offset: offset,
                    vertex_count: count,
                });
                sources.push(crate::math_engine::GeomDrawSource::Wave(w_idx));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EngineAudio as AudioFeatures;
    use crate::math_engine::MathEngine;
    use nseel2::Interpreter;

    fn features_with_waveform(value: f32) -> AudioFeatures {
        AudioFeatures {
            waveform: [value; 512],
            waveform_l: [value; 512],
            waveform_r: [value; 512],
            ..Default::default()
        }
    }

    fn make_engine_with_smoothing(smoothing: f32) -> MathEngine {
        let mut initial = std::collections::HashMap::new();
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
        let mut states: [nseel2::Scope; 4] = std::array::from_fn(|_| nseel2::Scope::new());
        let mut t_vars = [[0.0; 8]; 4];
        let empty_prog = || nseel2::parse("").unwrap();
        let per_frame_prog = [empty_prog(), empty_prog(), empty_prog(), empty_prog()];
        let per_point_prog = [
            nseel2::parse("x = value1").unwrap(),
            nseel2::Program(vec![]),
            nseel2::Program(vec![]),
            nseel2::Program(vec![]),
        ];
        let mut interp = Interpreter::new();

        evaluate_waves(
            engine.context_scope(),
            &features,
            &mut interp,
            &per_frame_prog,
            &per_point_prog,
            &mut states,
            &mut t_vars,
            &mut vertices,
            &mut draw_calls,
            &mut Vec::new(),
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
        let mut states: [nseel2::Scope; 4] = std::array::from_fn(|_| nseel2::Scope::new());
        let mut t_vars = [[0.0; 8]; 4];
        let empty_prog = || nseel2::parse("").unwrap();
        let per_frame_prog = [empty_prog(), empty_prog(), empty_prog(), empty_prog()];
        let per_point_prog = [
            nseel2::parse("x = value1").unwrap(),
            nseel2::Program(vec![]),
            nseel2::Program(vec![]),
            nseel2::Program(vec![]),
        ];
        let mut interp = Interpreter::new();

        evaluate_waves(
            engine.context_scope(),
            &features,
            &mut interp,
            &per_frame_prog,
            &per_point_prog,
            &mut states,
            &mut t_vars,
            &mut vertices,
            &mut draw_calls,
            &mut Vec::new(),
        );
        // First sample seeded with raw=0.5, value1 = 0.5 * 0.004 * 128.0 = 0.256
        // x=0.256, position = (0.256 * 2.0 - 1.0) = -0.488
        assert!(
            (vertices[0].position[0] - -0.488).abs() < 1e-6,
            "smoothing=1.0 should warmup with first sample, got position={}",
            vertices[0].position[0]
        );
    }

    #[test]
    fn test_custom_wave_aspect_and_y_flip() {
        let mut initial = std::collections::HashMap::new();
        initial.insert("wavecode_0_enabled".to_string(), 1.0);
        initial.insert("wavecode_0_smoothing".to_string(), 0.0);
        initial.insert("wavecode_0_samples".to_string(), 2.0);
        let empty = [vec![], vec![], vec![], vec![]];
        let mut engine = MathEngine::new(
            &[],
            &[],
            &[],
            &empty,
            &empty,
            &[
                vec!["x = 0.5; y = 0.2;".to_string()],
                vec![],
                vec![],
                vec![],
            ],
            &empty,
            &empty,
            initial,
        );
        // Set resolution to 800x600 (landscape: inv_aspect_x = 1.0, inv_aspect_y = 800/600 = 1.3333334)
        engine.run_per_frame(&AudioFeatures::default(), 0.0, 60.0, (800, 600));

        let features = AudioFeatures::default();
        let mut vertices = Vec::new();
        let mut draw_calls = Vec::new();
        let mut states: [nseel2::Scope; 4] = std::array::from_fn(|_| nseel2::Scope::new());
        let mut t_vars = [[0.0; 8]; 4];
        let empty_prog = || nseel2::parse("").unwrap();
        let per_frame_prog = [empty_prog(), empty_prog(), empty_prog(), empty_prog()];
        let per_point_prog = [
            nseel2::parse("x = 0.5; y = 0.2;").unwrap(),
            nseel2::Program(vec![]),
            nseel2::Program(vec![]),
            nseel2::Program(vec![]),
        ];
        let mut interp = Interpreter::new();

        evaluate_waves(
            engine.context_scope(),
            &features,
            &mut interp,
            &per_frame_prog,
            &per_point_prog,
            &mut states,
            &mut t_vars,
            &mut vertices,
            &mut draw_calls,
            &mut Vec::new(),
        );

        // x = 0.5 -> (0.5 * 2.0 - 1.0) * inv_aspect_x = 0.0 * 1.0 = 0.0
        // y = 0.2 -> (0.2 * -2.0 + 1.0) * inv_aspect_y = 0.6 * (800.0 / 600.0) = 0.8
        assert!(!vertices.is_empty());
        assert!((vertices[0].position[0] - 0.0).abs() < 1e-5);
        assert!(
            (vertices[0].position[1] - 0.8).abs() < 1e-5,
            "wave y should be (y * -2.0 + 1.0) * inv_aspect_y = 0.8, got {}",
            vertices[0].position[1]
        );
    }
}
