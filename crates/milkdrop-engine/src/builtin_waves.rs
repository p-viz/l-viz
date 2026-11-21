use crate::EngineAudio as AudioFeatures;
use crate::nseel2_bridge::scope_get_or;
use crate::vertex_types::{DynamicDrawCall, GeometryVertex};

fn normalize_mystery(val: f64) -> f64 {
    if !(-1.0..=1.0).contains(&val) {
        let mut v = val * 0.5 + 0.5;
        v -= v.floor();
        v = v.abs();
        v * 2.0 - 1.0
    } else {
        val
    }
}

/// Boolean read across alias names: the FIRST present key wins (later names
/// are fallbacks, typically the always-seeded preset-flag spelling).
fn flag_of(context: &nseel2::Scope, names: &[&str]) -> bool {
    for name in names {
        if let Some(v) = context.get_opt(name) {
            return v != 0.0;
        }
    }
    false
}

fn smooth_wave(input_vertices: &[[f64; 2]], samples: usize) -> Vec<[f64; 2]> {
    if input_vertices.is_empty() {
        return Vec::new();
    }

    let c1 = -0.15;
    let c2 = 1.15;
    let c3 = 1.15;
    let c4 = -0.15;
    let inverse_sum = 1.0 / (c1 + c2 + c3 + c4);

    let mut output_vertices = vec![[0.0, 0.0]; samples * 2 - 1];
    let mut output_index = 0;
    let mut index_below = 0;
    let mut index_above2 = 1;

    for input_index in 0..(samples - 1) {
        let index_above = index_above2;
        index_above2 = std::cmp::min(samples - 1, input_index + 2);

        output_vertices[output_index] = input_vertices[input_index];

        let x = (c1 * input_vertices[index_below][0]
            + c2 * input_vertices[input_index][0]
            + c3 * input_vertices[index_above][0]
            + c4 * input_vertices[index_above2][0])
            * inverse_sum;

        let y = (c1 * input_vertices[index_below][1]
            + c2 * input_vertices[input_index][1]
            + c3 * input_vertices[index_above][1]
            + c4 * input_vertices[index_above2][1])
            * inverse_sum;

        output_vertices[output_index + 1] = [x, y];
        index_below = input_index;
        output_index += 2;
    }

    output_vertices[output_index] = input_vertices[samples - 1];
    output_vertices
}

fn clip_waveform_edges(
    angle: f64,
    m_wave_x: f64,
    samples: usize,
) -> (f64, f64, f64, f64, f64, f64, usize) {
    let mut distance_x = angle.cos();
    let mut distance_y = angle.sin();

    // Use m_wave_x to determine edge centers, per project-m specifications
    let mut edge_x = [
        m_wave_x * (angle + 1.57).cos() - distance_x * 3.0,
        m_wave_x * (angle + 1.57).cos() + distance_x * 3.0,
    ];

    let mut edge_y = [
        m_wave_x * (angle + 1.57).sin() - distance_y * 3.0,
        m_wave_x * (angle + 1.57).sin() + distance_y * 3.0,
    ];

    for i in 0..2 {
        for _j in 0..4 {
            let mut t = 0.0;
            let mut clip = false;

            if edge_x[i] > 1.1 {
                t = (1.1 - edge_x[1 - i]) / (edge_x[i] - edge_x[1 - i]);
                clip = true;
            }
            if edge_x[i] < -1.1 {
                t = (-1.1 - edge_x[1 - i]) / (edge_x[i] - edge_x[1 - i]);
                clip = true;
            }
            if edge_y[i] > 1.1 {
                t = (1.1 - edge_y[1 - i]) / (edge_y[i] - edge_y[1 - i]);
                clip = true;
            }
            if edge_y[i] < -1.1 {
                t = (-1.1 - edge_y[1 - i]) / (edge_y[i] - edge_y[1 - i]);
                clip = true;
            }

            if clip {
                let diff_x = edge_x[i] - edge_x[1 - i];
                let diff_y = edge_y[i] - edge_y[1 - i];
                edge_x[i] = edge_x[1 - i] + diff_x * t;
                edge_y[i] = edge_y[1 - i] + diff_y * t;
            }
        }
    }

    let sample_offset = (480 - samples) / 2;

    distance_x = (edge_x[1] - edge_x[0]) / samples as f64;
    distance_y = (edge_y[1] - edge_y[0]) / samples as f64;

    let out_edge_x = edge_x[0];
    let out_edge_y = edge_y[0];

    let angle2 = distance_y.atan2(distance_x);
    let perpetual_dx = (angle2 + 1.57).cos();
    let perpetual_dy = (angle2 + 1.57).sin();

    (
        out_edge_x,
        out_edge_y,
        distance_x,
        distance_y,
        perpetual_dx,
        perpetual_dy,
        sample_offset,
    )
}

// The literal `6.28` / `3.1416` constants below are intentional MilkDrop /
// projectM parity values — do NOT replace them with `TAU` / `PI`.
#[allow(clippy::approx_constant)]
pub fn evaluate_builtin_wave(
    context: &nseel2::Scope,
    features: &AudioFeatures,
    aspectx: f64,
    aspecty: f64,
    out_vertices: &mut Vec<GeometryVertex>,
    out_draw_calls: &mut Vec<DynamicDrawCall>,
    sources: &mut Vec<crate::math_engine::GeomDrawSource>,
) {
    // MilkDrop parity: `fShader` controls MilkDrop 1.x composite hue-shader
    // tinting, NOT builtin-wave visibility — only `wave_a <= 0` hides the wave.
    let wave_a = scope_get_or(context, "wave_a", scope_get_or(context, "fwavealpha", 0.8));
    if wave_a <= 0.0 {
        return;
    }

    let wave_mode = (scope_get_or(context, "nwavemode", 0.0) as usize) % 16;
    // MilkDrop clamps the wave color to [0,1] before any processing.
    let mut wave_r = scope_get_or(context, "wave_r", 1.0).clamp(0.0, 1.0);
    let mut wave_g = scope_get_or(context, "wave_g", 1.0).clamp(0.0, 1.0);
    let mut wave_b = scope_get_or(context, "wave_b", 1.0).clamp(0.0, 1.0);
    let wave_x = scope_get_or(context, "wave_x", 0.5);
    let wave_y = scope_get_or(context, "wave_y", 0.5);
    let wave_scale = scope_get_or(context, "fwavescale", 1.0);
    // `wave_mystery` is the per-frame-writable name MilkDrop exposes (seeded
    // from fWaveParam); check it first so per-frame writes win over the baked
    // preset parameter.
    let mut wave_mystery = scope_get_or(
        context,
        "wave_mystery",
        scope_get_or(context, "fwaveparam", 0.0),
    );
    let b_maximize = flag_of(context, &["wave_brighten", "bmaximizewavecolor"]);
    // Additive/dots/thick have per-frame spellings (`wave_additive`,
    // `wave_usedots`, `wave_thick`) that must override the baked preset flags.
    let b_additive = flag_of(
        context,
        &["wave_additive", "badditivewaves", "badditivewave"],
    );
    let b_dots = flag_of(context, &["wave_usedots", "bwavedots", "bwaveusedots"]);
    let b_wave_thick = flag_of(context, &["wave_thick", "bwavethick"]);
    let b_mod_alpha = scope_get_or(context, "bmodwavealphabyvolume", 0.0) != 0.0;
    let wave_smoothing = scope_get_or(context, "fwavesmoothing", 0.75).clamp(0.0, 1.0);
    let time = scope_get_or(context, "time", 0.0);

    if b_maximize && wave_r == 0.0 && wave_g == 0.0 && wave_b == 0.0 {
        wave_r = scope_get_or(context, "bass", 1.0);
        wave_g = scope_get_or(context, "mid", 1.0);
        wave_b = scope_get_or(context, "treble", 1.0);
    }

    let resolution_w = scope_get_or(context, "resolution_w", 320.0);
    let resolution_h = scope_get_or(context, "resolution_h", 240.0);
    let texsize = resolution_w.max(resolution_h);

    let mut final_alpha = wave_a;
    if wave_mode == 2 || wave_mode == 5 {
        // MilkDrop2 uses EXACT-match switches on texsize (not projectM's
        // ≤-ladder): non-power-of-two sizes take the default.
        let alpha_mul = match texsize as u32 {
            256 => 0.07,
            512 => 0.09,
            1024 => 0.11,
            2048 => 0.13,
            _ => 0.15,
        };
        final_alpha *= alpha_mul;
    } else if wave_mode == 3 {
        let alpha_mul = match texsize as u32 {
            256 => 0.075,
            512 => 0.15,
            1024 => 0.22,
            2048 => 0.33,
            _ => 0.44,
        };
        let treb = scope_get_or(context, "treb", features.treble_rel as f64);
        final_alpha *= alpha_mul * 1.3 * treb.powi(2);
    } else if wave_mode == 1 {
        // MilkDrop boosts the spiral's alpha before volume modulation.
        final_alpha *= 1.25;
    }

    // Modulate opacity by volume: multiply by the UNCLAMPED ratio, then
    // clamp below — loud passages (vol >= end) push alpha toward 1 exactly
    // like DrawWave does. Applies to every mode, mode 3 included.
    if b_mod_alpha {
        let vol = scope_get_or(
            context,
            "volume",
            (features.bass_rel + features.mid_rel + features.treble_rel) as f64 * 0.333,
        );
        let start = scope_get_or(context, "modwavealphastart", 0.75);
        let end = scope_get_or(context, "modwavealphaend", 0.95);
        final_alpha *= (vol - start) / (end - start);
    }
    final_alpha = final_alpha.clamp(0.0, 1.0);

    let wave_brighten = scope_get_or(
        context,
        "wave_brighten",
        scope_get_or(context, "bmaximizewavecolor", 1.0),
    );
    let (mut cr, mut cg, mut cb) = (wave_r, wave_g, wave_b);
    if wave_brighten > 0.0 {
        let max_val = cr.max(cg).max(cb);
        if max_val > 0.01 {
            cr /= max_val;
            cg /= max_val;
            cb /= max_val;
        }
    }

    let m_wave_x = wave_x * 2.0 - 1.0;
    let m_wave_y = wave_y * 2.0 - 1.0;

    // Normalization of wave param if required (modes 0, 1, 4)
    let uses_normalized_param = wave_mode == 0 || wave_mode == 1 || wave_mode == 4;
    if uses_normalized_param {
        wave_mystery = normalize_mystery(wave_mystery);
    }

    // Load waveforms/spectrum (size 512)
    let mut pcm_data_l = [0.0f64; 512];
    let mut pcm_data_r = [0.0f64; 512];

    let is_spectrum = wave_mode == 8;
    if is_spectrum {
        for idx in 0..512 {
            pcm_data_l[idx] = features.milkdrop_bins_l[idx] as f64;
            pcm_data_r[idx] = features.milkdrop_bins_r[idx] as f64;
        }
    } else {
        for idx in 0..480 {
            pcm_data_l[idx] = features.waveform_l[idx] as f64;
            pcm_data_r[idx] = features.waveform_r[idx] as f64;
        }
    }

    // Apply scaling & spatial IIR filter
    let scale = wave_scale;
    let mix2 = wave_smoothing;
    let mix1 = scale * (1.0 - mix2);

    pcm_data_l[0] *= scale;
    pcm_data_r[0] *= scale;
    for i in 1..512 {
        pcm_data_l[i] = pcm_data_l[i] * mix1 + pcm_data_l[i - 1] * mix2;
        pcm_data_r[i] = pcm_data_r[i] * mix1 + pcm_data_r[i - 1] * mix2;
    }

    let mut wave1_raw = Vec::new();
    let mut wave2_raw = Vec::new();

    match wave_mode {
        0 => {
            // Circle
            let samples = 240;
            let sample_offset = (480 - samples) / 2;
            // MilkDrop divides by n-1 and duplicates vertex 0 afterwards so
            // the smoothed line strip closes seamlessly.
            let inverse_samples = 1.0 / (samples - 1) as f64;

            for i in 0..samples {
                let mut radius = 0.5 + 0.4 * pcm_data_r[i + sample_offset] + wave_mystery;
                let angle = i as f64 * inverse_samples * 6.28 + time * 0.2;
                if i < samples / 10 {
                    let mut mix = i as f64 / (samples as f64 * 0.1);
                    mix = 0.5 - 0.5 * (mix * 3.1416).cos();
                    let radius2 =
                        0.5 + 0.4 * pcm_data_r[i + samples + sample_offset] + wave_mystery;
                    radius = radius2 * (1.0 - mix) + radius * mix;
                }
                // aspecty (Rust) corresponds to m_aspectY (C++), aspectx (Rust) to m_aspectX (C++)
                let x = radius * angle.cos() * aspectx + m_wave_x;
                let y = radius * angle.sin() * aspecty + m_wave_y;
                wave1_raw.push([x, y]);
            }
            if let Some(first) = wave1_raw.first().copied() {
                wave1_raw.push(first);
            }
        }
        1 => {
            // XYOscillationSpiral
            let samples = 240;
            for i in 0..samples {
                let radius = 0.53 + 0.43 * pcm_data_r[i] + wave_mystery;
                let angle = pcm_data_l[i + 32] * 1.57 + time * 2.3;
                let x = radius * angle.cos() * aspectx + m_wave_x;
                let y = radius * angle.sin() * aspecty + m_wave_y;
                wave1_raw.push([x, y]);
            }
        }
        2 | 3 => {
            // CenteredSpiro / CenteredSpiroVolume
            let samples = 480;
            for i in 0..samples {
                let x = pcm_data_r[i] * aspectx + m_wave_x;
                let y = pcm_data_l[i + 32] * aspecty + m_wave_y;
                wave1_raw.push([x, y]);
            }
        }
        4 => {
            // DerivativeLine
            let mut samples = 480;
            if samples as f64 > resolution_w / 3.0 {
                samples /= 3;
            }
            let sample_offset = (480 - samples) / 2;
            let w1 = 0.45 + 0.5 * (wave_mystery * 0.5 + 0.5);
            let w2 = 1.0 - w1;
            let inverse_samples = 1.0 / samples as f64;

            for i in 0..samples {
                let x_raw = -1.0
                    + 2.0 * (i as f64 * inverse_samples)
                    + m_wave_x
                    + pcm_data_r[i + 25 + sample_offset] * 0.44;
                let y_raw = pcm_data_l[i + sample_offset] * 0.47 + m_wave_y;

                let (x, y) = if i > 1 {
                    let prev = wave1_raw[i - 1];
                    let prev_prev = wave1_raw[i - 2];
                    (
                        x_raw * w2 + w1 * (prev[0] * 2.0 - prev_prev[0]),
                        y_raw * w2 + w1 * (prev[1] * 2.0 - prev_prev[1]),
                    )
                } else {
                    (x_raw, y_raw)
                };
                wave1_raw.push([x, y]);
            }
        }
        5 => {
            // ExplosiveHash
            let samples = 480;
            let cos_rot = (time * 0.3).cos();
            let sin_rot = (time * 0.3).sin();
            for i in 0..samples {
                let x0 = pcm_data_r[i] * pcm_data_l[i + 32] + pcm_data_l[i] * pcm_data_r[i + 32];
                let y0 = pcm_data_r[i] * pcm_data_r[i] - pcm_data_l[i + 32] * pcm_data_l[i + 32];
                let x = (x0 * cos_rot - y0 * sin_rot) * aspectx + m_wave_x;
                let y = (x0 * sin_rot + y0 * cos_rot) * aspecty + m_wave_y;
                wave1_raw.push([x, y]);
            }
        }
        6 => {
            // Line
            let mut samples = 240;
            if samples as f64 > resolution_w / 3.0 {
                samples /= 3;
            }
            let (edge_x, edge_y, dx, dy, pdx, pdy, offset) =
                clip_waveform_edges(1.57 * wave_mystery, m_wave_x, samples);
            for i in 0..samples {
                let x = edge_x + dx * i as f64 + pdx * 0.25 * pcm_data_l[i + offset];
                let y = edge_y + dy * i as f64 + pdy * 0.25 * pcm_data_l[i + offset];
                wave1_raw.push([x, y]);
            }
        }
        7 => {
            // DoubleLine
            let mut samples = 240;
            if samples as f64 > resolution_w / 3.0 {
                samples /= 3;
            }
            let (edge_x, edge_y, dx, dy, pdx, pdy, offset) =
                clip_waveform_edges(1.57 * wave_mystery, m_wave_x, samples);
            let separation = wave_y * wave_y;
            for i in 0..samples {
                let x1 =
                    edge_x + dx * i as f64 + pdx * (0.25 * pcm_data_l[i + offset] + separation);
                let y1 =
                    edge_y + dy * i as f64 + pdy * (0.25 * pcm_data_l[i + offset] + separation);
                wave1_raw.push([x1, y1]);

                let x2 =
                    edge_x + dx * i as f64 + pdx * (0.25 * pcm_data_r[i + offset] - separation);
                let y2 =
                    edge_y + dy * i as f64 + pdy * (0.25 * pcm_data_r[i + offset] - separation);
                wave2_raw.push([x2, y2]);
            }
        }
        8 => {
            // SpectrumLine
            let samples = 256;
            let (edge_x, edge_y, dx, dy, pdx, pdy, _offset) =
                clip_waveform_edges(1.57 * wave_mystery, m_wave_x, samples);
            for i in 0..samples {
                let val = (pcm_data_l[i * 2] + pcm_data_l[i * 2 + 1]).max(1e-5);
                let f = 0.1 * val.ln();
                let x = edge_x + dx * i as f64 + pdx * f;
                let y = edge_y + dy * i as f64 + pdy * f;
                wave1_raw.push([x, y]);
            }
        }
        9 => {
            // Milkdrop2077Wave9 (Line with larger amplitude)
            let mut samples = 240;
            if samples as f64 > resolution_w / 3.0 {
                samples /= 3;
            }
            let (edge_x, edge_y, dx, dy, pdx, pdy, offset) =
                clip_waveform_edges(1.57 * wave_mystery, m_wave_x, samples);
            for i in 0..samples {
                let x = edge_x + dx * i as f64 + pdx * 0.35 * pcm_data_l[i + offset];
                let y = edge_y + dy * i as f64 + pdy * 0.35 * pcm_data_l[i + offset];
                wave1_raw.push([x, y]);
            }
        }
        10 => {
            // Milkdrop2077WaveX
            let mut samples = 240;
            if samples as f64 > resolution_w / 3.0 {
                samples /= 3;
            }
            let (edge_x1, edge_y1, dx1, dy1, pdx1, pdy1, offset1) =
                clip_waveform_edges(-0.75 + wave_mystery * 3.15, m_wave_x, samples);
            for i in 0..samples {
                let x = edge_x1 + dx1 * i as f64 + pdx1 * 0.35 * pcm_data_l[i + offset1];
                let y = edge_y1 + dy1 * i as f64 + pdy1 * 0.35 * pcm_data_l[i + offset1];
                wave1_raw.push([x, y]);
            }
            let (edge_x2, edge_y2, dx2, dy2, pdx2, pdy2, offset2) =
                clip_waveform_edges(0.75 + wave_mystery * 3.15, m_wave_x, samples);
            for i in 0..samples {
                let x = edge_x2 + dx2 * i as f64 + pdx2 * 0.35 * pcm_data_r[i + offset2];
                let y = edge_y2 + dy2 * i as f64 + pdy2 * 0.35 * pcm_data_r[i + offset2];
                wave2_raw.push([x, y]);
            }
        }
        11 => {
            // Milkdrop2077Wave11
            let mut samples = 240;
            if samples as f64 > resolution_w / 3.0 {
                samples /= 3;
            }
            let (edge_x, edge_y, dx, dy, pdx, pdy, offset) =
                clip_waveform_edges(1.57, m_wave_x, samples);
            for i in 0..samples {
                let x1 = edge_x - 0.45 + dx * i as f64 + pdx * 0.35 * pcm_data_l[i + offset];
                let y1 = edge_y + dy * i as f64 + pdy * 0.35 * pcm_data_l[i + offset];
                wave1_raw.push([x1, y1]);

                let x2 = edge_x + 0.45 + dx * i as f64 + pdx * 0.35 * pcm_data_r[i + offset];
                let y2 = edge_y + dy * i as f64 + pdy * 0.35 * pcm_data_r[i + offset];
                wave2_raw.push([x2, y2]);
            }
        }
        12 => {
            // Milkdrop2077WaveSkewed
            let samples = 240;
            let mut alpha = wave_a * 1.25;
            if b_mod_alpha {
                let vol = (features.bass_rel + features.mid_rel + features.treble_rel) * 0.333;
                alpha *= vol as f64;
            }
            alpha = alpha.clamp(0.0, 1.0);
            for i in 0..samples {
                let rad = 0.63 + 0.23 * pcm_data_r[i] + wave_mystery;
                let ang = pcm_data_l[i + 32] * 0.9 + time * 3.3;
                let x = rad * (ang + alpha).cos() * aspectx + m_wave_x;
                let y = rad * ang.sin() * aspecty + m_wave_y;
                wave1_raw.push([x, y]);
            }
        }
        13 => {
            // Milkdrop2077WaveStar
            let samples = 240;
            let sample_offset = (480 - samples) / 2;
            let inv_samples_minus_one = 1.0 / (samples as f64 - 1.0);
            let tenth_samples = samples as f64 * 0.1;

            for sample in 0..samples {
                let mut radius = 0.7 + 0.4 * pcm_data_r[sample + sample_offset] + wave_mystery;
                let angle = sample as f64 * inv_samples_minus_one * 6.28 + time * 0.2;
                if (sample as f64) < samples as f64 / radius {
                    let mut mix = sample as f64 / tenth_samples;
                    mix = 0.5 - 0.5 * (mix * 3.1416).cos();
                    let radius2 = 0.7 + 0.4 * pcm_data_r[sample + sample_offset] + wave_mystery;
                    radius = radius2 * (1.0 - mix) + radius * mix;
                }
                let x = radius * angle.cos() * aspectx + m_wave_x;
                let y = radius * angle.sin() * aspecty + m_wave_y;
                wave1_raw.push([x, y]);
            }
        }
        14 => {
            // Milkdrop2077WaveFlower
            let samples = 240;
            let sample_offset = (480 - samples) / 2;
            let inv_samples_minus_one = 1.0 / (samples as f64 - 1.0);
            let tenth_samples = samples as f64 * 0.1;

            for sample in 0..samples {
                let mut radius = 0.7 + 0.7 * pcm_data_r[sample + sample_offset] + wave_mystery;
                let angle = sample as f64 * inv_samples_minus_one * 6.28 + time * 0.2;
                if (sample as f64) < samples as f64 / radius {
                    let mut mix = sample as f64 / tenth_samples;
                    mix = 0.7 - 0.7 * (mix * 3.1416).cos();
                    let radius2 =
                        0.7 + 0.7 * pcm_data_r[sample + samples - sample_offset] + wave_mystery;
                    radius = radius2 * (1.0 - mix) + radius * mix * 0.25;
                }
                let x =
                    radius * (angle * 3.1416).cos() * aspectx / 1.5 + m_wave_x * 3.1416f64.cos();
                let y = radius * (angle - time / 3.0).sin() * aspecty / 1.5
                    + m_wave_y * 3.1416f64.cos();
                wave1_raw.push([x, y]);
            }
        }
        15 => {
            // Milkdrop2077WaveLasso
            let samples = 240;
            for sample in 0..samples {
                let angle = pcm_data_l[sample + 32] * 1.57 + time * 2.0;
                let x = time.cos() / 2.0 + (angle * 2.0 + (time / angle).tan()).cos();
                let y = time.sin() * 2.0 * (angle * 3.14).sin() * aspecty / 2.8 + m_wave_y;
                wave1_raw.push([x, y]);
            }
        }
        _ => unreachable!(),
    }

    // Upscale/Smooth waves using Catmull-Rom
    let wave1_smoothed = smooth_wave(&wave1_raw, wave1_raw.len());
    let wave2_smoothed = smooth_wave(&wave2_raw, wave2_raw.len());

    let pipeline_type = match (b_dots, b_additive) {
        (true, true) => "point_additive",
        (true, false) => "point",
        (false, true) => "line_additive",
        (false, false) => "line",
    }
    .to_string();

    let convert_vertices = |smoothed: Vec<[f64; 2]>| -> Vec<GeometryVertex> {
        smoothed
            .into_iter()
            .map(|[x, y]| GeometryVertex {
                position: [x as f32, y as f32],
                color: [cr as f32, cg as f32, cb as f32, final_alpha as f32],
                uv: [0.0, 0.0],
            })
            .collect()
    };

    let wave1_vertices_geom = convert_vertices(wave1_smoothed);
    let wave2_vertices_geom = convert_vertices(wave2_smoothed);

    let mut draw_wave = |vertices: Vec<GeometryVertex>| {
        if vertices.is_empty() {
            return;
        }
        let offset = out_vertices.len() as u32;
        let count = vertices.len() as u32;
        out_vertices.extend(vertices);

        out_draw_calls.push(DynamicDrawCall {
            pipeline_type: pipeline_type.clone(),
            vertex_offset: offset,
            vertex_count: count,
        });
        sources.push(crate::math_engine::GeomDrawSource::BuiltinWave);

        if b_wave_thick && !b_dots {
            out_draw_calls.push(DynamicDrawCall {
                pipeline_type: pipeline_type.clone(),
                vertex_offset: offset,
                vertex_count: count,
            });
            sources.push(crate::math_engine::GeomDrawSource::BuiltinWave);
        }
    };

    draw_wave(wave1_vertices_geom);
    draw_wave(wave2_vertices_geom);
}
