//! Builder: `milk_parser::Preset` -> `PresetIR`.

use std::collections::BTreeSet;

use milk_parser::{BlockKind, Preset, join_sources};

use crate::model::{MainWave, PresetIR, Shaders, Shape, ShapeCode, Wave, WaveCode};

fn join_code(p: &Preset, kind: BlockKind, index: usize) -> String {
    join_sources(&p.code_group(kind, index))
}

/// Case-insensitive numeric lookup of a top-level parameter.
fn fnum(p: &Preset, key: &str) -> Option<f32> {
    p.get(key).and_then(|v| v.trim().parse::<f32>().ok())
}

/// Case-insensitive numeric lookup of a `wavecode_N_<suffix>` parameter.
fn wavecode_fnum(p: &Preset, idx: u32, suffix: &str) -> Option<f32> {
    let needle = format!("wavecode_{idx}_{suffix}").to_ascii_lowercase();
    p.params
        .iter()
        .find(|q| q.key.to_ascii_lowercase() == needle)
        .and_then(|q| q.value.trim().parse::<f32>().ok())
}

fn wavecode_bool(p: &Preset, idx: u32, suffix: &str) -> Option<bool> {
    wavecode_fnum(p, idx, suffix).map(|x| x != 0.0)
}

/// Case-insensitive numeric lookup of a `shapecode_N_<suffix>` parameter.
fn shapecode_fnum(p: &Preset, idx: u32, suffix: &str) -> Option<f32> {
    let needle = format!("shapecode_{idx}_{suffix}").to_ascii_lowercase();
    p.params
        .iter()
        .find(|q| q.key.to_ascii_lowercase() == needle)
        .and_then(|q| q.value.trim().parse::<f32>().ok())
}

fn shapecode_bool(p: &Preset, idx: u32, suffix: &str) -> Option<bool> {
    shapecode_fnum(p, idx, suffix).map(|x| x != 0.0)
}

fn boolv(v: Option<f32>) -> bool {
    v.map(|x| x != 0.0).unwrap_or(false)
}

fn color(p: &Preset, prefix: &str) -> [f32; 4] {
    [
        fnum(p, &format!("{prefix}_r")).unwrap_or(0.0),
        fnum(p, &format!("{prefix}_g")).unwrap_or(0.0),
        fnum(p, &format!("{prefix}_b")).unwrap_or(0.0),
        fnum(p, &format!("{prefix}_a")).unwrap_or(1.0),
    ]
}

fn position(p: &Preset, prefix: &str) -> [f32; 2] {
    [
        fnum(p, &format!("{prefix}_x")).unwrap_or(0.5),
        fnum(p, &format!("{prefix}_y")).unwrap_or(0.5),
    ]
}

fn main_wave(p: &Preset) -> MainWave {
    MainWave {
        mode: fnum(p, "nWaveMode").unwrap_or(0.0),
        scale: fnum(p, "fWaveScale").unwrap_or(1.0),
        // MilkDrop2 CState::Default() values.
        alpha: fnum(p, "fWaveAlpha").unwrap_or(0.8),
        smoothing: fnum(p, "fWaveSmoothing").unwrap_or(0.75),
        param: fnum(p, "fWaveParam").unwrap_or(0.0),
        color: color(p, "wave"),
        position: position(p, "wave"),
        thick: boolv(fnum(p, "bWaveThick")),
        additive: boolv(fnum(p, "bAdditiveWaves")),
        dots: boolv(fnum(p, "bWaveDots")),
    }
}

/// All custom-wave indices referenced in the preset (params or code).
fn wave_indices(p: &Preset) -> BTreeSet<u32> {
    let mut set = BTreeSet::new();
    for block in p.code_blocks() {
        if matches!(
            block.kind,
            BlockKind::WavePerFrame | BlockKind::WavePerPoint | BlockKind::WaveInit
        ) {
            set.insert(block.index as u32);
        }
    }
    for param in &p.params {
        let key = param.key.to_ascii_lowercase();
        if let Some(rest) = key.strip_prefix("wavecode_") {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(i) = digits.parse::<u32>() {
                set.insert(i);
            }
        }
    }
    set
}

fn wave(p: &Preset, idx: u32) -> Wave {
    let code = WaveCode {
        init: join_code(p, BlockKind::WaveInit, idx as usize),
        frame: join_code(p, BlockKind::WavePerFrame, idx as usize),
        point: join_code(p, BlockKind::WavePerPoint, idx as usize),
    };
    let has_code = !code.point.is_empty() || !code.frame.is_empty() || !code.init.is_empty();
    let enabled_key = wavecode_bool(p, idx, "enabled");
    let enabled = match enabled_key {
        Some(v) => v,
        None => has_code,
    };
    let wave_color = [
        wavecode_fnum(p, idx, "r").unwrap_or(0.0),
        wavecode_fnum(p, idx, "g").unwrap_or(0.0),
        wavecode_fnum(p, idx, "b").unwrap_or(0.0),
        wavecode_fnum(p, idx, "a").unwrap_or(1.0),
    ];
    Wave {
        index: idx,
        enabled,
        mode: wavecode_fnum(p, idx, "wavemode").unwrap_or(0.0),
        spectrum: boolv(wavecode_fnum(p, idx, "bSpectrum")),
        samples: wavecode_fnum(p, idx, "samples").unwrap_or(512.0),
        sep: wavecode_fnum(p, idx, "sep").unwrap_or(0.0),
        use_dots: boolv(wavecode_fnum(p, idx, "bUseDots")),
        draw_thick: boolv(wavecode_fnum(p, idx, "bDrawThick")),
        additive: boolv(wavecode_fnum(p, idx, "bAdditive")),
        scaling: wavecode_fnum(p, idx, "scaling").unwrap_or(1.0),
        smoothing: wavecode_fnum(p, idx, "smoothing").unwrap_or(0.5),
        color: wave_color,
        position: [
            wavecode_fnum(p, idx, "x").unwrap_or(0.5),
            wavecode_fnum(p, idx, "y").unwrap_or(0.5),
        ],
        code,
    }
}

fn shape(p: &Preset, idx: u32) -> Shape {
    let code = ShapeCode {
        init: join_code(p, BlockKind::ShapeInit, idx as usize),
        frame: join_code(p, BlockKind::ShapePerFrame, idx as usize),
        point: join_code(p, BlockKind::ShapePerPoint, idx as usize),
    };
    let has_code = !code.frame.is_empty() || !code.init.is_empty() || !code.point.is_empty();
    let enabled = match shapecode_bool(p, idx, "enabled") {
        Some(v) => v,
        None => has_code,
    };
    let center = [
        shapecode_fnum(p, idx, "r").unwrap_or(1.0),
        shapecode_fnum(p, idx, "g").unwrap_or(0.0),
        shapecode_fnum(p, idx, "b").unwrap_or(0.0),
        shapecode_fnum(p, idx, "a").unwrap_or(1.0),
    ];
    let edge = [
        shapecode_fnum(p, idx, "r2").unwrap_or(0.0),
        // MilkDrop's baked default for the edge green channel is 1.0.
        shapecode_fnum(p, idx, "g2").unwrap_or(1.0),
        shapecode_fnum(p, idx, "b2").unwrap_or(0.0),
        shapecode_fnum(p, idx, "a2").unwrap_or(0.0),
    ];
    let border = [
        shapecode_fnum(p, idx, "border_r").unwrap_or(1.0),
        shapecode_fnum(p, idx, "border_g").unwrap_or(1.0),
        shapecode_fnum(p, idx, "border_b").unwrap_or(1.0),
        shapecode_fnum(p, idx, "border_a").unwrap_or(0.1),
    ];
    Shape {
        index: idx,
        enabled,
        sides: shapecode_fnum(p, idx, "sides").unwrap_or(4.0),
        additive: boolv(shapecode_fnum(p, idx, "additive")),
        thick: boolv(shapecode_fnum(p, idx, "thickOutline")),
        textured: boolv(shapecode_fnum(p, idx, "textured")),
        num_inst: shapecode_fnum(p, idx, "num_inst").unwrap_or(1.0),
        position: [
            shapecode_fnum(p, idx, "x").unwrap_or(0.5),
            shapecode_fnum(p, idx, "y").unwrap_or(0.5),
        ],
        rad: shapecode_fnum(p, idx, "rad").unwrap_or(0.1),
        ang: shapecode_fnum(p, idx, "ang").unwrap_or(0.0),
        tex_ang: shapecode_fnum(p, idx, "tex_ang").unwrap_or(0.0),
        tex_zoom: shapecode_fnum(p, idx, "tex_zoom").unwrap_or(1.0),
        color: center,
        color2: edge,
        border,
        code,
    }
}

/// All custom-shape indices referenced in the preset (params or code).
fn shape_indices(p: &Preset) -> BTreeSet<u32> {
    let mut set = BTreeSet::new();
    for block in p.code_blocks() {
        if matches!(
            block.kind,
            BlockKind::ShapePerFrame | BlockKind::ShapePerPoint | BlockKind::ShapeInit
        ) {
            set.insert(block.index as u32);
        }
    }
    for param in &p.params {
        let key = param.key.to_ascii_lowercase();
        if let Some(rest) = key.strip_prefix("shapecode_") {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(i) = digits.parse::<u32>() {
                set.insert(i);
            }
        }
    }
    set
}

/// Convert a parsed `.milk` preset into the typed render contract.
pub fn from_preset(p: &Preset) -> PresetIR {
    let waves = wave_indices(p)
        .into_iter()
        .map(|idx| wave(p, idx))
        .filter(|w| w.enabled)
        .collect();
    let shapes = shape_indices(p)
        .into_iter()
        .map(|idx| shape(p, idx))
        .filter(|s| s.enabled)
        .collect();

    PresetIR {
        params: p
            .params()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
        per_frame: join_code(p, BlockKind::PerFrame, 0),
        per_frame_init: join_code(p, BlockKind::PerFrameInit, 0),
        per_pixel: join_code(p, BlockKind::PerPixel, 0),
        main_wave: main_wave(p),
        waves,
        shapes,
        shaders: Shaders {
            warp: join_code(p, BlockKind::Warp, 0),
            composite: join_code(p, BlockKind::Composite, 0),
        },
    }
}
