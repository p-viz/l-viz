//! Unified preset IR and serde render contract.
//!
//! [`PresetIR`] is a typed, serializable description of a `.milk` preset that a
//! host renderer (a future projectM-style visualizer, a WASM front end, ...) can
//! consume. It captures preset parameters, per-frame/per-pixel code, wave
//! definitions, and (in later stages) shader bodies and buffer/texture layout.
//!
//! Code is stored as raw source strings here; semantic parsing lives in `nseel2`
//! and WGSL emission in `nseel2-to-wgsl`. This keeps the contract pure data.

use serde::{Deserialize, Serialize};

/// Per-frame / per-point NS-EEL2 code for a custom wave.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct WaveCode {
    /// Runs once when the wave is created.
    pub init: String,
    /// Runs once per frame.
    pub frame: String,
    /// Runs once per sample point.
    pub point: String,
}

/// A single custom wave (`wavecode_N_*` params + `wave_N_*` code).
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct Wave {
    /// Wave index (`N` in `wavecode_N_*`).
    pub index: u32,
    pub enabled: bool,
    /// Wave mode (0-15 in classic MilkDrop).
    pub mode: f32,
    /// Spectrum mode (`bSpectrum`): sample the audio spectrum instead of PCM.
    pub spectrum: bool,
    pub samples: f32,
    pub sep: f32,
    pub use_dots: bool,
    pub draw_thick: bool,
    pub additive: bool,
    pub scaling: f32,
    pub smoothing: f32,
    /// `(r, g, b, a)`.
    pub color: [f32; 4],
    /// `(x, y)` screen position.
    pub position: [f32; 2],
    pub code: WaveCode,
}

/// The built-in waveform configuration (top-level `nWaveMode`, `fWaveScale`, ...).
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct MainWave {
    /// `nWaveMode`.
    pub mode: f32,
    /// `fWaveScale`.
    pub scale: f32,
    /// `fWaveAlpha`.
    pub alpha: f32,
    /// `fWaveSmoothing`.
    pub smoothing: f32,
    /// `fWaveParam`.
    pub param: f32,
    /// `(r, g, b, a)` from `wave_r/g/b/a`.
    pub color: [f32; 4],
    /// `(x, y)` from `wave_x/wave_y`.
    pub position: [f32; 2],
    pub thick: bool,
    pub additive: bool,
    pub dots: bool,
}

/// Per-frame / per-point NS-EEL2 code for a custom shape.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct ShapeCode {
    /// Runs once when the shape is created.
    pub init: String,
    /// Runs once per frame (per instance).
    pub frame: String,
    /// Runs once per polygon vertex (rarely used by presets).
    pub point: String,
}

/// A single custom shape (`shapecode_N_*` params + `shape_N_*` code).
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct Shape {
    /// Shape index (`N` in `shapecode_N_*` / `shape_N_*`).
    pub index: u32,
    pub enabled: bool,
    /// Polygon side count (`nSides` / `sides`).
    pub sides: f32,
    pub additive: bool,
    pub thick: bool,
    pub textured: bool,
    /// Instance count (`num_inst`).
    pub num_inst: f32,
    /// `(x, y)` screen position.
    pub position: [f32; 2],
    /// Radius.
    pub rad: f32,
    /// Rotation angle.
    pub ang: f32,
    /// Texture rotation / zoom when `textured`.
    pub tex_ang: f32,
    pub tex_zoom: f32,
    /// Center `(r, g, b, a)`.
    pub color: [f32; 4],
    /// Edge `(r2, g2, b2, a2)`.
    pub color2: [f32; 4],
    /// Border `(border_r, g, b, a)`.
    pub border: [f32; 4],
    pub code: ShapeCode,
}

/// The two classic MilkDrop pixel shaders, as raw source.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct Shaders {
    /// Raw HLSL warp shader body (`warp_*` fragments).
    pub warp: String,
    /// Raw HLSL composite shader body (`comp_*` fragments).
    pub composite: String,
}

/// The full typed render contract for one preset.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct PresetIR {
    /// All non-code parameters as written (`key`, `value`) pairs.
    pub params: Vec<(String, String)>,
    /// Joined `per_frame_*` source.
    pub per_frame: String,
    /// Joined `per_frame_init_*` source.
    pub per_frame_init: String,
    /// Joined `per_pixel_*` source.
    pub per_pixel: String,
    pub main_wave: MainWave,
    pub waves: Vec<Wave>,
    pub shapes: Vec<Shape>,
    pub shaders: Shaders,
}
