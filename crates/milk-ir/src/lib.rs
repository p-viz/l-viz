//! # milk-ir
//!
//! Unified preset IR and serde render contract (see [`model`]). Build a
//! [`PresetIR`] from a parsed [`milk_parser::Preset`] via [`from_preset`].

mod build;
mod model;

pub use build::from_preset;
pub use model::{MainWave, PresetIR, Shaders, Shape, ShapeCode, Wave, WaveCode};
