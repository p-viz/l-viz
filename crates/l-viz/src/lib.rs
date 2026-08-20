//! Top-level library tying the `.milk` -> WGSL and ISF `.fs` -> WGSL pipelines
//! together.

pub mod contract;
pub mod isf;
pub mod pipeline;
pub mod shadertoy;

pub use contract::{transpile_contract, ContractOutput};
pub use isf::{isf_inputs, transpile_isf, IsfOutcome};
pub use milk_ir::{from_preset, MainWave, PresetIR, Shaders, Shape, ShapeCode, Wave, WaveCode};
pub use milk_parser::Preset;
pub use pipeline::{parse_preset, transpile, BlockOutcome, Report};
pub use shadertoy::{shadertoy_inputs, shadertoy_program, transpile_shadertoy, ShadertoyOutcome};
