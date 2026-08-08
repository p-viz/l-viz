//! Top-level library tying the `.milk` -> WGSL pipeline together.

pub mod contract;
pub mod pipeline;

pub use milk_ir::{from_preset, MainWave, PresetIR, Shaders, Shape, ShapeCode, Wave, WaveCode};
pub use milk_parser::Preset;
pub use pipeline::{parse_preset, transpile, BlockOutcome, Report};
pub use contract::{transpile_contract, ContractOutput};

