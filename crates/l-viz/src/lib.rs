//! Top-level library unifying the MilkDrop `.milk`, ISF `.fs`, and Shadertoy
//! GLSL/JSON -> WGSL transpilation pipelines against the frozen render contract.

pub mod contract;
pub mod isf;
pub mod milkdrop_per_frame;
pub mod pipeline;
pub mod shadertoy;

pub use contract::{ContractOutput, transpile_contract};
pub use isf::{IsfOutcome, isf_inputs, transpile_isf};
pub use milk_ir::{MainWave, PresetIR, Shaders, Shape, ShapeCode, Wave, WaveCode, from_preset};
pub use milk_parser::Preset;
/// MilkDrop CPU equation engine (per-frame / per-vertex / wave / shape).
pub use milkdrop_engine;
pub use milkdrop_engine::{
    DynamicDrawCall, EngineAudio, GeomDrawSource, GeometryVertex, MathEngine, VertexContext,
    WarpVertex,
};
pub use milkdrop_per_frame::{
    PerFrameModule, WavePrograms, compose_milkdrop_per_frame_module, program_assigns_any,
    render_milkdrop_geometry_wgsl, render_milkdrop_per_frame_wgsl,
    render_milkdrop_per_frame_wgsl_with_init,
};
pub use nseel2_to_wgsl::{GeomStateEntry, GeomStateOrigin, GeometryModuleInfo};
pub use pipeline::{BlockOutcome, Report, parse_preset, transpile};
pub use shadertoy::{ShadertoyOutcome, shadertoy_inputs, shadertoy_program, transpile_shadertoy};
