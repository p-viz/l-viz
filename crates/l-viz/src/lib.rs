//! Top-level library tying the `.milk` -> WGSL and ISF `.fs` -> WGSL pipelines
//! together.

pub mod contract;
pub mod isf;
pub mod milkdrop_per_frame;
pub mod pipeline;
pub mod shadertoy;

pub use contract::{transpile_contract, ContractOutput};
pub use isf::{isf_inputs, transpile_isf, IsfOutcome};
pub use milk_ir::{from_preset, MainWave, PresetIR, Shaders, Shape, ShapeCode, Wave, WaveCode};
pub use milk_parser::Preset;
/// MilkDrop CPU equation engine (per-frame / per-vertex / wave / shape).
pub use milkdrop_engine;
pub use milkdrop_engine::{
    DynamicDrawCall, EngineAudio, GeomDrawSource, GeometryVertex, MathEngine, VertexContext,
    WarpVertex,
};
pub use milkdrop_per_frame::{
    compose_milkdrop_per_frame_module, program_assigns_any, render_milkdrop_geometry_wgsl,
    render_milkdrop_per_frame_wgsl, render_milkdrop_per_frame_wgsl_with_init, PerFrameModule,
    WavePrograms,
};
pub use pipeline::{parse_preset, transpile, BlockOutcome, Report};
pub use shadertoy::{shadertoy_inputs, shadertoy_program, transpile_shadertoy, ShadertoyOutcome};
