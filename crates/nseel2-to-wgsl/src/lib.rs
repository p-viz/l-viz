//! # NS-EEL2 -> WGSL code generation
//!
//! Lowers the [`nseel2`] AST into WGSL expressions/statements and assembles them
//! into naga-valid WGSL modules. Kept decoupled from HLSL handling so that
//! "what does this equation mean" (nseel2) and "is the emitted WGSL valid"
//! (naga, exercised in tests and the CLI) can be tested independently.
//!
//! See [`codegen`] for the NS-EEL2 -> WGSL lowering rules and documented
//! deviations (e.g. `rand()` stubbing).

pub mod codegen;
pub mod module;

pub use codegen::{
    GenError, GeomStateEntry, GeomStateOrigin, GeometryModuleInfo, Pass, ShapeGpuSpec, WaveGpuSpec,
    derive_frame_state_vars, expr, fmt_f32, render_geometry_contract_wgsl,
    render_per_frame_and_vertex_contract_wgsl, render_per_frame_contract_wgsl,
    render_per_pixel_contract_wgsl, render_statements, var_ref,
};
pub use module::render_module;
