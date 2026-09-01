//! CPU MilkDrop preset equation engine: per-frame / per-vertex / custom
//! wave & shape evaluation over precompiled EEL expression ASTs.
//!
//! Migrated verbatim from the t-viz application so the engine can be shared
//! by any host (terminal visualizer, future GUI) and serve as the golden
//! reference for the WGSL compute migration (RENDER-CONTRACT.md Part C).
//!
//! The crate is host-agnostic: no wgpu/cpal/crossterm dependencies. Audio
//! input arrives as the plain [`EngineAudio`] DTO; hosts convert their own
//! feature structs into it.

pub mod audio;
pub mod builtin_waves;
pub mod custom_shapes;
pub mod custom_waves;
pub mod defaults;
pub mod math_context;
pub mod math_engine;
pub mod math_expr;
pub mod motion_vectors;
pub mod nseel2_bridge;
pub mod vertex_context;
pub mod vertex_types;
pub mod warp_mesh;

pub use audio::EngineAudio;
pub use math_engine::{GeomDrawSource, MathEngine};
/// Re-export of the equation substrate so hosts can reference shared
/// constants (e.g. `nseel2::MEGABUF_SLOTS`) without a direct dependency.
pub use nseel2;
pub use vertex_context::VertexContext;
pub use vertex_types::{DynamicDrawCall, GeometryVertex, WarpVertex};
