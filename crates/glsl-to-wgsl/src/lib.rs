//! GLSL AST → naga-valid WGSL fragment lowerer targeting the frozen render contract.

pub mod codegen;
pub mod config;
pub mod contract;

pub use codegen::{GenError, render_wgsl, sanitize, shape_of_ty};
pub use config::{
    ChannelKind, CustomUniformBlock, CustomUniformField, EntryConvention, GlslConfig, Shape,
};
pub use contract::{
    AUDIO_FIELDS, BINDING_FEEDBACK, BINDING_FFT_STORAGE, BINDING_ISF_UNIFORM,
    BINDING_SAMPLER_FEEDBACK, BINDING_UNIFORM, audio_block_struct, ichannel_sampler,
    ichannel_texture, uniform_source,
};
