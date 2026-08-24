//! GLSL AST → naga-valid WGSL fragment lowerer targeting the frozen render contract.

pub mod codegen;
pub mod config;
pub mod contract;

pub use codegen::{render_wgsl, sanitize, shape_of_ty, GenError};
pub use config::{
    ChannelKind, CustomUniformBlock, CustomUniformField, EntryConvention, GlslConfig, Shape,
};
pub use contract::{
    audio_block_struct, ichannel_sampler, ichannel_texture, uniform_source, AUDIO_FIELDS,
    BINDING_FEEDBACK, BINDING_FFT_STORAGE, BINDING_ISF_UNIFORM, BINDING_SAMPLER_FEEDBACK,
    BINDING_UNIFORM,
};
