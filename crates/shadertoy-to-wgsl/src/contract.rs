//! Frozen render contract for Shadertoy (mirrors isf-to-wgsl and hlsl-to-wgsl).
//! Re-exports the canonical AudioBlock and binding indices so Shadertoy WGSL
//! targets the same bind group as ISF/MilkDrop.

pub use isf_to_wgsl::contract::{
    audio_block_struct, ichannel_sampler, ichannel_texture, uniform_source, AUDIO_FIELDS,
    BINDING_FEEDBACK, BINDING_FFT_STORAGE, BINDING_ISF_UNIFORM, BINDING_SAMPLER_FEEDBACK,
    BINDING_UNIFORM,
};
