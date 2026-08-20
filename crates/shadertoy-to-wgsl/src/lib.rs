//! Shadertoy GLSL AST → WGSL lowerer targeting the frozen render contract.
//!
//! This is the Shadertoy analogue of `isf-to-wgsl`: it lowers the
//! `shadertoy-frontend` AST (which itself reuses `isf-frontend`'s parser) directly
//! to a naga-valid WGSL fragment module. The emitted module targets the same
//! frozen bindings as ISF/MilkDrop (`AudioBlock` at binding 0, iChannel textures
//! at 4+2n).

pub mod contract;
pub mod codegen;

pub use codegen::{render_wgsl, render_pass_wgsl, render_effect_wgsl, render_image_wgsl, sanitize, GenError};
