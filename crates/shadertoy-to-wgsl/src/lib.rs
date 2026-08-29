//! Shadertoy GLSL AST -> naga-valid WGSL lowering targeting the frozen render contract.

pub mod codegen;
pub mod contract;

pub use codegen::{
    GenError, render_effect_wgsl, render_image_wgsl, render_pass_wgsl, render_wgsl, sanitize,
    shape_of_ty,
};
pub use contract::*;
