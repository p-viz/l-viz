//! Configuration and environment options for GLSL -> WGSL lowering.

use std::collections::BTreeMap;

/// Shape of a GLSL / WGSL value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Shape {
    /// Scalar float/int/bool (`f32`, `i32`, `bool`).
    S,
    /// 2D vector (`vec2f`, `vec2<f32>`, `vec2<i32>`).
    V2,
    /// 3D vector (`vec3f`, `vec3<f32>`).
    V3,
    /// 4D vector (`vec4f`, `vec4<f32>`).
    V4,
    /// Square matrix of dimension `N` (`mat2x2f`, `mat3x3f`, `mat4x4f`).
    Mat(u32),
    /// User-defined struct name.
    Struct(String),
}

impl Shape {
    pub fn rank(&self) -> u32 {
        match self {
            Shape::S => 1,
            Shape::V2 => 2,
            Shape::V3 => 3,
            Shape::V4 => 4,
            Shape::Mat(n) => n * n,
            Shape::Struct(_) => 0,
        }
    }
}

/// Entry point convention for the generated fragment shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EntryConvention {
    /// Auto-detect: if `mainImage` is found, lower as `MainImage`; otherwise `main`.
    #[default]
    Auto,
    /// Standard void main() reading gl_FragCoord and writing gl_FragColor.
    StandardMain,
    /// void mainImage(out vec4 fragColor, in vec2 fragCoord).
    MainImage,
}

/// A field within a custom uniform block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomUniformField {
    pub name: String,
    pub wgsl_type: String, // e.g. "f32", "vec2f", "vec4f"
    pub shape: Shape,
}

/// A custom uniform block (e.g., `@group(0) @binding(2) var<uniform> isf: IsfUniforms;`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomUniformBlock {
    pub struct_name: String,
    pub group: u32,
    pub binding: u32,
    pub instance_name: String,
    pub fields: Vec<CustomUniformField>,
}

/// Configuration options passed to `render_wgsl`.
#[derive(Debug, Clone, Default)]
pub struct GlslConfig {
    /// Entry point convention.
    pub entry_convention: EntryConvention,
    /// Active pass index for multi-pass shaders.
    pub pass_index: f64,
    /// Optional custom uniform buffer layout (e.g. for ISF uniforms).
    pub custom_uniform_block: Option<CustomUniformBlock>,
    /// Pre-assigned texture channel bindings (name -> channel index 0..9).
    pub channel_bindings: BTreeMap<String, u32>,
}

impl GlslConfig {
    pub fn isf_default() -> Self {
        Self {
            entry_convention: EntryConvention::Auto,
            pass_index: 0.0,
            custom_uniform_block: None,
            channel_bindings: BTreeMap::new(),
        }
    }

    pub fn shadertoy_default() -> Self {
        Self {
            entry_convention: EntryConvention::MainImage,
            pass_index: 0.0,
            custom_uniform_block: None,
            channel_bindings: BTreeMap::new(),
        }
    }
}
