//! Shadertoy frontend: parse Shadertoy JSON + GLSL bodies into an AST.
//!
//! Shadertoy shaders are distributed as JSON (`{ ver, renderpass[{ name, type, code, inputs, outputs }] }`)
//! where each `code` is a GLSL fragment containing `mainImage(out vec4, in vec2)`.
//! The `Common` pass (type `"common"`) holds helper code prepended to every other pass.

pub mod program;

pub use glsl_frontend::ast::{
    AssignOp, BinOp, Decl, Expr, Function, Global, GlslProgram, RetTy, Stmt, StructDef, Ty, UnOp,
};
pub use glsl_frontend::parser::ParseError as GlslParseError;
pub use program::{
    ParseError, ShaderToyInfo, ShaderToyInput, ShaderToyOutput, ShadertoyPass, ShadertoyProgram,
    detect_ichannels, parse_json, parse_shader, parse_shadertoy_json,
};
