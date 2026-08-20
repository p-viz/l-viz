//! Shadertoy frontend: parse Shadertoy JSON + GLSL bodies into an AST.
//!
//! Shadertoy shaders are distributed as JSON (`{ ver, renderpass[{ name, type, code, inputs, outputs }] }`)
//! where each `code` is a GLSL fragment containing `mainImage(out vec4, in vec2)`.
//! The `Common` pass (type `"common"`) holds helper code prepended to every other pass.
//!
//! This crate reuses `isf-frontend`'s lexer/preprocessor/AST/parser for the GLSL subset
//! (the two formats share the same language). A [`ShadertoyProgram`] is a collection of
//! passes each with a parsed [`isf_frontend::IsfProgram`] plus the synthetic input metadata
//! needed for codegen to resolve `iChannelN` textures.

pub mod program;

pub use program::{
    ShaderToyInput, ShaderToyOutput, ShadertoyPass, ShadertoyProgram, parse_json, parse_shader,
    parse_shadertoy_json, ParseError,
};
pub use isf_frontend::ast::{AssignOp, BinOp, Decl, Expr, Function, Global, RetTy, Stmt, Ty, UnOp};
pub use isf_frontend::parser::ParseError as GlslParseError;
pub use isf_frontend::{IsfProgram, IsfMetadata, IsfInput, Pass};

/// Convenience re-export for codegen crates.
pub use isf_frontend as isf_frontend_reexport;
