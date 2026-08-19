//! Lexer/parser/AST for the GLSL subset used by ISF (Interactive Shader Format
//! 2.x) shader bodies, plus the JSON metadata header.
//!
//! This stage parses a complete ISF shader into an [`IsfProgram`]: a `#version`
//! directive, the `/*{ ... */` JSON metadata (inputs, passes), top-level global
//! declarations, and user functions (including the `main` / `mainImage` entry
//! points). A later stage ([`isf_to_wgsl`]) lowers the AST to WGSL — the same
//! split the MilkDrop path uses between `hlsl-frontend` and `hlsl-to-wgsl`.

pub mod ast;
pub mod metadata;
pub mod parser;
pub mod preprocess;
mod token;

pub use ast::{
    AssignOp, BinOp, Decl, Expr, Function, Global, IsfInput, IsfMetadata, IsfProgram, Pass, RetTy,
    Stmt, Ty, UnOp,
};
pub use metadata::{extract_metadata, parse_metadata};
pub use parser::{parse, ParseError};

/// Parse an ISF shader source string into a program + metadata.
///
/// The `/*{ ... */` header is extracted and deserialized; the GLSL body is
/// preprocessed (`#version`/`#define`/`#if`) and parsed. A malformed metadata
/// block is recorded but does not abort the parse — the body recovers.
pub fn parse_shader(src: &str) -> Result<IsfProgram, ParseError> {
    let mut program = parse(src)?;
    if let Some(json) = metadata::extract_metadata(src) {
        if let Ok(m) = metadata::parse_metadata(&json) {
            program.metadata.push(m);
        }
    }
    Ok(program)
}
