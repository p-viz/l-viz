//! AST, metadata parser, and GLSL frontend integration for ISF (Interactive Shader Format 2.x).

pub mod ast;
pub mod metadata;

pub use ast::{
    AssignOp, BinOp, Decl, Expr, Function, Global, IsfInput, IsfMetadata, IsfProgram, Pass, RetTy,
    Stmt, StructDef, StructField, Ty, UnOp,
};
pub use glsl_frontend::{lex, parse, preprocess, LexError, ParseError, Sym, TokKind, Token};
pub use metadata::{extract_metadata, parse_metadata};

/// Parse an ISF shader source string into a program + metadata.
///
/// The `/*{ ... */` header is extracted and deserialized; the GLSL body is
/// preprocessed and parsed into an [`IsfProgram`].
pub fn parse_shader(src: &str) -> Result<IsfProgram, ParseError> {
    let glsl = glsl_frontend::parse(src)?;
    let mut metadata = Vec::new();
    if let Some(json) = metadata::extract_metadata(src) {
        if let Ok(m) = metadata::parse_metadata(&json) {
            metadata.push(m);
        }
    }
    Ok(IsfProgram {
        version: glsl.version,
        metadata,
        structs: glsl.structs,
        globals: glsl.globals,
        funcs: glsl.funcs,
    })
}
