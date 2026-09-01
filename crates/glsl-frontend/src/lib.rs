//! Lexer/parser/AST for the GLSL subset used in fragment shaders targeting WGSL lowering.

pub mod ast;
pub mod parser;
pub mod preprocess;
pub mod token;

pub use ast::{
    AssignOp, BinOp, Decl, Expr, Function, Global, GlslProgram, RetTy, Stmt, StructDef,
    StructField, Ty, UnOp,
};
pub use parser::{ParseError, parse};
pub use preprocess::preprocess;
pub use token::{LexError, Sym, TokKind, Token, lex};

/// Parse a GLSL shader source string into an AST.
pub fn parse_shader(src: &str) -> Result<GlslProgram, ParseError> {
    parse(src)
}
