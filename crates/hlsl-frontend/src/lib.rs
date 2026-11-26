//! Lexer/parser/AST for the MilkDrop subset of HLSL shader bodies.
//!
//! This stage parses the bodies MilkDrop stores under `warp_*`/`comp_*` keys
//! (see `l-viz-milk-parser`'s `BlockKind::Warp` / `Composite`). It is split so
//! that a later stage (`l-viz-hlsl-to-wgsl`) lowers the produced AST to WGSL.

pub mod ast;
pub mod parser;
pub mod preprocess;
pub mod token;

pub use ast::{AssignOp, BinOp, Expr, Function, Param, ShaderProgram, Stmt, Ty, UnOp};
pub use parser::{ParseError, parse};
pub use preprocess::preprocess;

/// Parse a shader body string into its statement list.
pub fn parse_shader(src: &str) -> Result<ShaderProgram, ParseError> {
    parser::parse(src)
}
