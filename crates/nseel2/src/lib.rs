//! # NS-EEL2 Engine
//!
//! A lexer, recursive-descent parser, AST, and reference interpreter for the
//! NS-EEL2 expression language used by MilkDrop preset equations.
//!
//! This crate is deliberately **independent of WGSL/codegen concerns**: it
//! answers "what does this preset's equation mean" and can be tested on its own.
//! The `nseel2-to-wgsl` crate later consumes [`Program`] to emit shader code.
//!
//! ## Example
//! ```no_run
//! use l_viz_nseel2::{parse, Interpreter, Scope};
//!
//! let program = parse("zoom = zoom + 0.1 * sin(time);").unwrap();
//! let mut scope = Scope::new();
//! scope.bind("zoom", 1.0);
//! scope.bind("time", 0.5);
//! Interpreter::new().eval_program(&program, &mut scope).unwrap();
//! # let _ = Interpreter::new();
//! ```

mod ast;
mod interp;
mod parser;
mod token;

pub use ast::{BinOp, Expr, Program, Stmt, UnOp};
pub use interp::{
    EvalError, GMEGABUF_TOTAL_SLOTS, Interpreter, MAX_LOOP_ITERATIONS, MEGABUF_SLOTS, PcgRand,
    REG_SLOTS, Scope, reg_index,
};
pub use parser::{ParseError, parse, parse_block_tolerant};
pub use token::{LexError, Lexer, Tok, tokenize};
