//! Dump the emitted WGSL for an ISF shader file (or a raw string) to stdout.
//! Useful while debugging the AST -> WGSL lowering.
//!
//! ```
//! cargo run -p isf-to-wgsl --example dump-wgsl -- shaders/isf/test-shaders/090-noise-fbm.fs
//! ```

use std::path::Path;

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(input) = args.next() else {
        eprintln!("usage: dump-wgsl <file> [file ...]");
        std::process::exit(2);
    };
    let text = if Path::new(&input).exists() {
        std::fs::read_to_string(&input).unwrap_or_else(|e| {
            eprintln!("read {input}: {e}");
            std::process::exit(1);
        })
    } else {
        input.clone()
    };
    let program = match isf_frontend::parse_shader(&text) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("parse error: {e}");
            std::process::exit(1);
        }
    };
    match l_viz_isf_to_wgsl::render_wgsl(&program) {
        Ok(wgsl) => println!("{wgsl}"),
        Err(e) => {
            eprintln!("codegen error: {e}");
            std::process::exit(1);
        }
    }
}
