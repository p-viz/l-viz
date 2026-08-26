//! Assemble one or more NS-EEL2 passes into a self-contained, naga-valid WGSL
//! module.
//!
//! All variables live in a single read/write storage buffer `vars`; each pass
//! becomes a plain function that reads/writes `vars.*`, and a `@compute`
//! entry point invokes the passes in order.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::codegen::{
    referenced_variables, render_statements, sanitize, GenError, Pass,
};

/// Render a complete WGSL module for the given passes.
pub fn render_module(passes: &[Pass]) -> Result<String, GenError> {
    let mut all_vars: BTreeSet<String> = BTreeSet::new();
    for p in passes {
        all_vars.extend(referenced_variables(&p.program));
    }

    let mut wgsl = String::new();
    if !all_vars.is_empty() {
        wgsl.push_str(&render_buffer(&all_vars));
        wgsl.push('\n');
    }
    // Helper prelude: RNG + zero-stub megabuffer reads (the generic module
    // declares no buffer bindings; the contract per-frame emitter provides
    // real ones) + EEL-signed pow.
    wgsl.push_str(
        "var<private> _rng_state: u32 = 0u;\n\
         fn _rand_next() -> f32 {\n\
         \x20   _rng_state = _rng_state * 747796405u + 2891336453u;\n\
         \x20   let w = ((_rng_state >> ((_rng_state >> 28u) + 4u)) ^ _rng_state);\n\
         \x20   return f32(w & 0xffffffu) / 16777216.0;\n\
         }\n\
         fn _mb_read(_i: f32) -> f32 { return 0.0; }\n\
         fn _gm_read(_i: f32) -> f32 { return 0.0; }\n\n",
    );
    wgsl.push_str(crate::codegen::EEL_POW_FN);
    wgsl.push('\n');
    for (i, pass) in passes.iter().enumerate() {
        wgsl.push_str(&render_pass(i, pass)?);
        wgsl.push('\n');
    }
    wgsl.push_str(&render_entry(passes));
    Ok(wgsl)
}

fn render_buffer(vars: &BTreeSet<String>) -> String {
    let mut sanitized_vars: BTreeSet<String> = BTreeSet::new();
    for name in vars {
        sanitized_vars.insert(sanitize(name));
    }
    let mut out = String::from("struct Vars {\n");
    for name in sanitized_vars {
        let _ = writeln!(out, "    {name}: f32,");
    }
    out.push_str("}\n\n");
    out.push_str("@group(0) @binding(0)\n");
    out.push_str("var<storage, read_write> vars: Vars;\n");
    out
}

fn render_pass(index: usize, pass: &Pass) -> Result<String, GenError> {
    let stmts = render_statements(&pass.program)?;
    let fname = format!("pass_{index}_{}", sanitize(&pass.name));
    let mut out = format!("fn {fname}() {{\n");
    for s in stmts {
        let _ = writeln!(out, "    {s}");
    }
    out.push_str("}\n");
    Ok(out)
}

fn render_entry(passes: &[Pass]) -> String {
    let mut out = String::from("@compute @workgroup_size(1)\nfn compute_main() {\n");
    for (i, pass) in passes.iter().enumerate() {
        let fname = format!(
            "pass_{index}_{name}",
            index = i,
            name = sanitize(&pass.name)
        );
        let _ = writeln!(out, "    {fname}();");
    }
    out.push_str("}\n");
    out
}
