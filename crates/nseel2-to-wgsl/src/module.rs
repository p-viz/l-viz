//! Assemble one or more NS-EEL2 passes into a self-contained, naga-valid WGSL
//! module.
//!
//! All variables live in a single read/write storage buffer `vars`; each pass
//! becomes a plain function that reads/writes `vars.*`, and a `@compute`
//! entry point invokes the passes in order.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::codegen::{referenced_variables, render_statements, GenError, Pass};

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
    for (i, pass) in passes.iter().enumerate() {
        wgsl.push_str(&render_pass(i, pass)?);
        wgsl.push('\n');
    }
    wgsl.push_str(&render_entry(passes));
    Ok(wgsl)
}

fn render_buffer(vars: &BTreeSet<String>) -> String {
    let mut out = String::from("struct Vars {\n");
    for name in vars {
        let _ = writeln!(out, "    {name}: f32,");
    }
    out.push_str("}\n\n");
    out.push_str("@group(0) @binding(0)\n");
    out.push_str("var<storage, read_write> vars: Vars;\n");
    out
}

fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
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
