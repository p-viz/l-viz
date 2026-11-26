//! Fixture-driven tests: MilkDrop composite shaders -> WGSL -> naga validation.

use std::path::{Path, PathBuf};

use hlsl_frontend::parse;
use l_viz_hlsl_to_wgsl::render_wgsl;
use milk_ir::{PresetIR, from_preset};
use milk_parser::Preset;

fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/milkdrop/test-shaders")
        .canonicalize()
        .expect("milkdrop/test-shaders/ should exist")
}

fn composite_of(name: &str) -> String {
    let text = std::fs::read_to_string(corpus_dir().join(name))
        .unwrap_or_else(|e| panic!("read {name}: {e}"));
    let preset: Preset = milk_parser::parse(&text).unwrap_or_else(|e| panic!("parse {name}: {e}"));
    let ir: PresetIR = from_preset(&preset);
    ir.shaders.composite
}

fn naga_validate(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("wgsl parse failed: {e:?}\n---\n{wgsl}"));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("naga validation failed: {e:?}\n---\n{wgsl}"));
}

/// Full pipeline for one fixture: body -> HLSL AST -> WGSL -> naga-validate.
fn validate_fixture(name: &str) -> String {
    let body = composite_of(name);
    let program = parse(&body).unwrap_or_else(|e| panic!("{name} parse: {e}\n---\n{body}"));
    let wgsl = render_wgsl(&program).unwrap_or_else(|e| panic!("{name} render: {e}"));
    naga_validate(&wgsl);
    wgsl
}

#[test]
fn fixture_260_compshader_noise_lq_valid() {
    let _ = validate_fixture("260-compshader-noise_lq.milk");
}

#[test]
fn fixture_261_compshader_noisevol_lq_valid() {
    let _ = validate_fixture("261-compshader-noisevol_lq.milk");
}

#[test]
fn snapshot_260_composite_wgsl() {
    let wgsl = validate_fixture("260-compshader-noise_lq.milk");
    insta::assert_snapshot!(wgsl);
}

#[test]
fn snapshot_261_composite_wgsl() {
    let wgsl = validate_fixture("261-compshader-noisevol_lq.milk");
    insta::assert_snapshot!(wgsl);
}
