//! Emit per-point wave code (fixtures 250-252) to WGSL and naga-validate it.

use std::path::{Path, PathBuf};

use l_viz_milk_ir::{PresetIR, from_preset};
use milk_parser::Preset;
use nseel2_to_wgsl::{Pass, render_module};

fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/milkdrop/test-shaders")
        .canonicalize()
        .expect("shaders/milkdrop/test-shaders/ should exist")
}

fn ir_of(name: &str) -> PresetIR {
    let text = std::fs::read_to_string(corpus_dir().join(name))
        .unwrap_or_else(|e| panic!("read {name}: {e}"));
    let preset: Preset = milk_parser::parse(&text).unwrap_or_else(|e| panic!("parse {name}: {e}"));
    from_preset(&preset)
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
        .unwrap_or_else(|e| panic!("naga validation failed: {e}\n---\n{wgsl}"));
}

/// Render one pass per wave with non-empty code and validate the module.
fn validate_wave_code(name: &str) {
    let ir = ir_of(name);
    assert!(!ir.waves.is_empty(), "{name} should have waves");
    for wave in &ir.waves {
        for (label, src) in [
            ("point", &wave.code.point),
            ("frame", &wave.code.frame),
            ("init", &wave.code.init),
        ] {
            if src.is_empty() {
                continue;
            }
            let program = nseel2::parse(src)
                .unwrap_or_else(|e| panic!("{name} wave{} {label}: {e}", wave.index));
            let wgsl = render_module(&[Pass {
                name: format!("wave{}_{label}", wave.index),
                program,
            }])
            .unwrap();
            naga_validate(&wgsl);
        }
    }
}

#[test]
fn fixture_250_wavecode_emits_valid_wgsl() {
    validate_wave_code("250-wavecode.milk");
}

#[test]
fn fixture_251_spectrum_emits_valid_wgsl() {
    validate_wave_code("251-wavecode-spectrum.milk");
}

#[test]
fn fixture_252_multi_wave_emits_valid_wgsl() {
    validate_wave_code("252-wavecode-spectrum2.milk");
}

#[test]
fn snapshot_250_per_point_wgsl() {
    let ir = ir_of("250-wavecode.milk");
    let src = &ir.waves[0].code.point;
    let program = nseel2::parse(src).unwrap();
    let wgsl = render_module(&[Pass {
        name: "wave0_point".into(),
        program,
    }])
    .unwrap();
    naga_validate(&wgsl);
    insta::assert_snapshot!(wgsl);
}
