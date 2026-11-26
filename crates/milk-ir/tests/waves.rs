//! Fixture-driven tests for the wave render-contract model (`milk-ir`).

use std::path::{Path, PathBuf};

use l_viz_milk_ir::{PresetIR, from_preset};
use milk_parser::Preset;

fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/milkdrop/test-shaders")
        .canonicalize()
        .expect("shaders/milkdrop/test-shaders/ should exist")
}

fn ir(name: &str) -> PresetIR {
    let text = std::fs::read_to_string(corpus_dir().join(name))
        .unwrap_or_else(|e| panic!("read {name}: {e}"));
    let preset: Preset = milk_parser::parse(&text).unwrap_or_else(|e| panic!("parse {name}: {e}"));
    from_preset(&preset)
}

// ---- Category 4: built-in wave modes (no custom wavecode) ----

#[test]
fn fixture_200_mode0() {
    let ir = ir("200-wave.milk");
    assert_eq!(ir.main_wave.mode, 0.0);
    assert!(ir.waves.is_empty());
}

#[test]
fn fixture_201_mode1() {
    assert_eq!(ir("201-wave.milk").main_wave.mode, 1.0);
}

#[test]
fn fixture_215_mode15() {
    assert_eq!(ir("215-wave.milk").main_wave.mode, 15.0);
}

#[test]
fn fixtures_202_through_214_modes() {
    for n in 200..=214u32 {
        assert_eq!(
            ir(&format!("{n:03}-wave.milk")).main_wave.mode,
            (n - 200) as f32,
            "expected wave mode {} for fixture {n}",
            n - 200
        );
    }
}

// ---- Category 4: smoothing variants with a custom wavecode ----

#[test]
fn fixture_240_smoothing_0() {
    let ir = ir("240-wave-smooth-00.milk");
    assert_eq!(ir.main_wave.mode, 6.0);
    assert_eq!(ir.main_wave.smoothing, 0.0);

    assert_eq!(ir.waves.len(), 1);
    let w = &ir.waves[0];
    assert_eq!(w.index, 0);
    assert!(w.enabled);
    assert_eq!(w.smoothing, 0.0);
    assert_eq!(w.code.point, "x=sample;\ny=y+value1;");
    // green wave: g=1, r/b=0
    assert_eq!(w.color, [0.0, 1.0, 1.0, 1.0]);
    assert_eq!(w.position, [0.5, 0.4]);
}

#[test]
fn fixture_242_smoothing_80() {
    let ir = ir("242-wave-smooth-80.milk");
    assert_eq!(ir.main_wave.smoothing, 0.80);
    assert_eq!(ir.waves[0].smoothing, 0.80);
}

#[test]
fn fixture_245_smoothing_100() {
    let ir = ir("245-wave-smooth-100.milk");
    assert_eq!(ir.main_wave.smoothing, 1.00);
    assert_eq!(ir.waves[0].smoothing, 1.00);
}

// ---- Category 5: wavecode blocks / spectrum ----

#[test]
fn fixture_250_wavecode_point_code() {
    let ir = ir("250-wavecode.milk");
    assert_eq!(ir.waves.len(), 1);
    let w = &ir.waves[0];
    assert!(w.enabled);
    assert!(!w.spectrum);
    assert_eq!(w.code.point, "x=x+value1/2\ny=y+value2/2;");
}

#[test]
fn fixture_251_spectrum_flags() {
    let ir = ir("251-wavecode-spectrum.milk");
    assert_eq!(ir.waves.len(), 2);
    assert!(!ir.waves[0].spectrum, "wave 0 is PCM");
    assert!(ir.waves[1].spectrum, "wave 1 is spectrum");
    assert_eq!(ir.waves[1].code.point, "x=sample;\ny=0.25+value1;");
}

#[test]
fn fixture_252_multi_wave_rich_params() {
    let ir = ir("252-wavecode-spectrum2.milk");
    assert_eq!(ir.waves.len(), 2);
    let w = &ir.waves[1];
    assert_eq!(w.samples, 512.0);
    assert_eq!(w.sep, 256.0);
    assert!(w.spectrum);
    assert!(!w.use_dots);
    assert!(w.draw_thick);
    assert!(w.additive);
    assert_eq!(w.scaling, 1.0);
    assert_eq!(w.smoothing, 0.8);
    assert_eq!(w.color, [1.0, 1.0, 1.0, 1.0]);
    // multi-fragment per-point program survives joining
    assert!(w.code.point.contains("below(sample,1)"));
    assert!(w.code.point.contains("if(sw,osa,sample)"));
    assert!(w.code.point.contains("max(0,min(a,1))"));
}

// ---- Render contract: serde round-trip ----

#[test]
fn json_round_trip() {
    let ir = ir("252-wavecode-spectrum2.milk");
    let json = serde_json::to_string(&ir).unwrap();
    let back: PresetIR = serde_json::from_str(&json).unwrap();
    assert_eq!(ir, back);
}

#[test]
fn snapshot_252_json() {
    let ir = ir("252-wavecode-spectrum2.milk");
    let json = serde_json::to_string_pretty(&ir).unwrap();
    insta::assert_snapshot!(json);
}

#[test]
fn fixture_260_composite_shader_captured() {
    let ir = ir("260-compshader-noise_lq.milk");
    assert!(
        ir.shaders
            .composite
            .contains("tex2D(sampler_fw_noise_lq, uv)")
    );
    assert!(ir.shaders.warp.is_empty());
}

#[test]
fn fixture_261_composite_shader_captured() {
    let ir = ir("261-compshader-noisevol_lq.milk");
    assert!(
        ir.shaders
            .composite
            .contains("tex3D(sampler_fw_noisevol_lq")
    );
}
