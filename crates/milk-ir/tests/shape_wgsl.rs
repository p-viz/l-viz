//! Emit shape init/per-frame/per-point code (fixtures 270-275) to WGSL through
//! the NS-EEL2 code generator and naga-validate it.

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

/// Render each non-empty shape-code block to a WGSL pass and validate.
fn validate_shape_code(name: &str) {
    let ir = ir_of(name);
    assert!(!ir.shapes.is_empty(), "{name} should have shapes");
    for shape in &ir.shapes {
        for (label, src) in [
            ("point", &shape.code.point),
            ("frame", &shape.code.frame),
            ("init", &shape.code.init),
        ] {
            if src.is_empty() {
                continue;
            }
            let program = nseel2::parse(src)
                .unwrap_or_else(|e| panic!("{name} shape{} {label}: {e}", shape.index));
            let wgsl = render_module(&[Pass {
                name: format!("shape{}_{label}", shape.index),
                program,
            }])
            .unwrap();
            naga_validate(&wgsl);
        }
    }
}

#[test]
fn fixture_271_frame_code_valid() {
    validate_shape_code("271-shape-per-frame.milk");
}

#[test]
fn fixture_272_init_and_frame_valid() {
    validate_shape_code("272-shape-init-frame.milk");
}

#[test]
fn fixture_273_point_code_valid() {
    validate_shape_code("273-shape-per-point.milk");
}

#[test]
fn fixture_274_multi_shape_valid() {
    validate_shape_code("274-shape-multi.milk");
}

#[test]
fn fixture_275_full_params_valid() {
    validate_shape_code("275-shape-full-params.milk");
}

#[test]
fn snapshot_272_shape_frame_wgsl() {
    let ir = ir_of("272-shape-init-frame.milk");
    let src = &ir.shapes[0].code.frame;
    let program = nseel2::parse(src).unwrap();
    let wgsl = render_module(&[Pass {
        name: "shape0_frame".into(),
        program,
    }])
    .unwrap();
    naga_validate(&wgsl);
    insta::assert_snapshot!(wgsl);
}
