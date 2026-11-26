//! Fixture-driven tests for the custom-shape render-contract model (`milk-ir`).

use std::path::{Path, PathBuf};

use l_viz_milk_ir::{PresetIR, Shape, from_preset};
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

fn shape(ir: &PresetIR, index: u32) -> &Shape {
    ir.shapes
        .iter()
        .find(|s| s.index == index)
        .unwrap_or_else(|| panic!("no shape {index}"))
}

#[test]
fn fixture_270_simple_params() {
    let ir = ir("270-shape-simple.milk");
    assert_eq!(ir.shapes.len(), 1);
    let s = &ir.shapes[0];
    assert_eq!(s.index, 0);
    assert!(s.enabled);
    assert_eq!(s.sides, 4.0);
    assert!(!s.additive);
    assert!(s.thick);
    assert!(!s.textured);
    assert_eq!(s.num_inst, 1.0);
    assert_eq!(s.position, [0.5, 0.5]);
    assert_eq!(s.rad, 0.1);
    assert_eq!(s.ang, 0.0);
    assert_eq!(s.color, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(s.color2, [0.0, 1.0, 0.0, 0.0]);
    assert_eq!(s.border, [1.0, 1.0, 1.0, 0.1]);
    assert!(s.code.frame.is_empty() && s.code.init.is_empty());
}

#[test]
fn fixture_271_per_frame_code() {
    let ir = ir("271-shape-per-frame.milk");
    let s = shape(&ir, 0);
    assert_eq!(s.sides, 6.0);
    assert_eq!(s.rad, 0.2);
    assert_eq!(s.color, [1.0, 0.5, 0.0, 0.8]);
    // Joined per-frame fragments preserve the missing trailing semicolon line.
    assert_eq!(
        s.code.frame,
        "ang = .25*time;\nx=sin(q1*0.5) * 0.05 + 0.5\ny=cos(q1*0.63)* 0.05 + 0.5"
    );
}

#[test]
fn fixture_272_init_and_frame() {
    let ir = ir("272-shape-init-frame.milk");
    let s = shape(&ir, 0);
    assert_eq!(s.code.init, "vx=0\nvy=0.1");
    assert!(s.code.frame.contains("rad=rad*sounds*0.6;"));
    assert!(s.code.frame.contains("t1=q1;"));
    assert_eq!(s.sides, 3.0);
}

#[test]
fn fixture_273_per_point_code() {
    let ir = ir("273-shape-per-point.milk");
    let s = shape(&ir, 0);
    assert_eq!(
        s.code.point,
        "x=x+0.05*sin(ang*7)\ny=y+0.05*cos(ang*7);\nr=r+0.01*sample;"
    );
    assert_eq!(s.sides, 5.0);
}

#[test]
fn fixture_274_multi_shape_indices() {
    let ir = ir("274-shape-multi.milk");
    assert_eq!(ir.shapes.len(), 2);
    let s0 = shape(&ir, 0);
    let s1 = shape(&ir, 1);
    assert_eq!(s0.sides, 4.0);
    assert_eq!(s0.color, [1.0, 0.0, 0.0, 0.5]);
    assert_eq!(s1.sides, 8.0);
    assert!(s1.additive);
    assert_eq!(s1.position, [0.25, 0.75]);
    assert_eq!(s1.rad, 0.4);
    assert_eq!(s1.color, [0.0, 1.0, 1.0, 1.0]);
    assert!(s1.code.frame.contains("ang = ang + 0.05*time;"));
    assert!(s0.code.frame.is_empty());
}

#[test]
#[allow(clippy::approx_constant)] // 0.7854 / 0.3927 are deliberate pi-aligned fixture values
fn fixture_275_full_params() {
    let ir = ir("275-shape-full-params.milk");
    let s = shape(&ir, 0);
    assert_eq!(s.sides, 7.0);
    assert!(s.additive && s.thick && s.textured);
    assert_eq!(s.num_inst, 64.0);
    assert_eq!(s.position, [0.312, 0.688]);
    assert_eq!(s.rad, 0.15);
    assert_eq!(s.ang, 0.7854);
    assert_eq!(s.tex_ang, 0.3927);
    assert_eq!(s.tex_zoom, 2.0);
    assert_eq!(s.color, [0.9, 0.2, 0.4, 0.75]);
    assert_eq!(s.color2, [0.1, 0.9, 0.3, 0.25]);
    assert_eq!(s.border, [1.0, 1.0, 1.0, 0.05]);
    assert!(
        s.code
            .frame
            .contains("tex_zoom = tex_zoom + 0.1*sin(frame);")
    );
}

#[test]
fn disabled_shape_excluded() {
    // Only enabled/active shapes are emitted into the render contract.
    let src = "[preset00]\nshapecode_2_enabled=0\nshapecode_2_sides=4\n";
    let preset: Preset = milk_parser::parse(src).unwrap();
    let ir = from_preset(&preset);
    assert!(ir.shapes.is_empty());
}

#[test]
fn json_round_trip() {
    let ir = ir("275-shape-full-params.milk");
    let json = serde_json::to_string(&ir).unwrap();
    let back: PresetIR = serde_json::from_str(&json).unwrap();
    assert_eq!(ir, back);
}

#[test]
fn snapshot_275_shape_json() {
    let ir = ir("275-shape-full-params.milk");
    let json = serde_json::to_string_pretty(&ir).unwrap();
    insta::assert_snapshot!(json);
}
