//! Fixture-driven tests: parse real `shaders/test-shaders` files, extract the
//! NS-EEL2 code with `milk-parser`, evaluate with `nseel2`, and assert the
//! resulting variable values against hand-computed expectations.
//!
//! Covers fixtures 100–110 (per-frame / per-pixel / per-frame-init equations).

use std::path::{Path, PathBuf};

use l_viz_nseel2::{Interpreter, Scope, parse};
use milk_parser::{BlockKind, Preset, join_sources};

fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/milkdrop/test-shaders")
        .canonicalize()
        .expect("shaders/milkdrop/test-shaders/ should exist")
}

fn preset(name: &str) -> Preset {
    let text = std::fs::read_to_string(corpus_dir().join(name))
        .unwrap_or_else(|e| panic!("read {name}: {e}"));
    milk_parser::parse(&text).unwrap_or_else(|e| panic!("parse {name}: {e}"))
}

/// Join a code group into a single program string.
fn source_of(p: &Preset, kind: BlockKind) -> String {
    join_sources(&p.code_group(kind, 0))
}

/// Evaluate a program string against seeded variables, returning the final scope.
fn run(source: &str, vars: &[(&str, f64)]) -> Scope {
    let program = parse(source).unwrap_or_else(|e| panic!("nseel2 parse {source:?}: {e}"));
    let mut scope = Scope::new();
    for (k, v) in vars {
        scope.bind(k, *v);
    }
    Interpreter::new()
        .eval_program(&program, &mut scope)
        .unwrap();
    scope
}

fn assert_close(actual: f64, expected: f64, label: &str) {
    let eps = 1e-9;
    assert!(
        (actual - expected).abs() < eps,
        "{label}: got {actual}, expected {expected}"
    );
}

const PI: f64 = std::f64::consts::PI;

/// `ib_r = 0.7 + 0.4*sin(3*time)`.
fn ib_r_at(time: f64) -> f64 {
    0.7 + 0.4 * (3.0 * time).sin()
}

// ---- Category 2 / 3 fixtures ----

#[test]
fn fixture_100_square_comments_only() {
    // `per_frame_1000/1001` are comment placeholders -> empty per-frame program.
    let p = preset("100-square.milk");
    let src = source_of(&p, BlockKind::PerFrame);
    let program = parse(&src).unwrap();
    assert_eq!(program.0.len(), 0, "only comments, no statements");
}

#[test]
fn fixture_101_single_frame_equation() {
    let p = preset("101-per_frame.milk");
    let src = source_of(&p, BlockKind::PerFrame);
    let scope = run(&src, &[("time", PI / 2.0)]);
    assert_close(scope.get("ib_r"), ib_r_at(PI / 2.0), "ib_r @ t=pi/2");
    let scope0 = run(&src, &[("time", 0.0)]);
    assert_close(scope0.get("ib_r"), 0.7, "ib_r @ t=0");
}

#[test]
fn fixture_102_multiple_frame_equations() {
    let p = preset("102-per_frame3.milk");
    let src = source_of(&p, BlockKind::PerFrame);
    let scope = run(&src, &[("time", PI / 2.0)]);
    assert_close(scope.get("ib_r"), ib_r_at(PI / 2.0), "ib_r");
    assert_close(
        scope.get("ib_g"),
        0.7 + 0.4 * (4.0 * PI / 2.0).sin(),
        "ib_g",
    );
    assert_close(
        scope.get("ib_b"),
        0.7 + 0.4 * (5.0 * PI / 2.0).sin(),
        "ib_b",
    );
}

#[test]
fn fixture_103_multiple_equations_on_one_line() {
    let p = preset("103-multiple-eqn.milk");
    let src = source_of(&p, BlockKind::PerFrame);
    let scope = run(&src, &[("time", PI / 2.0)]);
    assert_close(scope.get("ib_r"), ib_r_at(PI / 2.0), "ib_r");
    assert_close(
        scope.get("ib_g"),
        0.7 + 0.4 * (4.0 * PI / 2.0).sin(),
        "ib_g",
    );
    assert_close(
        scope.get("ib_b"),
        0.7 + 0.4 * (5.0 * PI / 2.0).sin(),
        "ib_b",
    );
}

#[test]
fn fixture_104_continued_equation() {
    let p = preset("104-continued-eqn.milk");
    let src = source_of(&p, BlockKind::PerFrame);
    // per_frame_1 + per_frame_2 join to `ib_r=0.7+0.4*sin(3*time);`.
    let scope = run(&src, &[("time", PI / 2.0)]);
    assert_close(scope.get("ib_r"), ib_r_at(PI / 2.0), "ib_r");
}

#[test]
fn fixture_105_per_frame_init() {
    let p = preset("105-per_frame_init.milk");
    // Init runs once: SPEED=10.
    let init_src = source_of(&p, BlockKind::PerFrameInit);
    let pf_src = source_of(&p, BlockKind::PerFrame);

    let mut scope = Scope::new();
    Interpreter::new()
        .eval_program(&parse(&init_src).unwrap(), &mut scope)
        .unwrap();
    // Identifiers are lowercased by the lexer (EEL is case-insensitive).`n    assert_close(scope.get("speed"), 10.0, "SPEED");

    // Frame code reuses SPEED: ib_r=0.7+0.4*sin(time*SPEED).
    scope.bind("time", PI / 20.0); // time*10 = PI/2 -> sin = 1
    Interpreter::new()
        .eval_program(&parse(&pf_src).unwrap(), &mut scope)
        .unwrap();
    assert_close(scope.get("ib_r"), 1.1, "ib_r");
}

#[test]
fn fixture_110_per_pixel() {
    let p = preset("110-per_pixel.milk");
    let pf_src = source_of(&p, BlockKind::PerFrame);
    let pp_src = source_of(&p, BlockKind::PerPixel);

    // per-frame equations (as in 101).
    let scope = run(&pf_src, &[("time", PI / 2.0)]);
    assert_close(scope.get("ib_r"), ib_r_at(PI / 2.0), "ib_r");

    // per_pixel: zoom=0.9615-rad*0.1  (rad is per-vertex input).
    let scope0 = run(&pp_src, &[("rad", 0.0)]);
    assert_close(scope0.get("zoom"), 0.9615, "zoom@rad=0");
    let scope1 = run(&pp_src, &[("rad", 1.0)]);
    assert_close(scope1.get("zoom"), 0.8615, "zoom@rad=1");
    let scope05 = run(&pp_src, &[("rad", 0.5)]);
    assert_close(scope05.get("zoom"), 0.9115, "zoom@rad=0.5");
}

// Snapshot of the parsed AST for the multi-equation fixture, for regression.
#[test]
fn snapshot_102_program_ast() {
    let p = preset("102-per_frame3.milk");
    let src = source_of(&p, BlockKind::PerFrame);
    let program = parse(&src).unwrap();
    insta::assert_debug_snapshot!(program);
}
