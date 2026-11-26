//! Fixture-driven WGSL emission tests: parse real `shaders/test-shaders` files,
//! extract NS-EEL2 code, emit a WGSL module with `nseel2-to-wgsl`, and validate
//! it with `naga`.
//!
//! Covers fixtures 100–110 and yields per-fixture WGSL snapshots.

use std::path::{Path, PathBuf};

use l_viz_nseel2_to_wgsl::{Pass, render_module};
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

fn source_of(p: &Preset, kind: BlockKind) -> String {
    join_sources(&p.code_group(kind, 0))
}

/// Build the ordered pass list (init, frame, pixel) present in a preset.
fn passes_of(p: &Preset) -> Vec<Pass> {
    let mut out = Vec::new();
    for (name, kind) in [
        ("init", BlockKind::PerFrameInit),
        ("frame", BlockKind::PerFrame),
        ("pixel", BlockKind::PerPixel),
    ] {
        let src = source_of(p, kind);
        let program = nseel2::parse(&src).unwrap_or_else(|e| panic!("nseel2 parse {name}: {e}"));
        out.push(Pass {
            name: name.to_string(),
            program,
        });
    }
    out
}

fn emit(name: &str) -> String {
    let p = preset(name);
    let passes = passes_of(&p);
    render_module(&passes).unwrap_or_else(|e| panic!("render {name}: {e}"))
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

macro_rules! fixture_test {
    ($fn_name:ident, $file:literal) => {
        #[test]
        fn $fn_name() {
            let wgsl = emit($file);
            naga_validate(&wgsl);
        }
    };
}

fixture_test!(fixture_100_validates, "100-square.milk");
fixture_test!(fixture_101_validates, "101-per_frame.milk");
fixture_test!(fixture_102_validates, "102-per_frame3.milk");
fixture_test!(fixture_103_validates, "103-multiple-eqn.milk");
fixture_test!(fixture_104_validates, "104-continued-eqn.milk");
fixture_test!(fixture_105_validates, "105-per_frame_init.milk");
fixture_test!(fixture_110_validates, "110-per_pixel.milk");

#[test]
fn snapshot_102_wgsl() {
    insta::assert_snapshot!(emit("102-per_frame3.milk"));
}

#[test]
fn snapshot_105_wgsl() {
    insta::assert_snapshot!(emit("105-per_frame_init.milk"));
}

#[test]
fn snapshot_110_wgsl() {
    insta::assert_snapshot!(emit("110-per_pixel.milk"));
}
