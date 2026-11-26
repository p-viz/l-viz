use std::path::{Path, PathBuf};

use l_viz_milk_parser::{Preset, parse};

fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/milkdrop/test-shaders")
        .canonicalize()
        .expect("shaders/milkdrop/test-shaders/ directory should exist at repo root")
}

fn parse_fixture(name: &str) -> Preset {
    let text = std::fs::read_to_string(corpus_dir().join(name))
        .unwrap_or_else(|e| panic!("failed to read fixture {name}: {e}"));
    parse(&text).unwrap_or_else(|e| panic!("failed to parse fixture {name}: {e}"))
}

#[test]
fn snapshot_000_empty() {
    let preset = parse_fixture("000-empty.milk");
    insta::assert_debug_snapshot!(preset);
}

#[test]
fn snapshot_001_line() {
    let preset = parse_fixture("001-line.milk");
    insta::assert_debug_snapshot!(preset);
}
