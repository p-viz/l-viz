//! Parser for the MilkDrop `.milk` preset text format -> structured IR.
//!
//! This stage is purely structural: it splits a `.milk` file into section
//! headers and `key=value` parameter lines, preserving verbatim values. It holds
//! **no** NS-EEL2 or HLSL semantics — later crates interpret the values.
//!
//! Grammar handled here (a strict superset of what the fixtures use):
//!
//! ```text
//!   [section]          section header        e.g. [preset00]
//!   // comment         comment line          (skipped as a parameter)
//!   key=value          parameter             split at the FIRST '='
//! ```
//!
//! Keys are matched case-insensitively (fixtures mix `nWaveMode` and `nWaveMode`
//! spelling), while the raw key casing is preserved in the IR. Value text is kept
//! verbatim (including stray trailing `;`), since value normalization belongs to
//! the NS-EEL2 / codegen stages.

mod blocks;

pub use blocks::{BlockKind, CodeBlock, join_sources};

/// A single nonblank, non-comment line of a preset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Param {
    /// Parameter key exactly as written (e.g. `wave_r`, `nWaveMode`).
    pub key: String,
    /// Parameter value exactly as written after the first `=`.
    pub value: String,
    /// 1-based source line number.
    pub line: usize,
}

/// A parsed `.milk` preset.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Preset {
    /// Section name from the `[preset...]` header, if any.
    pub name: Option<String>,
    /// Parameters in file order.
    pub params: Vec<Param>,
}

impl Preset {
    /// Case-insensitive lookup of a parameter's verbatim value.
    pub fn get(&self, key: &str) -> Option<&str> {
        let needle = key.to_ascii_lowercase();
        self.params
            .iter()
            .find(|p| p.key.to_ascii_lowercase() == needle)
            .map(|p| p.value.as_str())
    }

    /// Iterator over `(key, value)` pairs in file order.
    pub fn params(&self) -> impl Iterator<Item = (&str, &str)> {
        self.params
            .iter()
            .map(|p| (p.key.as_str(), p.value.as_str()))
    }
}

/// Errors produced while parsing a preset.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum Error {
    /// A line was neither a header, a comment, nor a `key=value` pair.
    #[error("line {line}: malformed line (expected `key=value`): {text:?}")]
    MalformedLine { line: usize, text: String },
}

/// Parse a MilkDrop `.milk` preset from its raw text.
///
/// Returns only the first structural error encountered; every previous line has
/// been processed.
pub fn parse(src: &str) -> Result<Preset, Error> {
    let mut preset = Preset::default();

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();

        if line.is_empty() {
            continue;
        }

        // Section header, e.g. `[preset00]`.
        if line.starts_with('[') {
            let name = line.trim_start_matches('[').trim_end_matches(']').trim();
            if !name.is_empty() {
                preset.name = Some(name.to_string());
            }
            continue;
        }

        // Standalone comment line.
        if line.starts_with("//") || line.starts_with('#') || line.starts_with(';') {
            continue;
        }

        // `key = value` pair.
        if let Some(eq) = line.find('=') {
            let key = line[..eq].trim();
            let value = line[eq + 1..].trim();
            if !key.is_empty() {
                preset.params.push(Param {
                    key: key.to_string(),
                    value: value.to_string(),
                    line: line_no,
                });
            }
            continue;
        }

        // Stray parameter line without `=` (e.g. `per_frame_8 `)
        preset.params.push(Param {
            key: line.to_string(),
            value: String::new(),
            line: line_no,
        });
    }

    Ok(preset)
}
