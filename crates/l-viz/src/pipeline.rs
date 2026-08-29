//! Full `.milk` -> WGSL pipeline: parse, build the render contract, transpile
//! every NS-EEL2 code block and HLSL shader body, and naga-validate the emitted
//! modules.
//!
//! The pipeline is deliberately tolerant: it produces a per-block [`Report`]
//! rather than failing the whole preset, so callers (the regression gate and the
//! batch CLI) can aggregate pass/fail/diagnostic metrics without aborting on the
//! first unsupported construct.

use hlsl_frontend as hfront;
use hlsl_to_wgsl as hwgsl;
use milk_ir::{PresetIR, from_preset};
use milk_parser::Preset;
use nseel2_to_wgsl::{Pass, render_module};

/// Outcome for a single transpiled code block.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockOutcome {
    /// Stable identifier, e.g. `per_frame`, `wave0.point`, `shape1.frame`, `composite`.
    pub id: String,
    /// The code parses and code-generates.
    pub transpiled: bool,
    /// The generated module passes naga validation (only meaningful when
    /// `transpiled` is true).
    pub validated: bool,
    /// Emitted WGSL (present when `transpiled`).
    pub wgsl: Option<String>,
    /// Human-readable diagnostic when `transpiled` is false (or `None`).
    pub error: Option<String>,
}

/// Full-pipeline report for one preset.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// Structural parse (`.milk` text -> `Preset` -> `PresetIR`).
    pub parse_ok: bool,
    pub parse_error: Option<String>,
    pub blocks: Vec<BlockOutcome>,
}

impl Report {
    /// End-to-end success: parsed, every block transpiled, every emitted module
    /// naga-validated.
    pub fn e2e_ok(&self) -> bool {
        self.parse_ok && self.blocks.iter().all(|b| b.transpiled && b.validated)
    }
}

/// Validate WGSL source with naga.
fn naga_validate(wgsl: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| format!("wgsl parse: {e:?}"))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map(|_| ())
        .map_err(|e| format!("naga validate: {e:?}"))
}

/// Transpile one NS-EEL2 program to WGSL and naga-validate it.
fn nseel_block(id: &str, src: &str) -> BlockOutcome {
    let program = match nseel2::parse(src) {
        Ok(p) => p,
        Err(e) => {
            return BlockOutcome {
                id: id.to_string(),
                transpiled: false,
                validated: false,
                wgsl: None,
                error: Some(format!("nseel2 parse: {e}")),
            };
        }
    };
    let wgsl = match render_module(&[Pass {
        name: id.replace('.', "_"),
        program,
    }]) {
        Ok(w) => w,
        Err(e) => {
            return BlockOutcome {
                id: id.to_string(),
                transpiled: false,
                validated: false,
                wgsl: None,
                error: Some(format!("codegen: {e}")),
            };
        }
    };
    let vres = naga_validate(&wgsl);
    let (validated, verr) = match vres {
        Ok(()) => (true, None),
        Err(e) => (false, Some(e)),
    };
    let wgsl = Some(wgsl);
    BlockOutcome {
        id: id.to_string(),
        transpiled: true,
        validated,
        wgsl,
        error: verr,
    }
}

/// Transpile one HLSL shader body and naga-validate it.
fn hlsl_block(id: &str, body: &str) -> BlockOutcome {
    let program = match hfront::parse(body) {
        Ok(p) => p,
        Err(e) => {
            return BlockOutcome {
                id: id.to_string(),
                transpiled: false,
                validated: false,
                wgsl: None,
                error: Some(format!("hlsl parse: {e}")),
            };
        }
    };
    let wgsl = match hwgsl::render_wgsl(&program) {
        Ok(w) => w,
        Err(e) => {
            return BlockOutcome {
                id: id.to_string(),
                transpiled: false,
                validated: false,
                wgsl: None,
                error: Some(format!("hlsl codegen: {e}")),
            };
        }
    };
    let validated = naga_validate(&wgsl);
    let (validated, verr) = match validated {
        Ok(()) => (true, None),
        Err(e) => (false, Some(e)),
    };
    let wgsl = Some(wgsl);
    BlockOutcome {
        id: id.to_string(),
        transpiled: true,
        validated,
        wgsl,
        error: verr,
    }
}

/// Collect every NS-EEL2 code block from the render contract.
fn nseel_sources(ir: &PresetIR) -> Vec<(String, &str)> {
    let mut out: Vec<(String, &str)> = Vec::new();
    for (id, src) in [
        ("per_frame", &ir.per_frame),
        ("per_frame_init", &ir.per_frame_init),
        ("per_pixel", &ir.per_pixel),
    ] {
        if !src.is_empty() {
            out.push((id.to_string(), src));
        }
    }
    for w in &ir.waves {
        for (label, src) in [
            ("init", &w.code.init),
            ("frame", &w.code.frame),
            ("point", &w.code.point),
        ] {
            if !src.is_empty() {
                out.push((format!("wave{}.{label}", w.index), src));
            }
        }
    }
    for s in &ir.shapes {
        for (label, src) in [
            ("init", &s.code.init),
            ("frame", &s.code.frame),
            ("point", &s.code.point),
        ] {
            if !src.is_empty() {
                out.push((format!("shape{}.{label}", s.index), src));
            }
        }
    }
    out
}

/// Collect every HLSL shader body from the render contract.
fn hlsl_sources(ir: &PresetIR) -> Vec<(String, &str)> {
    let mut out = Vec::new();
    if !ir.shaders.warp.is_empty() {
        out.push(("warp".to_string(), ir.shaders.warp.as_str()));
    }
    if !ir.shaders.composite.is_empty() {
        out.push(("composite".to_string(), ir.shaders.composite.as_str()));
    }
    out
}

/// Run the full pipeline over a `.milk` source string.
pub fn transpile(src: &str) -> Report {
    let preset: Preset = match milk_parser::parse(src) {
        Ok(p) => p,
        Err(e) => {
            return Report {
                parse_ok: false,
                parse_error: Some(e.to_string()),
                blocks: Vec::new(),
            };
        }
    };
    let ir: PresetIR = from_preset(&preset);

    let mut blocks = Vec::new();
    for (id, src) in nseel_sources(&ir) {
        blocks.push(nseel_block(&id, src));
    }
    for (id, body) in hlsl_sources(&ir) {
        blocks.push(hlsl_block(&id, body));
    }

    Report {
        parse_ok: true,
        parse_error: None,
        blocks,
    }
}

/// Convenience: parse a `.milk` file to its render contract.
pub fn parse_preset(src: &str) -> Result<PresetIR, String> {
    let preset: Preset = milk_parser::parse(src).map_err(|e| e.to_string())?;
    Ok(from_preset(&preset))
}
