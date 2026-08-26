//! Bridge between the MilkDrop equation engine and the `nseel2` substrate:
//! tolerant per-equation parsing into [`nseel2::Program`] blocks plus small
//! scope helpers that preserve the previous map-based context semantics.

use nseel2::Program;

use crate::math_expr::rewrite_buffer_expressions;

/// Parse a block of equations into a single program.
///
/// Mirrors the production engine's tolerance: each equation is rewritten
/// (bracket megabuf syntax), line-comment-stripped, and parsed
/// independently — an equation that fails to parse is dropped with a warning
/// instead of poisoning the whole block. Identifiers are lowercased by the
/// nseel2 lexer, matching the engine's case-insensitive variable model.
pub fn parse_program_block(eqs: &[String]) -> Program {
    let mut stmts = Vec::new();
    for eq in eqs {
        let clean = match eq.find("//") {
            Some(pos) => &eq[..pos],
            None => eq,
        };
        let rewritten = rewrite_buffer_expressions(clean);
        if rewritten.trim().is_empty() {
            continue;
        }
        match nseel2::parse(&rewritten) {
            Ok(p) => stmts.extend(p.0),
            Err(e) => {
                tracing::warn!("Failed to parse equation '{clean}': {e}");
            }
        }
    }
    Program(stmts)
}

/// Read a variable with a default when absent (mirrors the old
/// `get_map_f64` / `get_context_f64` helpers: absent → default, present-but-
/// zero → zero).
#[inline]
pub fn scope_get_or(scope: &nseel2::Scope, key: &str, default: f64) -> f64 {
    scope.get_opt(key).unwrap_or(default)
}

/// Remove standard read-only inputs from a persistent child scope so they
/// always shadow-fresh values from the parent (q-vars, audio, timing).
pub fn scrub_readonly_inputs(scope: &mut nseel2::Scope) {
    scope.retain(|k, _| !is_readonly_input(k));
}

fn is_readonly_input(k: &str) -> bool {
    if k.len() > 1
        && k.as_bytes()[0] == b'q'
        && k[1..]
            .parse::<u32>()
            .map(|n| (1..=32).contains(&n))
            .unwrap_or(false)
    {
        return true;
    }
    matches!(
        k,
        "time"
            | "fps"
            | "frame"
            | "progress"
            | "bass"
            | "mid"
            | "treble"
            | "treb"
            | "bass_att"
            | "mid_att"
            | "treble_att"
            | "treb_att"
            | "aspectx"
            | "aspecty"
            | "pixelsx"
            | "pixelsy"
            | "resolution_w"
            | "resolution_h"
            | "meshx"
            | "meshy"
    )
}
