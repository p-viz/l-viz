//! Bridge between the MilkDrop equation engine and the `nseel2` substrate:
//! tolerant per-equation parsing into [`nseel2::Program`] blocks plus small
//! scope helpers that preserve the previous map-based context semantics.

use nseel2::Program;

use crate::math_expr::rewrite_buffer_expressions;

/// Parse a block of equations into a single program.
///
/// The equations are joined FIRST and split at top-level statement depth —
/// exactly like the GPU emitter's `parse_block_tolerant` — so multi-line
/// `loop(`/`if(` bodies belong to their headers (MilkDrop2/projectM join
/// preset code the same way). Parsing line-by-line instead silently dropped
/// every unclosed header/closer while running bodies once, which deadened
/// whole beat-detector families (e.g. MilkDrop2077.0009) on the CPU path
/// while the GPU ran them for real.
///
/// Fault tolerance is preserved: each top-level fragment parses
/// independently, so one malformed equation is dropped with a warning
/// instead of poisoning the block. Identifiers are lowercased by the
/// nseel2 lexer, matching the engine's case-insensitive variable model.
pub fn parse_program_block(eqs: &[String]) -> Program {
    let mut cleaned = Vec::with_capacity(eqs.len());
    for eq in eqs {
        let clean = match eq.find("//") {
            Some(pos) => &eq[..pos],
            None => eq,
        };
        cleaned.push(clean);
    }
    let rewritten = rewrite_buffer_expressions(&cleaned.join("\n"));
    if rewritten.trim().is_empty() {
        return Program(Vec::new());
    }
    let (program, warnings) = nseel2::parse_block_tolerant(&rewritten);
    for w in warnings {
        tracing::warn!("parse_program_block dropped equation: {w}");
    }
    program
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_parse_keeps_multiline_loop_nests() {
        // Multi-line loop/if bodies belong to their headers (MilkDrop2
        // joins preset code the same way). Line-by-line parsing silently
        // dropped every unclosed header/closer while running bodies once,
        // deadening beat-detector families like MilkDrop2077.0009 on CPU.
        let eqs = vec![
            "n = 0;".to_string(),
            "loop (3,".to_string(),
            "  gmegabuf(n) = n;".to_string(),
            "  n = n + 1;".to_string(),
            ");".to_string(),
            "total = n;".to_string(),
        ];
        let prog = parse_program_block(&eqs);
        let mut scope = nseel2::Scope::new();
        let mut interp = nseel2::Interpreter::new();
        let errs = interp.eval_program_tolerant(&prog, &mut scope);
        assert!(errs.is_empty(), "unexpected eval errors: {errs:?}");
        assert_eq!(scope.get("n"), 3.0);
        assert_eq!(scope.get("total"), 3.0);
        assert_eq!(interp.gmegabuf().read(2), 2.0);
    }

    #[test]
    fn join_parse_still_drops_bad_equations() {
        // Per-equation fault tolerance survives joining: single-line
        // equations isolate failures as before.
        let eqs = vec![
            "x = 1.0;".to_string(),
            "y = ???;".to_string(),
            "z = 2.0;".to_string(),
        ];
        let prog = parse_program_block(&eqs);
        let mut scope = nseel2::Scope::new();
        let mut interp = nseel2::Interpreter::new();
        let errs = interp.eval_program_tolerant(&prog, &mut scope);
        assert!(errs.is_empty(), "unexpected eval errors: {errs:?}");
        assert_eq!(scope.get("x"), 1.0);
        assert_eq!(scope.get("z"), 2.0);
    }

    #[test]
    fn join_parse_joins_trailing_continuation_equations() {
        // Multi-line continuation equations split across per_frame_N lines
        // (such as bass_tick, treb_tick, mid_tick in $$$ Royal - Mashup (275) and benneton sweater).
        let eqs = vec![
            "bass_att = 2.5;".to_string(),
            "bass_tick = 1.0;".to_string(),
            "bass_tick = above(bass_att,bass_tick)*2 + (1-above(bass_att,bass_tick))*".to_string(),
            "((bass_tick-1.3)*0.96+1.3);".to_string(),
            "treb_att = 1.5;".to_string(),
            "treb_tick = 1.0;".to_string(),
            "treb_tick = above(treb_att,treb_tick)*2 + (1-above(treb_att,treb_tick))*".to_string(),
            "((treb_tick-1.3)*0.96+1.3);".to_string(),
            "mid_att = 0.5;".to_string(),
            "mid_tick = 1.0;".to_string(),
            "mid_tick = above(mid_att,mid_tick)*2 + (1-above(mid_att,mid_tick))*".to_string(),
            "((mid_tick-1.3)*0.96+1.3);".to_string(),
        ];
        let prog = parse_program_block(&eqs);
        assert_eq!(prog.0.len(), 9, "should parse into 9 statements: {prog:?}");
        let mut scope = nseel2::Scope::new();
        let mut interp = nseel2::Interpreter::new();
        let errs = interp.eval_program_tolerant(&prog, &mut scope);
        assert!(errs.is_empty(), "unexpected eval errors: {errs:?}");
        // bass_att (2.5) > bass_tick (1.0), so above = 1, bass_tick = 1*2 + 0 = 2.0
        assert_eq!(scope.get("bass_tick"), 2.0);
        // treb_att (1.5) > treb_tick (1.0), so above = 1, treb_tick = 1*2 + 0 = 2.0
        assert_eq!(scope.get("treb_tick"), 2.0);
        // mid_att (0.5) < mid_tick (1.0), so above = 0, mid_tick = 0 + 1 * ((1.0-1.3)*0.96+1.3) = 1.012
        assert!((scope.get("mid_tick") - 1.012).abs() < 1e-6);
    }
}
