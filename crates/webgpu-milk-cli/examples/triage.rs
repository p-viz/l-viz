//! Ad-hoc triage tool: bucket failing blocks by coarse error reason, per block
//! kind, so we know where to focus transpiler efforts.
//!
//! Run: cargo run -p webgpu-milk-cli --example triage -- [dir]

use std::collections::BTreeMap;
use std::path::PathBuf;

use webgpu_milk::transpile;

fn category(kind: &str, err: &str) -> String {
    if let Some(rest) = err.strip_prefix("nseel2 parse:") {
        let msg = rest.trim();
        if msg.contains("unexpected token") {
            "nseel_parse_unexpected".to_string()
        } else if msg.contains("end of input") {
            "nseel_parse_eof".to_string()
        } else {
            "nseel_parse_other".to_string()
        }
    } else if let Some(rest) = err.strip_prefix("codegen:") {
        let msg = rest.trim();
        if msg.starts_with("unknown function") {
            let fname = msg
                .trim_start_matches("unknown function `")
                .trim_end_matches('`')
                .to_string();
            format!("nseel_unknown_fn:{fname}")
        } else if msg.contains("rand()") {
            "nseel_rand".to_string()
        } else if msg.starts_with("nested assignment") {
            "nseel_nested_assign".to_string()
        } else {
            format!("nseel_codegen_other:{msg}")
        }
    } else if let Some(rest) = err.strip_prefix("hlsl parse:") {
        format!("hlsl_parse:{kind}:{}", rest.trim())
    } else if let Some(rest) = err.strip_prefix("hlsl codegen:") {
        let msg = rest.trim();
        if msg.starts_with("unknown function") {
            let fname = msg
                .trim_start_matches("unknown function `")
                .trim_end_matches('`')
                .to_string();
            format!("hlsl_unknown_fn:{fname}")
        } else if msg.starts_with("unknown variable") {
            let fname = msg
                .trim_start_matches("unknown variable `")
                .trim_end_matches('`')
                .to_string();
            format!("hlsl_unknown_var:{fname}")
        } else if msg.starts_with("unsupported constructor") {
            let fname = msg
                .trim_start_matches("unsupported constructor `")
                .trim_end_matches('`')
                .to_string();
            format!("hlsl_ctor:{fname}")
        } else {
            format!("hlsl_codegen_other:{msg}")
        }
    } else if err.starts_with("wgsl parse:") {
        let msg = err.trim_start_matches("wgsl parse:").to_string();
        let msg = normalize_naga(&msg).to_string();
        format!("naga_wgsl_parse:{msg}")
    } else if err.starts_with("naga validate:") {
        let msg = err.trim_start_matches("naga validate:").to_string();
        // heuristics for common naga errors
        if msg.contains("InvalidBinaryOperandTypes") {
            "naga_type_mismatch_binary".to_string()
        } else if msg.contains("InvalidUnaryOperandType") {
            let m = normalize_naga(&msg).to_string();
            format!("naga_invalid_unary:{m}")
        } else if msg.contains("Type resolution failed") {
            "naga_type_resolution".to_string()
        } else if msg.contains("Unknown") || msg.contains("not found") {
            "naga_unknown".to_string()
        } else if msg.contains("NoFunction") || msg.contains("FunctionTakes") {
            "naga_no_function".to_string()
        } else if msg.contains("InvalidFunctionArgument") {
            "naga_bad_arg".to_string()
        } else {
            "naga_validate_other".to_string()
        }
    } else if err.starts_with("wgsl error") || err.starts_with("naga") {
        "naga_other".to_string()
    } else {
        "uncategorized".to_string()
    }
}

/// Reduce a naga diagnostic to a compact, repeating category key.
fn normalize_naga(msg: &str) -> String {
    if msg.contains("reserved keyword") {
        "reserved_keyword".to_string()
    } else if msg.contains("overflowed") {
        "overflow".to_string()
    } else if msg.contains("invalid left-hand side") || msg.contains("cannot assign") {
        "assign_to_immutable".to_string()
    } else if msg.contains("unknown") || msg.contains("Definition of") {
        "unknown_item".to_string()
    } else if msg.contains("too few") || msg.contains("wrong number") {
        "arity".to_string()
    } else if msg.contains("invalid") && msg.contains("operand") {
        "invalid_operand".to_string()
    } else {
        "other".to_string()
    }
}

fn main() {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "shaders/full-shader-suite".to_string());
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "milk"))
        .collect();
    files.sort();

    // kind -> category -> count
    let mut by_kind: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    // kind -> example file
    let mut example: BTreeMap<String, (String, String)> = BTreeMap::new();

    for file in &files {
        let text = std::fs::read_to_string(file).unwrap_or_default();
        let report = transpile(&text);
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        for b in &report.blocks {
            if b.transpiled && b.validated {
                continue;
            }
            let kind = b.id.split('.').next().unwrap_or(&b.id).to_string();
            let err = b.error.as_deref().unwrap_or("(no error field)").to_string();
            let cat = category(&kind, &err);
            *by_kind
                .entry(kind.clone())
                .or_default()
                .entry(cat.clone())
                .or_insert(0) += 1;
            example.entry(kind).or_insert((name.clone(), err));
        }
    }

    for (kind, cats) in &by_kind {
        println!("== {kind} ==");
        let total: usize = cats.values().sum();
        println!("  total {total}");
        let mut sorted: Vec<_> = cats.iter().collect();
        sorted.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
        for (cat, n) in sorted {
            println!("    {n:>5}  {cat}");
        }
        if let Some((f, e)) = example.get(kind) {
            println!("    example: {f} -> {e}");
        }
    }
}
