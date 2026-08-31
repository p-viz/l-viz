//! Scratch probe: dump the exact (preprocessed) shader text hlsl_frontend's
//! parser receives for a preset, marking a byte offset.

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let preset = &args[1];
    let at: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let src = std::fs::read_to_string(preset).expect("read preset");
    let ir = l_viz::parse_preset(&src).expect("parse preset");
    for (name, raw) in [
        ("warp", &ir.shaders.warp),
        ("composite", &ir.shaders.composite),
    ] {
        let text = hlsl_frontend::preprocess(raw);
        println!(
            "=== {name} (raw {}, preprocessed {}) ===",
            raw.len(),
            text.len()
        );
        if at < text.len() {
            let ls = text[..at].rfind('\n').map(|p| p + 1).unwrap_or(0);
            let le = text[at..].find('\n').map(|p| at + p).unwrap_or(text.len());
            println!("LINE: {}", &text[ls..le]);
            println!("MARK: {}^{}", &text[ls..at], &text[at..le.min(at + 24)]);
        } else {
            println!("(offset beyond preprocessed text)");
        }
    }
}
// token dump helper appended via build? no — see below
