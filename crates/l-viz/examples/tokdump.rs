//! Scratch probe: lex the preprocessed shader and dump tokens around an offset.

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
        let toks = match hlsl_frontend::token::lex(&text) {
            Ok(t) => t,
            Err(e) => {
                println!("{name}: LEX ERR {e:?}");
                continue;
            }
        };
        println!("=== {name} ===");
        for t in &toks {
            let p = t.pos;
            if p < at.saturating_sub(60) || p > at + 60 {
                continue;
            }
            println!("{:5}: {:?}", p, t.kind);
        }
    }
}
