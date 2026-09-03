//! Census: run the geometry facade over the pack and tally the fallback-only
//! flip gates (structure_static / custom_covered / fshader gating). The §8.2
//! policy decision needs the dual-path population count.
//!
//! Usage: cargo run --release -p l-viz --example flip_census -- <milkdrop-dir>

use std::collections::HashMap;

fn main() {
    let dir = std::env::args()
        .nth(1)
        .expect("usage: flip_census <milkdrop-dir>");
    let mut total = 0usize;
    let mut structure_mutating = 0usize;
    let mut fshader_gated = 0usize;
    let mut uncovered = 0usize;
    let mut no_geometry = 0usize;
    let mut samples: Vec<String> = Vec::new();
    let mut uncovered_samples: Vec<String> = Vec::new();

    for entry in std::fs::read_dir(&dir).expect("read dir") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("milk") {
            continue;
        }
        total += 1;
        let bytes = std::fs::read(&path).unwrap();
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let Ok(preset) = milk_parser::parse(&text) else {
            continue;
        };
        let params: HashMap<String, f32> = preset
            .params
            .iter()
            .filter_map(|p| p.value.parse::<f32>().ok().map(|v| (p.key.clone(), v)))
            .collect();

        let mut shape_programs: [Option<String>; 4] = [None, None, None, None];
        let ir = milk_ir::from_preset(&preset);
        let mut shape_programs: [Option<String>; 4] = [None, None, None, None];
        for s in &ir.shapes {
            if !s.code.frame.is_empty() {
                shape_programs[(s.index as usize).min(3)] = Some(s.code.frame.clone());
            }
        }
        let mut wave_programs: [Option<l_viz::WavePrograms>; 4] = Default::default();
        for w in &ir.waves {
            if !w.code.frame.is_empty() || !w.code.point.is_empty() {
                wave_programs[(w.index as usize).min(3)] = Some(l_viz::WavePrograms {
                    per_frame: w.code.frame.clone(),
                    per_point: w.code.point.clone(),
                });
            }
        }

        let mut structure_static =
            match l_viz::render_milkdrop_geometry_wgsl(&shape_programs, &wave_programs, &params) {
                Ok(info) if !info.wgsl.is_empty() => {
                    if !info.custom_generators_covered {
                        uncovered += 1;
                        if uncovered_samples.len() < 4 {
                            uncovered_samples
                                .push(path.file_name().unwrap().to_string_lossy().into_owned());
                        }
                    }
                    info.structure_static && info.custom_generators_covered
                }
                _ => {
                    no_geometry += 1;
                    continue;
                }
            };
        if structure_static
            && !ir.per_frame.is_empty()
            && l_viz::program_assigns_any(&ir.per_frame, &["fshader"])
        {
            structure_static = false;
            fshader_gated += 1;
        }
        if !structure_static && samples.len() < 8 {
            samples.push(path.file_name().unwrap().to_string_lossy().into_owned());
        }
        if !structure_static {
            structure_mutating += 1;
        }
    }

    println!("total: {total}");
    println!("dual_path (structure_mutating incl fshader-gated): {structure_mutating}");
    println!("  fshader_gated: {fshader_gated}");
    println!("uncovered_slots: {uncovered}");
    println!("geometry_wgsl_empty_or_failed: {no_geometry}");
    println!("flip-capable: {}", total - structure_mutating - no_geometry);
    for s in &samples {
        println!("  mutating sample: {s}");
    }
    for s in &uncovered_samples {
        println!("  uncovered sample: {s}");
    }
}
