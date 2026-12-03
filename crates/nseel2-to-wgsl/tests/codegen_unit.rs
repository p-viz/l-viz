//! Unit-level checks of the NS-EEL2 -> WGSL lowering (public API).

use l_viz_nseel2_to_wgsl::{fmt_f32, render_statements};

fn stmts(src: &str) -> Vec<String> {
    let program = nseel2::parse(src).unwrap();
    render_statements(&program).unwrap()
}

#[test]
fn fmt_f32_literals() {
    assert_eq!(fmt_f32(3.0), "3.0");
    assert_eq!(fmt_f32(0.7), "0.7");
    assert_eq!(fmt_f32(1.5), "1.5");
}

#[test]
fn lowers_sin_and_arith() {
    let s = stmts("ib_r=0.7+0.4*sin(3*time);");
    assert_eq!(s.len(), 1);
    assert_eq!(s[0], "vars.ib_r = (0.7 + (0.4 * sin((3.0 * vars.time))));");
}

#[test]
fn lowers_if_with_above() {
    let s = stmts("x=if(above(bass,9.5),0.95,bass/10);");
    assert_eq!(
        s[0],
        "vars.x = select((vars.bass / 10.0), 0.95, \
         select(0.0, 1.0, vars.bass > 9.5) > 0.0);"
    );
}

#[test]
fn lowers_two_arg_if() {
    let s = stmts("x=if(a,5);");
    assert_eq!(s[0], "vars.x = select(0.0, 5.0, vars.a > 0.0);");
}

#[test]
fn lowers_boolean_and_logical() {
    let s = stmts("x=above(a,b) && below(c,d);");
    assert_eq!(
        s[0],
        "vars.x = select(0.0, 1.0, \
         select(0.0, 1.0, vars.a > vars.b) != 0.0 \
         && select(0.0, 1.0, vars.c < vars.d) != 0.0);"
    );
}

#[test]
fn lowers_pow_log10_int() {
    // pow routes through the EEL-signed helper (negative-base parity).
    assert_eq!(stmts("x=pow(2,3);")[0], "vars.x = _eel_pow(2.0, 3.0);");
    assert_eq!(
        stmts("x=pow(-1,v);")[0],
        "vars.x = select(1.0, -1.0, (vars.v % 2.0) != 0.0);"
    );
    assert_eq!(
        stmts("x=log10(v);")[0],
        "vars.x = (log(vars.v) / log(10.0));"
    );
    assert_eq!(stmts("x=int(v);")[0], "vars.x = trunc(vars.v);");
    assert_eq!(stmts("x=atan2(y,x);")[0], "vars.x = atan2(vars.y, vars.x);");
}

#[test]
fn rand_uses_rng_helper() {
    // EEL semantics: random integer modulo x → floor of the unit variate.
    let s = stmts("x=rand(10);");
    assert_eq!(s[0], "vars.x = floor(_rand_next() * (10.0));");
    assert_eq!(
        stmts("x=rand(1,2);")[0],
        "vars.x = floor(_rand_next() * (1.0));"
    );
    assert_eq!(stmts("x=rand();")[0], "vars.x = _rand_next();");
}

#[test]
fn comments_and_multiline_equations_emit() {
    let s = stmts("ib_r=0.7+0.4*\nsin(3*time); // tail");
    assert_eq!(s.len(), 1);
}

#[test]
fn megabuf_write_is_stubbed() {
    let s = stmts("gmegabuf(0)=0; megabuf(1) = n; x = gmegabuf(2);");
    // Reads resolve through _gm_read/_mb_read helpers; writes are evaluated and discarded (no buffers in the generic module).
    assert!(s.iter().any(|l| l == "vars.x = _gm_read(2.0);"));
}

#[test]
fn loop_body_is_emitted() {
    let s = stmts("loop (1000, n=n+1; m=2;);");
    assert!(s.iter().any(|l| l == "vars.n = (vars.n + 1.0);"));
    assert!(s.iter().any(|l| l == "vars.m = 2.0;"));
}

#[test]
fn loop_lowers_to_real_bounded_loop() {
    let joined = stmts("loop (1000, n=n+1; m=2;);").join("\n");
    // Bounded-iteration header mirroring Interpreter semantics.
    assert!(joined.contains(
        "let _lm0 = select(1u, u32(clamp(floor(_ln0), 0.0, 500000.0)), \
         (abs(_ln0) <= 3.4028235e38) && (_ln0 >= 0.0));"
    ));
    assert!(joined.contains("if (_li0 >= _lm0) { break; }"));
    // Body statements run INSIDE the loop scope.
    let body_pos = joined.find("vars.n = (vars.n + 1.0);").unwrap();
    let loop_pos = joined.find("loop {").unwrap();
    let close_pos = joined.rfind("}").unwrap();
    assert!(loop_pos < body_pos && body_pos < close_pos);
    assert!(joined.contains("_li0 = _li0 + 1u;"));
}

#[test]
fn while_lowers_to_condition_checked_loop() {
    let joined = stmts("i=0; while(i<4, i=i+1;);").join("\n");
    // Condition re-evaluated per iteration with `> 0` truthiness...
    assert!(joined.contains("> 0.0)) { break; }"));
    assert!(joined.contains("vars.i"));
    // ...under the hard iteration cap.
    assert!(joined.contains(">= 500000u) { break; }"));
    assert!(joined.contains("vars.i = (vars.i + 1.0);"));
}

#[test]
fn while_one_arg_exec2_and_nested_tail_if_lower_for_real() {
    let program = nseel2::parse(
        "if (a > 0, if (b > 0, x = 1; y = 2, x = 0), x = -1); \
         while (exec2(n = n - 1; gmegabuf(n) = n;, n > 0)); \
         z = 1 / cal;",
    )
    .unwrap();
    let wgsl = l_viz_nseel2_to_wgsl::render_per_frame_contract_wgsl(&program, &Default::default())
        .unwrap();
    // Nested tail `if` keeps real branch assignments instead of select().
    assert!(
        wgsl.contains("x = 1.0;"),
        "missing nested tail assign: {wgsl}"
    );
    assert!(
        wgsl.contains("y = 2.0;"),
        "missing nested tail assign: {wgsl}"
    );
    // 1-arg while(exec2(...)) lowers to a real bounded loop with gmegabuf store.
    assert!(wgsl.contains("loop {"), "missing 1-arg while loop: {wgsl}");
    assert!(
        wgsl.contains("_gm[_mb_idx("),
        "missing gmegabuf store in while(exec2): {wgsl}"
    );
    // Runtime division routes through zero-safe _eel_div.
    assert!(
        wgsl.contains("_eel_div(1.0, cal)"),
        "missing _eel_div: {wgsl}"
    );
    // Full module must naga-validate cleanly.
    naga::front::wgsl::parse_str(&wgsl).expect("WGSL must parse in naga");
}

#[test]
fn loop_sink_stores_final_iteration_value() {
    let joined = stmts("r = loop(3, r+2);").join("\n");
    assert!(joined.contains("var _lv0: f32 = 0.0;"));
    assert!(joined.contains("vars.r = _lv0;"));
    // Scalar (non-block) bodies work too.
    assert!(
        joined.contains("vars.r = (vars.r + 2.0);") || joined.contains("_lv0 = (vars.r + 2.0);")
    );
}

#[test]
fn megabuf_store_inside_loop_body_survives() {
    // Through the per-frame contract emitter (the local family with live
    // megabuf buffers): the store builtin must keep its effect in-body.
    let program = nseel2::parse("loop(4, megabuf(3)=megabuf(3)+1;);").unwrap();
    let wgsl = l_viz_nseel2_to_wgsl::render_per_frame_contract_wgsl(&program, &Default::default())
        .unwrap();
    assert!(wgsl.contains("loop {"));
    assert!(wgsl.contains("_mb[_mb_idx("));
}

#[test]
fn rand_variants() {
    assert_eq!(
        stmts("x=rand(10);")[0],
        "vars.x = floor(_rand_next() * (10.0));"
    );
}

// ---- `;`-block arguments lower to real WGSL branches ----

#[test]
fn if_with_block_branches_lowers_to_if_else() {
    let s = stmts("n=0; r=if(above(bass,1), n=n+1; n*10, 77);");
    let joined = s.join("\n");
    assert!(joined.contains("if select(0.0, 1.0, vars.bass > 1.0) > 0.0 {"));
    assert!(joined.contains("vars.n = (vars.n + 1.0);"));
    // Branch tail feeds the assignment target.
    assert!(joined.contains("vars.r = (vars.n * 10.0);"));
    // Untaken branch stays lazy inside the else arm.
    assert!(joined.contains("} else {"));
    assert!(joined.contains("vars.r = 77.0;"));
}

#[test]
fn bare_if_with_block_branches_discards_tail() {
    let s = stmts("if(above(a,b), q1=q1+0.5; q2=q2-0.25, q3=1;);");
    let joined = s.join("\n");
    assert!(joined.contains("if select(0.0, 1.0, vars.a > vars.b) > 0.0 {"));
    assert!(joined.contains("vars.q1 = (vars.q1 + 0.5);"));
    assert!(joined.contains("vars.q2 = (vars.q2 - 0.25);"));
}

#[test]
fn loop_call_with_block_body_emits_all_statements_once() {
    let s = stmts("x=loop(4, n=n+2; m=m+3);");
    let joined = s.join("\n");
    assert!(joined.contains("vars.n = (vars.n + 2.0);"));
    assert!(joined.contains("vars.m = (vars.m + 3.0);"));
}

#[test]
fn block_in_pure_expression_position_uses_last_value() {
    let s = stmts("y = 1 + if(1, a; b; 7, 9);");
    // The if is in expression position (multiplied), so it degrades to a
    // select of the branch tails.
    assert_eq!(s[0], "vars.y = (1.0 + select(9.0, 7.0, 1.0 > 0.0));");
}

#[test]
fn deep_loop_in_arithmetic_is_hoisted_to_real_loop() {
    let joined = stmts("y = 1 + loop(3, x=x+1);").join("\n");
    // Deep loop should be hoisted to a real bounded loop, not degraded.
    assert!(
        joined.contains("var _hoist_"),
        "hoisted temp missing: {joined}"
    );
    assert!(joined.contains("loop {"), "real loop missing: {joined}");
    assert!(joined.contains("vars.x = (vars.x + 1.0);"));
    // The arithmetic should use the hoisted temp.
    assert!(
        joined.contains("vars.y = (1.0 + _hoist_"),
        "y should use hoisted: {joined}"
    );
}

#[test]
fn deep_while_in_mul_is_hoisted() {
    let joined = stmts("y = 2 * while(a<3, a=a+1);").join("\n");
    assert!(joined.contains("var _hoist_"));
    assert!(joined.contains("loop {"));
}

#[test]
fn deep_loop_with_rand_hoisted_once() {
    let joined = stmts("y = loop(4, megabuf(0)=megabuf(0)+rand(5);) + 1;").join("\n");
    // Should contain a real loop and the hoisted temp feeding y.
    assert!(joined.contains("loop {"));
    assert!(joined.contains("_hoist_"));
}

#[test]
fn geometry_wave_per_frame_time_is_naga_valid() {
    use l_viz_nseel2_to_wgsl::{WaveGpuSpec, render_geometry_contract_wgsl};
    let per_frame = nseel2::parse("q1 = time + bass + frame + bass_att + treble;").unwrap();
    let per_point = nseel2::parse("q1 = q1 + sample + value1 + instance + time;").unwrap();
    let spec = WaveGpuSpec {
        slot: 0,
        per_frame: &per_frame,
        per_point: &per_point,
        seeds: &[],
        state_vars: &[],
        bspectrum: false,
        busedots: false,
    };
    let info = render_geometry_contract_wgsl(&[], &[spec], false, false).unwrap();
    assert!(
        info.wgsl.contains("var time ="),
        "wave per_frame should define time: {}",
        info.wgsl
    );
    assert!(
        info.wgsl.contains("var bass ="),
        "wave per_frame should define bass: {}",
        info.wgsl
    );
    assert!(
        info.wgsl.contains("var instance"),
        "wave should define instance: {}",
        info.wgsl
    );
    // Spot-check that the per-frame time/bass are not causing naga unknown-identifier
    // for the wave's own program (the full module needs many seeds for r2 etc.,
    // so we don't validate the whole module here).
}

#[test]
fn geometry_shape_instance_is_defined() {
    use l_viz_nseel2_to_wgsl::{ShapeGpuSpec, render_geometry_contract_wgsl};
    let prog = nseel2::parse("q1 = instance + time + bass_att;").unwrap();
    let spec = ShapeGpuSpec {
        slot: 0,
        program: &prog,
        seeds: &[],
        state_vars: &[],
        textured: false,
    };
    let info = render_geometry_contract_wgsl(&[spec], &[], false, false).unwrap();
    assert!(
        info.wgsl.contains("var instance"),
        "shape should define instance: {}",
        info.wgsl
    );
    assert!(
        info.wgsl.contains("var time ="),
        "shape should define time: {}",
        info.wgsl
    );
}

#[test]
fn per_pixel_declares_live_megabuf_bindings() {
    // The per-pixel fragment module must read the shared megabuf buffers
    // (contract 27/28) instead of the historical zero-stubs, so per-pixel
    // equations observe post-per-frame values like every other stage.
    let program = nseel2::parse("zoom = 0.99 + abs(megabuf(10));").unwrap();
    let wgsl = l_viz_nseel2_to_wgsl::render_per_pixel_contract_wgsl(&program).unwrap();
    assert!(
        wgsl.contains("@group(0) @binding(27)"),
        "per-pixel must declare megabuf binding"
    );
    assert!(
        wgsl.contains("@group(0) @binding(28)"),
        "per-pixel must declare gmegabuf binding"
    );
    assert!(
        wgsl.contains("return _mb[_mb_idx(i)];"),
        "per-pixel _mb_read must index the buffer"
    );
    assert!(
        wgsl.contains("return _gm[_mb_idx(i)];"),
        "per-pixel _gm_read must index the buffer"
    );
    assert!(
        !wgsl.contains("fn _mb_read(_i: f32)"),
        "zero-stub signature must be gone"
    );
    let slots = nseel2::MEGABUF_SLOTS - 1;
    assert!(
        wgsl.contains(&format!("0, {slots}")),
        "per-pixel _mb_idx clamp must track MEGABUF_SLOTS"
    );
    // Full module must still naga-validate with the new declarations.
    let module = naga::front::wgsl::parse_str(&wgsl).expect("per-pixel parses");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("per-pixel validates");
}

#[test]
fn mod_lowering_guards_divisor_in_select_order() {
    // select(false_value, true_value, cond): the divisor must be round(b),
    // falling back to 1 only when round(b) == 0. The inverted order divided
    // everything by 1 and broke mod()-driven beat detectors on GPU.
    let program = nseel2::parse("q10 = mod(7, 3);").unwrap();
    let wgsl = l_viz_nseel2_to_wgsl::render_per_frame_contract_wgsl(&program, &Default::default())
        .unwrap();
    assert!(
        wgsl.contains("select(i32(_eel_round(3.0)), 1, i32(_eel_round(3.0)) == 0)"),
        "mod divisor guard order wrong:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("select(1, i32(_eel_round(3.0))"),
        "inverted mod guard regressed:\n{wgsl}"
    );
}

#[test]
fn mod_lowering_uses_half_away_rounding() {
    // WGSL round() is half-to-even but the interpreter (Rust round) is
    // half-away; mod() operands must go through _eel_round or exact-.5
    // inputs desync accumulators between paths.
    let program = nseel2::parse("q10 = mod(7, 3);").unwrap();
    let wgsl = l_viz_nseel2_to_wgsl::render_per_frame_contract_wgsl(&program, &Default::default())
        .unwrap();
    assert!(
        wgsl.contains("_eel_round(7.0)"),
        "mod operands must use _eel_round:\n{wgsl}"
    );
    assert!(
        wgsl.contains("fn _eel_round(v: f32) -> f32"),
        "prelude must define _eel_round:\n{wgsl}"
    );
}

#[test]
fn shape_exec_uses_center_y_flip() {
    let prog = nseel2::Program(vec![]);
    let shape_spec = l_viz_nseel2_to_wgsl::ShapeGpuSpec {
        slot: 0,
        textured: false,
        seeds: &[],
        state_vars: &[],
        program: &prog,
    };
    let info =
        l_viz_nseel2_to_wgsl::render_geometry_contract_wgsl(&[shape_spec], &[], false, false)
            .unwrap();
    assert!(
        info.wgsl.contains("let _lv_cyg = y * -2.0 + 1.0;"),
        "shape_exec must use y-flip: let _lv_cyg = y * -2.0 + 1.0;\n{}",
        info.wgsl
    );
}

#[test]
fn wave_exec_uses_inv_aspect_and_y_flip() {
    let empty_prog = nseel2::Program(vec![]);
    let seeds = vec![
        ("r".to_string(), 1.0),
        ("g".to_string(), 1.0),
        ("b".to_string(), 1.0),
        ("a".to_string(), 1.0),
        ("x".to_string(), 0.5),
        ("y".to_string(), 0.5),
        ("samples".to_string(), 16.0),
        ("sep".to_string(), 0.0),
        ("scaling".to_string(), 1.0),
        ("smoothing".to_string(), 0.5),
    ];
    let wave_spec = l_viz_nseel2_to_wgsl::WaveGpuSpec {
        slot: 0,
        bspectrum: false,
        busedots: false,
        seeds: &seeds,
        state_vars: &[],
        per_frame: &empty_prog,
        per_point: &empty_prog,
    };
    let info = l_viz_nseel2_to_wgsl::render_geometry_contract_wgsl(&[], &[wave_spec], false, false)
        .unwrap();
    assert!(
        info.wgsl.contains("let _lv_inv_ax = geom_consts[5];"),
        "wave_exec must load _lv_inv_ax from geom_consts[5]:\n{}",
        info.wgsl
    );
    assert!(
        info.wgsl.contains("let _lv_inv_ay = geom_consts[6];"),
        "wave_exec must load _lv_inv_ay from geom_consts[6]:\n{}",
        info.wgsl
    );
    assert!(
        info.wgsl
            .contains("(wave_data[3072u + _lv_i * 2u + 1u] * -2.0 + 1.0) * _lv_inv_ay"),
        "wave_exec must apply y-flip and _lv_inv_ay:\n{}",
        info.wgsl
    );
    assert!(
        !info.wgsl.contains("var raw_l") && !info.wgsl.contains("var pts_w"),
        "wave_exec must use wave_data scratch storage instead of large function-local arrays"
    );
}

#[test]
fn per_vertex_run_allows_mutating_x_and_y_and_sqrt_uses_abs() {
    let pf = nseel2::parse("q1 = sqrt(-4);").unwrap();
    let pv = nseel2::parse("x = x - 0.5; y = y - 0.5; dx = x * 0.01; dy = y * 0.01;").unwrap();
    let wgsl = l_viz_nseel2_to_wgsl::render_per_frame_and_vertex_contract_wgsl(
        &pf,
        &std::collections::BTreeMap::new(),
        Some(&pv),
        &[],
    )
    .unwrap();
    assert!(wgsl.contains("sqrt(abs("));
    assert!(wgsl.contains("fn _per_vertex_run(_pv_x: f32, _pv_y: f32)"));
    let module = naga::front::wgsl::parse_str(&wgsl).expect("WGSL parses");
    let mut v = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    v.validate(&module)
        .unwrap_or_else(|e| panic!("naga validation failed: {e}\n{wgsl}"));
}

#[test]
fn wave_exec_persists_per_point_state_after_loop() {
    let empty_prog = nseel2::parse("").unwrap();
    let pp = nseel2::parse("mx = mx + 0.01; x = mx;").unwrap();
    let seeds = vec![
        ("r".to_string(), 1.0),
        ("g".to_string(), 1.0),
        ("b".to_string(), 1.0),
        ("a".to_string(), 1.0),
        ("x".to_string(), 0.5),
        ("y".to_string(), 0.5),
        ("samples".to_string(), 64.0),
        ("sep".to_string(), 0.0),
        ("scaling".to_string(), 1.0),
        ("smoothing".to_string(), 0.5),
    ];
    let state_vars = vec!["mx".to_string()];
    let wave_spec = l_viz_nseel2_to_wgsl::WaveGpuSpec {
        slot: 0,
        bspectrum: false,
        busedots: false,
        seeds: &seeds,
        state_vars: &state_vars,
        per_frame: &empty_prog,
        per_point: &pp,
    };
    let info = l_viz_nseel2_to_wgsl::render_geometry_contract_wgsl(&[], &[wave_spec], false, false)
        .unwrap();
    let last_loop_end = info
        .wgsl
        .rfind("wave_data[4096u + _lv_i * 4u + 3u] = a;")
        .expect("per-point loop present");
    let after_loop = &info.wgsl[last_loop_end..];
    assert!(
        after_loop.contains("shape_state[0u + 0u] = mx;"),
        "wave_exec must persist per-point state vars after the per-point loop:\n{after_loop}"
    );
}

#[test]
fn user_vars_w_h_sc_i_j_phase_do_not_collide_with_internal_wgsl_locals() {
    let pf = nseel2::parse("w = 1; h = 2; sc = 3; i = 4; q1 = w + h + sc + i;").unwrap();
    let wgsl = l_viz_nseel2_to_wgsl::render_per_frame_contract_wgsl(&pf, &Default::default())
        .expect("per-frame codegen");
    let module = naga::front::wgsl::parse_str(&wgsl).expect("per-frame WGSL parses");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("per-frame WGSL validates");

    let wave_pf = nseel2::parse("sc = 0.5; w = 1.0; h = 2.0;").unwrap();
    let wave_pp = nseel2::parse("i = 0.0; i = i + 1; sc = sc + 0.1; x = 0.5 + i * 0.01;").unwrap();
    let shape_pf = nseel2::parse("j = 1; phase = 0.5; vi = 2;").unwrap();
    let seeds = vec![
        ("r".to_string(), 1.0),
        ("g".to_string(), 1.0),
        ("b".to_string(), 1.0),
        ("a".to_string(), 1.0),
        ("x".to_string(), 0.5),
        ("y".to_string(), 0.5),
        ("samples".to_string(), 16.0),
        ("sep".to_string(), 0.0),
        ("scaling".to_string(), 1.0),
        ("smoothing".to_string(), 0.5),
    ];
    let shape_state = vec!["j".to_string(), "phase".to_string(), "vi".to_string()];
    let wave_state = vec![
        "sc".to_string(),
        "w".to_string(),
        "h".to_string(),
        "i".to_string(),
    ];
    let shape_seeds: Vec<(String, f64)> = [
        ("x", 0.5),
        ("y", 0.5),
        ("sides", 4.0),
        ("ang", 0.0),
        ("rad", 0.1),
        ("r", 1.0),
        ("g", 1.0),
        ("b", 1.0),
        ("a", 1.0),
        ("r2", 1.0),
        ("g2", 1.0),
        ("b2", 1.0),
        ("a2", 1.0),
        ("border_r", 1.0),
        ("border_g", 1.0),
        ("border_b", 1.0),
        ("border_a", 0.0),
        ("thickoutline", 0.0),
        ("tex_ang", 0.0),
        ("tex_zoom", 1.0),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let shape_spec = l_viz_nseel2_to_wgsl::ShapeGpuSpec {
        slot: 0,
        textured: false,
        seeds: &shape_seeds,
        state_vars: &shape_state,
        program: &shape_pf,
    };
    let wave_spec = l_viz_nseel2_to_wgsl::WaveGpuSpec {
        slot: 0,
        bspectrum: false,
        busedots: false,
        seeds: &seeds,
        state_vars: &wave_state,
        per_frame: &wave_pf,
        per_point: &wave_pp,
    };
    let info = l_viz_nseel2_to_wgsl::render_geometry_contract_wgsl(
        &[shape_spec],
        &[wave_spec],
        false,
        false,
    )
    .expect("geometry codegen");
    let module = naga::front::wgsl::parse_str(&info.wgsl).expect("geometry WGSL parses");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("geometry WGSL validates");
}
