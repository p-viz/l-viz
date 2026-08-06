//! Unit-level checks of the NS-EEL2 -> WGSL lowering (public API).

use nseel2_to_wgsl::{fmt_f32, render_statements, GenError};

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
         select(0.0, 1.0, vars.bass > 9.5) != 0.0);"
    );
}

#[test]
fn lowers_two_arg_if() {
    let s = stmts("x=if(a,5);");
    assert_eq!(s[0], "vars.x = select(0.0, 5.0, vars.a != 0.0);");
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
    assert_eq!(stmts("x=pow(2,3);")[0], "vars.x = pow(2.0, 3.0);");
    assert_eq!(
        stmts("x=log10(v);")[0],
        "vars.x = (log(vars.v) / log(10.0));"
    );
    assert_eq!(stmts("x=int(v);")[0], "vars.x = trunc(vars.v);");
    assert_eq!(stmts("x=atan2(y,x);")[0], "vars.x = atan2(vars.y, vars.x);");
}

#[test]
fn rand_is_stubbed() {
    let program = nseel2::parse("x=rand(10);").unwrap();
    let err = render_statements(&program).unwrap_err();
    assert_eq!(err, GenError::RandStubUnsupported);
}

#[test]
fn comments_and_multiline_equations_emit() {
    let s = stmts("ib_r=0.7+0.4*\nsin(3*time); // tail");
    assert_eq!(s.len(), 1);
}
