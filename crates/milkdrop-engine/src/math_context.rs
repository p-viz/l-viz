use evalexpr::*;
use nseel2::PcgRand;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Hard upper bound on the number of iterations the AST walker will execute
/// for a single `loop(count, body)` or `while(cond, body)` invocation.
///
/// This cap is a security/safety control (D-04): a malicious or pathological
/// preset cannot ask the walker to spin forever. The cap is per-invocation,
/// so deeply nested loops each get their own budget rather than sharing one.
/// The value is hard-coded — preset content cannot influence it.
///
/// projectM sets this to 1000. MilkDrop2077 presets use up to ~150 iterations
/// for beat-detection chains, plus a preset-zeroing loop of 200000. If a
/// preset exceeds the cap, the walker caps to MAX_LOOP_ITERATIONS and emits
/// a `tracing::warn!` so the regression is visible in logs.
pub const MAX_LOOP_ITERATIONS: usize = 500000;

#[allow(dead_code)] // retained for the legacy evalexpr reference path
pub(crate) fn upsert(map: &mut HashMap<String, Value>, key: &str, val: Value) {
    if let Some(existing) = map.get_mut(key) {
        *existing = val;
    } else {
        map.insert(key.to_string(), val);
    }
}

/// Evaluate a single AST `Node` against a mutable context, with explicit
/// handling of `loop(count, body)` and `while(cond, body)`.
///
/// evalexpr 8.0's `Function::new` callback cannot re-enter the parent AST
/// body — it receives pre-evaluated `Vec<Value>` arguments and returns a
/// single `Value`. The legacy `loop`/`while` `Function::new` registrations
/// in `create_math_context` therefore could not iterate the body more than
/// once (they had to return `args[1]` verbatim, which corresponds to the
/// already-evaluated body value).
///
/// This walker solves that limitation by inspecting the `Node` directly
/// before falling through to `eval_with_context_mut`. When the node is a
/// function call with identifier `"loop"` or `"while"`, the walker
/// re-evaluates the body `Node` against the *same* mutable context up to
/// `MAX_LOOP_ITERATIONS` times, so writes performed by the body (e.g. `x +=
/// 1`) persist across iterations. For all other nodes the walker is a
/// transparent pass-through to the standard `eval_with_context_mut`.
///
/// `RootNode` and `Chain` (the two wrapping operators emitted by
/// `build_operator_tree` for top-level statements) are unwrapped by
/// recursing into their single child / sequence of children, so a
/// `loop(...)` that is the entire content of a statement is caught before
/// falling through to the standard evaluator. Nested
/// `loop(2, loop(2, body))` is supported because the walker is invoked
/// recursively on the body — when the body is itself a
/// `FunctionIdentifier` with identifier `"loop"` or `"while"`, the
/// recursive call handles it.
///
/// The walker is intentionally generic over any `ContextWithMutableVariables`
/// implementation so it can be used with `HashMapContext` (per_frame), the
/// `VertexContext` wrapper (per_vertex, custom_wave, custom_shape) and any
/// other mutable context the engine constructs in the future.
pub struct FallbackContext<'a, C: ContextWithMutableVariables> {
    pub inner: &'a mut C,
}

impl<'a, C: ContextWithMutableVariables> Context for FallbackContext<'a, C> {
    fn get_value(&self, identifier: &str) -> Option<&Value> {
        static ZERO: Value = Value::Float(0.0);
        let val = self.inner.get_value(identifier);
        if val.is_none() { Some(&ZERO) } else { val }
    }

    fn call_function(&self, identifier: &str, argument: &Value) -> Result<Value, EvalexprError> {
        self.inner.call_function(identifier, argument)
    }
}

impl<'a, C: ContextWithMutableVariables> ContextWithMutableVariables for FallbackContext<'a, C> {
    fn set_value(&mut self, identifier: String, value: Value) -> Result<(), EvalexprError> {
        self.inner.set_value(identifier, value)
    }
}

/// Evaluates a node against a context, automatically wrapping it in a FallbackContext
/// so that uninitialized variables default to 0.0 rather than causing errors.
///
/// LEGACY / NON-PRODUCTION: since the MathEngine→nseel2 swap, every preset
/// equation evaluates through the nseel2 `Interpreter` (raw IEEE-754 div/mod
/// and stores, no scrubbing). This walker's non-finite scrubbing (assign /
/// div / mod arms below) must NOT be treated as reference semantics — the
/// WGSL kernels intentionally emit raw arithmetic to match the interpreter
/// (`nseel2::div_mod_are_raw_ieee` pins it). Only the unit tests in this
/// module exercise this walker.
pub fn eval_node_with_fallback<C: ContextWithMutableVariables>(
    node: &Node,
    context: &mut C,
) -> Result<Value, EvalexprError> {
    let mut fallback = FallbackContext { inner: context };
    eval_node_with_loop(node, &mut fallback)
}

pub fn eval_node_with_loop<C: ContextWithMutableVariables>(
    node: &Node,
    context: &mut C,
) -> Result<Value, EvalexprError> {
    if let Operator::FunctionIdentifier { identifier } = node.operator() {
        // The structure under a FunctionIdentifier node is:
        //   FunctionIdentifier { identifier }
        //     RootNode
        //       Tuple
        //         RootNode (arg 0 — e.g. count or condition)
        //         RootNode (arg 1 — body)
        // Each level is unwrapped before reaching the actual argument
        // expressions. If the wrapping is missing, fall through to the
        // standard evaluator — it will surface a proper evalexpr error to
        // the caller.
        let fn_children = node.children();
        if fn_children.len() != 1 {
            return node.eval_with_context_mut(context);
        }
        let tuple_node = match fn_children[0].operator() {
            Operator::RootNode => fn_children[0].children(),
            _ => return node.eval_with_context_mut(context),
        };
        if tuple_node.len() != 1 {
            return node.eval_with_context_mut(context);
        }
        if !matches!(tuple_node[0].operator(), Operator::Tuple) {
            return node.eval_with_context_mut(context);
        }
        let args = tuple_node[0].children();
        if args.len() != 2 && args.len() != 3 {
            return node.eval_with_context_mut(context);
        }

        match identifier.as_str() {
            "loop" => {
                if args.len() != 2 {
                    return node.eval_with_context_mut(context);
                }
                // loop(count, body) — evaluate count, then re-evaluate body N times.
                let count_value = eval_node_with_loop(&args[0], context)?;
                let count_f = val_to_f64(&count_value).unwrap_or(0.0);
                if !count_f.is_finite() || count_f < 0.0 {
                    return eval_node_with_loop(&args[1], context);
                }
                let count = count_f as usize;
                let actual_count = if count > MAX_LOOP_ITERATIONS {
                    tracing::warn!(
                        "loop() iteration count {} exceeds cap {}; capping to {}",
                        count,
                        MAX_LOOP_ITERATIONS,
                        MAX_LOOP_ITERATIONS
                    );
                    MAX_LOOP_ITERATIONS
                } else {
                    count
                };
                let mut last = Value::Empty;
                for _ in 0..actual_count {
                    last = eval_node_with_loop(&args[1], context)?;
                }
                Ok(last)
            }
            "while" => {
                if args.len() != 2 {
                    return node.eval_with_context_mut(context);
                }
                // while(cond, body) — re-evaluate body while cond is truthy,
                // up to the cap. Truthiness follows project-m semantics:
                // a number is truthy iff > 0, a bool is truthy iff true,
                // anything else is falsy.
                let mut last = Value::Empty;
                for _ in 0..MAX_LOOP_ITERATIONS {
                    let cond_value = eval_node_with_loop(&args[0], context)?;
                    if !is_truthy(&cond_value) {
                        break;
                    }
                    last = eval_node_with_loop(&args[1], context)?;
                }
                Ok(last)
            }
            "if" => {
                if args.len() != 3 {
                    return node.eval_with_context_mut(context);
                }
                // if(cond, true_val, false_val) — lazy evaluation.
                let cond_value = eval_node_with_loop(&args[0], context)?;
                let cond = val_to_f64(&cond_value).unwrap_or(0.0);
                if cond > 0.0 {
                    eval_node_with_loop(&args[1], context)
                } else {
                    eval_node_with_loop(&args[2], context)
                }
            }
            // Non-loop/while function call: delegate to the standard eval
            // path. The walker is invoked explicitly for each top-level
            // statement by the engine, so a loop/while that is the entire
            // statement is caught before falling through to here.
            _ => node.eval_with_context_mut(context),
        }
    } else {
        match node.operator() {
            // `build_operator_tree` wraps every parsed expression in a
            // `RootNode` (a single-child passthrough) and multi-statement
            // expressions in a `Chain` (a sequence of N statements whose
            // value is the last statement's value). Unwrap both via the
            // walker so the inner FunctionIdentifier — if any — is seen.
            Operator::RootNode => {
                if let Some(child) = node.children().first() {
                    eval_node_with_loop(child, context)
                } else {
                    Ok(Value::Empty)
                }
            }
            Operator::Chain => {
                let mut last = Value::Empty;
                for child in node.children() {
                    last = eval_node_with_loop(child, context)?;
                }
                Ok(last)
            }
            Operator::Assign => {
                let children = node.children();
                if children.len() == 2 {
                    if let Operator::VariableIdentifierWrite { identifier } = children[0].operator()
                    {
                        let val = eval_node_with_loop(&children[1], context)?;
                        let val = match val {
                            Value::Int(i) => Value::Float(i as f64),
                            Value::Boolean(b) => Value::Float(if b { 1.0 } else { 0.0 }),
                            other => other,
                        };
                        let val = match val {
                            Value::Float(f) if !f.is_finite() => Value::Float(0.0),
                            other => other,
                        };
                        context.set_value(identifier.clone(), val.clone())?;
                        Ok(val)
                    } else {
                        node.eval_with_context_mut(context)
                    }
                } else {
                    node.eval_with_context_mut(context)
                }
            }
            Operator::Div => {
                let children = node.children();
                if children.len() == 2 {
                    let lhs = eval_node_with_loop(&children[0], context)?;
                    let rhs = eval_node_with_loop(&children[1], context)?;
                    if let (Ok(l_val), Ok(r_val)) = (val_to_f64(&lhs), val_to_f64(&rhs)) {
                        if r_val.abs() < 1e-15 || !r_val.is_finite() {
                            Ok(Value::Float(0.0))
                        } else {
                            let res = l_val / r_val;
                            if res.is_finite() {
                                Ok(Value::Float(res))
                            } else {
                                Ok(Value::Float(0.0))
                            }
                        }
                    } else {
                        node.eval_with_context_mut(context)
                    }
                } else {
                    node.eval_with_context_mut(context)
                }
            }
            Operator::Mod => {
                let children = node.children();
                if children.len() == 2 {
                    let lhs = eval_node_with_loop(&children[0], context)?;
                    let rhs = eval_node_with_loop(&children[1], context)?;
                    if let (Ok(l_val), Ok(r_val)) = (val_to_f64(&lhs), val_to_f64(&rhs)) {
                        let r_int = r_val.round() as i64;
                        if r_int == 0 {
                            Ok(Value::Float(0.0))
                        } else {
                            Ok(Value::Float((l_val.round() as i64 % r_int) as f64))
                        }
                    } else {
                        node.eval_with_context_mut(context)
                    }
                } else {
                    node.eval_with_context_mut(context)
                }
            }
            // Any other operator: transparent pass-through to standard
            // eval. The walker is invoked explicitly for each top-level
            // statement (per_frame, per_vertex, custom_wave_*,
            // custom_shape_*) by the engine, so a loop/while that is the
            // entire statement is caught at the FunctionIdentifier arm
            // above before falling through here.
            _ => node.eval_with_context_mut(context),
        }
    }
}

pub fn val_to_f64(v: &Value) -> Result<f64, EvalexprError> {
    if let Ok(f) = v.as_float() {
        Ok(f)
    } else if let Ok(i) = v.as_int() {
        Ok(i as f64)
    } else if let Value::Boolean(b) = v {
        // evalexpr comparison operators yield Booleans; without this arm a
        // condition like `if(1<2, ...)` silently took the false branch.
        Ok(if *b { 1.0 } else { 0.0 })
    } else {
        Err(EvalexprError::expected_number(v.clone()))
    }
}

/// Project-m truthiness test for a `Value` — used by the `while()` AST
/// walker to decide whether to keep iterating. Mirrors project-m's
/// "non-zero number is true, true bool is true" convention.
fn is_truthy(v: &Value) -> bool {
    match v {
        Value::Boolean(b) => *b,
        Value::Float(f) => f.is_finite() && *f > 0.0,
        Value::Int(i) => *i > 0,
        _ => false,
    }
}

pub fn get_args(v: &Value) -> Vec<Value> {
    match v {
        Value::Tuple(vec) => vec.clone(),
        other => vec![other.clone()],
    }
}

pub fn get_context_f64<C: Context + ?Sized>(context: &C, name: &str, default: f64) -> f64 {
    context
        .get_value(name)
        .and_then(|v| val_to_f64(v).ok())
        .unwrap_or(default)
}

pub fn get_map_f64(map: &HashMap<String, Value>, name: &str, default: f64) -> f64 {
    map.get(name)
        .and_then(|v| val_to_f64(v).ok())
        .unwrap_or(default)
}

pub fn add_fn_1<F>(context: &mut HashMapContext, name: &str, f: F)
where
    F: Fn(f64) -> f64 + Clone + Send + Sync + 'static,
{
    let name_str = name.to_string();
    let func = Function::new(move |arg| {
        let args = get_args(arg);
        if args.len() != 1 {
            return Err(EvalexprError::CustomMessage(format!(
                "Expected 1 argument for {}, found {}",
                name_str,
                args.len()
            )));
        }
        let val = val_to_f64(&args[0])?;
        let res = f(val);
        if res.is_finite() {
            Ok(Value::Float(res))
        } else {
            Ok(Value::Float(0.0))
        }
    });
    let _ = context.set_function(name.into(), func);
}

pub fn add_fn_2<F>(context: &mut HashMapContext, name: &str, f: F)
where
    F: Fn(f64, f64) -> f64 + Clone + Send + Sync + 'static,
{
    let name_str = name.to_string();
    let func = Function::new(move |arg| {
        let args = get_args(arg);
        if args.len() != 2 {
            return Err(EvalexprError::CustomMessage(format!(
                "Expected 2 arguments for {}, found {}",
                name_str,
                args.len()
            )));
        }
        let a = val_to_f64(&args[0])?;
        let b = val_to_f64(&args[1])?;
        let res = f(a, b);
        if res.is_finite() {
            Ok(Value::Float(res))
        } else {
            Ok(Value::Float(0.0))
        }
    });
    let _ = context.set_function(name.into(), func);
}

pub fn create_math_context() -> HashMapContext {
    create_math_context_inner(None)
}

/// Like [`create_math_context`], but `rand(x)` draws from a fixed-seed PRNG.
/// Deterministic mode is for the golden-diff harness so the two transpilation
/// paths see identical per-frame random values; runtime uses [`create_math_context`].
pub fn create_math_context_with_seed(seed: u64) -> HashMapContext {
    create_math_context_inner(Some(seed))
}

fn create_math_context_inner(rand_seed: Option<u64>) -> HashMapContext {
    let mut context = HashMapContext::new();

    // Predefine standard math constants
    let _ = context.set_value("pi".into(), Value::Float(std::f64::consts::PI));
    let _ = context.set_value("$pi".into(), Value::Float(std::f64::consts::PI));
    let _ = context.set_value("e".into(), Value::Float(std::f64::consts::E));
    let _ = context.set_value("$e".into(), Value::Float(std::f64::consts::E));
    #[allow(clippy::approx_constant)]
    {
        let _ = context.set_value("phi".into(), Value::Float(1.618033988749895));
        let _ = context.set_value("$phi".into(), Value::Float(1.618033988749895));
    }

    // Register custom functions
    add_fn_1(&mut context, "sin", |x| x.sin());
    add_fn_1(&mut context, "cos", |x| x.cos());
    add_fn_1(&mut context, "tan", |x| x.tan());
    add_fn_1(&mut context, "asin", |x| x.asin());
    add_fn_1(&mut context, "acos", |x| x.acos());
    add_fn_1(&mut context, "atan", |x| x.atan());
    add_fn_2(&mut context, "atan2", |y, x| y.atan2(x));
    add_fn_1(&mut context, "sqr", |x| x * x);
    add_fn_1(&mut context, "sqrt", |x| x.sqrt());
    add_fn_2(&mut context, "pow", |x, y| x.powf(y));
    add_fn_1(&mut context, "exp", |x| x.exp());
    add_fn_1(&mut context, "log", |x| x.ln());
    add_fn_1(&mut context, "log10", |x| x.log10());
    add_fn_1(&mut context, "abs", |x| x.abs());
    add_fn_1(&mut context, "sign", |x| {
        if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            0.0
        }
    });
    add_fn_2(&mut context, "min", |x, y| x.min(y));
    add_fn_2(&mut context, "max", |x, y| x.max(y));
    add_fn_1(&mut context, "int", |x| (x as i64) as f64);
    // `rand(x)` -> random INTEGER in [0, x), drawn from the SAME PCG the
    // nseel2 interpreter and the WGSL preludes use — identical seed,
    // identical sequence across all three evaluators.
    if let Some(seed) = rand_seed {
        let rng = Arc::new(Mutex::new(PcgRand::from_seed(seed)));
        add_fn_1(&mut context, "rand", move |x| {
            if x <= 0.0 {
                0.0
            } else {
                (rng.lock().unwrap().next_unit() * x).floor()
            }
        });
    } else {
        add_fn_1(&mut context, "rand", |x| {
            if x <= 0.0 {
                0.0
            } else {
                (rand::random::<f64>() * x).floor()
            }
        });
    }
    add_fn_2(&mut context, "equal", |a, b| {
        if (a - b).abs() < 1e-9 { 1.0 } else { 0.0 }
    });
    add_fn_2(&mut context, "above", |a, b| if a > b { 1.0 } else { 0.0 });
    add_fn_2(&mut context, "below", |a, b| if a < b { 1.0 } else { 0.0 });
    add_fn_2(&mut context, "sigmoid", |x, y| 1.0 / (1.0 + (-x * y).exp()));

    add_fn_2(&mut context, "mod", |a, b| {
        let b_int = b.round() as i64;
        if b_int == 0 {
            0.0
        } else {
            (a.round() as i64 % b_int) as f64
        }
    });

    // Boolean / logical operators (project-m parity).
    // `bnot` is a LOGICAL NOT: returns 1.0 if x == 0, 0.0 if x != 0.
    // Despite the "b" prefix, MilkDrop presets universally use it as a
    // logical NOT (edge detection, state toggling, presence checks), and
    // projectM-eval implements it as logical NOT. The naming is historical.
    add_fn_1(&mut context, "bnot", |x| if x == 0.0 { 1.0 } else { 0.0 });
    add_fn_2(&mut context, "bor", |a, b| {
        ((a.round() as i64) | (b.round() as i64)) as f64
    });
    add_fn_2(&mut context, "bxor", |a, b| {
        ((a.round() as i64) ^ (b.round() as i64)) as f64
    });
    add_fn_2(&mut context, "band", |a, b| {
        ((a.round() as i64) & (b.round() as i64)) as f64
    });
    add_fn_2(&mut context, "shr", |x, n| {
        ((x.round() as i64) >> (n.round() as i64).max(0)) as f64
    });
    add_fn_2(&mut context, "shl", |x, n| {
        ((x.round() as i64) << (n.round() as i64).max(0)) as f64
    });
    add_fn_1(&mut context, "b2n", |x| if x > 0.0 { 1.0 } else { 0.0 });
    add_fn_1(&mut context, "inv", |x| {
        if x.abs() < 1e-12 { 0.0 } else { 1.0 / x }
    });

    // if(cond, true_val, false_val)
    let if_func = Function::new(|arg| {
        let args = get_args(arg);
        if args.len() != 3 {
            return Err(EvalexprError::CustomMessage(format!(
                "Expected 3 arguments for if, found {}",
                args.len()
            )));
        }
        let cond = val_to_f64(&args[0])?;
        if cond > 0.0 {
            Ok(args[1].clone())
        } else {
            Ok(args[2].clone())
        }
    });
    let _ = context.set_function("if".into(), if_func);

    // loop(count, body)
    // NOTE: project-m's loop() iterates the body `count` times. The evalexpr-based
    // expression engine evaluates each function call once and there is no way to
    // re-enter the parent AST body from here, so this currently evaluates the body
    // exactly once. Presets that rely on loop() for accumulation (e.g. counter
    // chains) will not see iteration effects; falling back to a no-op preserves
    // the existing project-m-compatible behavior of executing the body a single
    // time rather than zero times.
    let loop_func = Function::new(|arg| {
        let args = get_args(arg);
        if args.len() != 2 {
            return Err(EvalexprError::CustomMessage(format!(
                "Expected 2 arguments for loop, found {}",
                args.len()
            )));
        }
        Ok(args[1].clone())
    });
    let _ = context.set_function("loop".into(), loop_func);

    // while(cond, body) — same limitation as loop(). Body is evaluated once.
    let while_func = Function::new(|arg| {
        let args = get_args(arg);
        if args.len() != 2 {
            return Err(EvalexprError::CustomMessage(format!(
                "Expected 2 arguments for while, found {}",
                args.len()
            )));
        }
        Ok(args[1].clone())
    });
    let _ = context.set_function("while".into(), while_func);

    context
}

#[cfg(test)]
mod tests {
    use super::*;
    use evalexpr::EvalexprError;

    fn eval_to_f64(expr: &str) -> Result<f64, EvalexprError> {
        let ctx = create_math_context();
        let v = evalexpr::eval_with_context(expr, &ctx)?;
        val_to_f64(&v)
    }

    #[test]
    fn test_logical_bnot() {
        // bnot: logical NOT (project-m parity)
        assert_eq!(eval_to_f64("bnot(0)").unwrap(), 1.0);
        assert_eq!(eval_to_f64("bnot(1)").unwrap(), 0.0);
        assert_eq!(eval_to_f64("bnot(2)").unwrap(), 0.0);
        assert_eq!(eval_to_f64("bnot(-1)").unwrap(), 0.0);
        assert_eq!(eval_to_f64("bnot(0.0)").unwrap(), 1.0);
        assert_eq!(eval_to_f64("bnot(1.0)").unwrap(), 0.0);
        assert_eq!(eval_to_f64("bnot(42.7)").unwrap(), 0.0);
    }

    #[test]
    fn test_bitwise_bor_band() {
        // bor: bitwise OR
        assert_eq!(eval_to_f64("bor(12, 10)").unwrap(), 14.0);
        assert_eq!(eval_to_f64("bor(1, 2)").unwrap(), 3.0);
        assert_eq!(eval_to_f64("bor(0, 0)").unwrap(), 0.0);
        // band: bitwise AND
        assert_eq!(eval_to_f64("band(12, 10)").unwrap(), 8.0);
        assert_eq!(eval_to_f64("band(3, 1)").unwrap(), 1.0);
    }

    #[test]
    fn test_bitwise_shifts() {
        // shr: arithmetic shift right (n < 0 yields identity)
        assert_eq!(eval_to_f64("shr(16, 2)").unwrap(), 4.0);
        assert_eq!(eval_to_f64("shr(0, 4)").unwrap(), 0.0);
        // shl: shift left
        assert_eq!(eval_to_f64("shl(3, 2)").unwrap(), 12.0);
        assert_eq!(eval_to_f64("shl(1, 10)").unwrap(), 1024.0);
    }

    #[test]
    fn test_b2n_and_inv() {
        // b2n: bool -> 0/1 (positive is 1, otherwise 0 — project-m parity)
        assert_eq!(eval_to_f64("b2n(1)").unwrap(), 1.0);
        assert_eq!(eval_to_f64("b2n(0)").unwrap(), 0.0);
        assert_eq!(eval_to_f64("b2n(-3.7)").unwrap(), 0.0);
        // inv: 1/x with safe-zero
        assert!((eval_to_f64("inv(4)").unwrap() - 0.25).abs() < 1e-9);
        assert_eq!(eval_to_f64("inv(0)").unwrap(), 0.0);
    }

    // ── eval_node_with_loop walker tests (D-04) ────────────────────────
    //
    // These tests build raw AST `Node` trees via `build_operator_tree` and
    // exercise the walker against a mutable `HashMapContext`. We bypass
    // `create_math_context`'s registered `loop`/`while` `Function::new`
    // stubs by evaluating with a *bare* `HashMapContext` (no pre-registered
    // functions). That way the AST walker is the only thing that can satisfy
    // the `loop`/`while` identifier — if the walker falls through to the
    // standard eval, the test will fail with a `FunctionIdentifierNotFound`
    // error rather than silently passing through the legacy stub.
    //
    // Each test invokes the walker the way the engine does: once per
    // top-level statement. The `;` separator splits a multi-statement
    // equation into independent AST nodes, and each is passed through the
    // walker in order. This matches `parse_equations` in
    // `src/shaders/equation_parser.rs`, which yields one `Node` per `;`-split
    // statement.

    fn run_walker_stmts(stmts: &[&str], ctx: &mut HashMapContext) -> Result<Value, EvalexprError> {
        for stmt in stmts {
            let node = build_operator_tree(stmt)?;
            tracing::trace!("STMT: {} -> top operator = {:?}", stmt, node.operator());
            // Dump inner structure
            let mut stack: Vec<(usize, &Node)> = vec![(0, &node)];
            while let Some((depth, n)) = stack.pop() {
                let indent = "  ".repeat(depth);
                tracing::trace!("{}op = {:?}", indent, n.operator());
                for (i, c) in n.children().iter().enumerate() {
                    tracing::trace!("{}  child[{}]", indent, i);
                    stack.push((depth + 2, c));
                }
            }
            eval_node_with_loop(&node, ctx)?;
        }
        Ok(Value::Empty)
    }

    #[test]
    fn test_loop_iterates_with_state_persistence() {
        // loop(3, counter = counter + 1) should increment counter 3 times.
        // Initial counter = 0, after 3 iterations counter must be 3.
        let mut ctx = HashMapContext::new();
        let _ =
            run_walker_stmts(&["counter = 0", "loop(3, counter = counter + 1)"], &mut ctx).unwrap();
        let counter = ctx
            .get_value("counter")
            .and_then(|v| val_to_f64(v).ok())
            .unwrap_or(0.0);
        assert_eq!(
            counter, 3.0,
            "loop(3, ...) should iterate body 3 times with writes persisting"
        );
    }

    #[test]
    fn test_loop_cap_exceeded_falls_back_to_single_iteration() {
        // loop(600000, counter = counter + 1) exceeds the 500000-iteration cap.
        // The walker should cap to 500000 iterations instead of single fallback.
        // Initial counter = 0, so after cap counter = 500000.
        let mut ctx = HashMapContext::new();
        let _ = run_walker_stmts(
            &["counter = 0", "loop(600000, counter = counter + 1)"],
            &mut ctx,
        )
        .unwrap();
        let counter = ctx
            .get_value("counter")
            .and_then(|v| val_to_f64(v).ok())
            .unwrap_or(0.0);
        assert_eq!(
            counter, 500000.0,
            "loop(600000, ...) should cap to 500000 iterations; expected counter=500000, got {}",
            counter
        );
    }

    #[test]
    fn test_while_iterates_until_condition_false() {
        // while(counter < 3, counter = counter + 1) should execute the body
        // 3 times: counter goes 0->1 (cond 0<3 true), 1->2 (cond 1<3 true),
        // 2->3 (cond 2<3 true), then re-evaluate cond: 3<3 false -> stop.
        // Final counter = 3.
        let mut ctx = HashMapContext::new();
        let _ = run_walker_stmts(
            &["counter = 0", "while(counter < 3, counter = counter + 1)"],
            &mut ctx,
        )
        .unwrap();
        let counter = ctx
            .get_value("counter")
            .and_then(|v| val_to_f64(v).ok())
            .unwrap_or(0.0);
        assert_eq!(
            counter, 3.0,
            "while should iterate until condition is false"
        );
    }

    #[test]
    fn test_nested_loops_accumulate_iterations() {
        // loop(2, loop(2, counter = counter + 1)) should iterate the inner
        // body 2*2 = 4 times. The per-call cap (32) is per-invocation, so
        // nested calls each get their own full budget — total observed
        // counter = 4.
        let mut ctx = HashMapContext::new();
        let _ = run_walker_stmts(
            &["counter = 0", "loop(2, loop(2, counter = counter + 1))"],
            &mut ctx,
        )
        .unwrap();
        let counter = ctx
            .get_value("counter")
            .and_then(|v| val_to_f64(v).ok())
            .unwrap_or(0.0);
        assert_eq!(
            counter, 4.0,
            "nested loop(2, loop(2, ...)) should iterate 4 times total"
        );
    }

    #[test]
    fn test_walker_falls_through_to_standard_eval_for_other_calls() {
        // sin(0) = 0 — a built-in function that is NOT loop/while. The walker
        // must fall through to the standard eval-with-context-mut path so
        // the function still resolves correctly. We use `create_math_context`
        // (which registers `sin`) so the resolution path is exercised end to
        // end: the walker does NOT handle `sin` (identifier is not
        // "loop"/"while"), so it falls through to the standard evaluator
        // which looks up the registered callback and returns the correct
        // value.
        let mut ctx = create_math_context();
        let node = build_operator_tree("sin(0)").unwrap();
        let result = eval_node_with_loop(&node, &mut ctx).unwrap();
        let v = val_to_f64(&result).unwrap();
        assert!(
            v.abs() < 1e-9,
            "sin(0) should be 0.0 via standard eval fallback, got {}",
            v
        );
    }

    fn run_fallback_walker_stmts(
        stmts: &[&str],
        ctx: &mut HashMapContext,
    ) -> Result<Value, EvalexprError> {
        for stmt in stmts {
            let node = build_operator_tree(stmt)?;
            eval_node_with_fallback(&node, ctx)?;
        }
        Ok(Value::Empty)
    }

    #[test]
    fn test_fallback_context_uninitialized_variables() {
        let mut ctx = HashMapContext::new();
        // Evaluating "a = b + 1.0" where b is not in the context.
        // With standard eval/walker, this would fail with VariableIdentifierNotFound.
        // With eval_node_with_fallback, b should resolve to 0.0, so a = 1.0.
        let _ = run_fallback_walker_stmts(&["a = b + 1.0"], &mut ctx).unwrap();
        let a = ctx
            .get_value("a")
            .and_then(|v| val_to_f64(v).ok())
            .unwrap_or(-9.9);
        assert_eq!(
            a, 1.0,
            "uninitialized variable b should resolve to 0.0, yielding a = 1.0"
        );

        // Now test accumulator pattern: "atime = atime + 2.0".
        // First execution: atime starts as 0.0 -> sets atime = 2.0.
        let _ = run_fallback_walker_stmts(&["atime = atime + 2.0"], &mut ctx).unwrap();
        let atime1 = ctx
            .get_value("atime")
            .and_then(|v| val_to_f64(v).ok())
            .unwrap_or(-9.9);
        assert_eq!(atime1, 2.0);

        // Second execution: atime starts as 2.0 -> sets atime = 4.0.
        let _ = run_fallback_walker_stmts(&["atime = atime + 2.0"], &mut ctx).unwrap();
        let atime2 = ctx
            .get_value("atime")
            .and_then(|v| val_to_f64(v).ok())
            .unwrap_or(-9.9);
        assert_eq!(atime2, 4.0);
    }

    #[test]
    fn test_lazy_if_evaluation() {
        // We must register the "if" function so the fallback or standard eval knows it,
        // but the walker will intercept it and evaluate branches lazily.
        let mut ctx = create_math_context();

        // 1. False branch: condition = 0.0. "if(0.0, a = 1.0, b = 2.0)".
        // Only "b = 2.0" should be evaluated. "a" should NOT be modified.
        let _ = run_fallback_walker_stmts(&["if(0.0, a = 1.0, b = 2.0)"], &mut ctx).unwrap();
        let a = ctx.get_value("a").and_then(|v| val_to_f64(v).ok());
        let b = ctx.get_value("b").and_then(|v| val_to_f64(v).ok());
        assert_eq!(a, None, "true branch should not be evaluated");
        assert_eq!(b, Some(2.0), "false branch should be evaluated");

        // Reset context
        let mut ctx = create_math_context();

        // 2. True branch: condition = 1.0. "if(1.0, a = 1.0, b = 2.0)".
        // Only "a = 1.0" should be evaluated. "b" should NOT be modified.
        let _ = run_fallback_walker_stmts(&["if(1.0, a = 1.0, b = 2.0)"], &mut ctx).unwrap();
        let a = ctx.get_value("a").and_then(|v| val_to_f64(v).ok());
        let b = ctx.get_value("b").and_then(|v| val_to_f64(v).ok());
        assert_eq!(a, Some(1.0), "true branch should be evaluated");
        assert_eq!(b, None, "false branch should not be evaluated");
    }

    #[test]
    fn test_math_safety_nan_infinity() {
        let mut ctx = create_math_context();

        // Division by zero
        let res1 =
            eval_node_with_loop(&build_operator_tree("1.0 / 0.0").unwrap(), &mut ctx).unwrap();
        assert_eq!(val_to_f64(&res1).unwrap(), 0.0);

        let res2 =
            eval_node_with_loop(&build_operator_tree("0.0 / 0.0").unwrap(), &mut ctx).unwrap();
        assert_eq!(val_to_f64(&res2).unwrap(), 0.0);

        // Modulo by zero
        let res3 =
            eval_node_with_loop(&build_operator_tree("5.0 % 0.0").unwrap(), &mut ctx).unwrap();
        assert_eq!(val_to_f64(&res3).unwrap(), 0.0);

        // Invalid function inputs (asin(2.0), sqrt(-1.0))
        let res4 =
            eval_node_with_loop(&build_operator_tree("asin(2.0)").unwrap(), &mut ctx).unwrap();
        assert_eq!(val_to_f64(&res4).unwrap(), 0.0);

        let res5 =
            eval_node_with_loop(&build_operator_tree("sqrt(-1.0)").unwrap(), &mut ctx).unwrap();
        assert_eq!(val_to_f64(&res5).unwrap(), 0.0);

        let res6 =
            eval_node_with_loop(&build_operator_tree("tan(1.0 / 0.0)").unwrap(), &mut ctx).unwrap();
        assert_eq!(val_to_f64(&res6).unwrap(), 0.0);

        // Assignment of non-finite float
        let _ =
            eval_node_with_loop(&build_operator_tree("a = 1.0 / 0.0").unwrap(), &mut ctx).unwrap();
        let a = ctx.get_value("a").and_then(|v| val_to_f64(v).ok()).unwrap();
        assert_eq!(a, 0.0);
    }
}
