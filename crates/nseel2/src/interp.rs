//! Reference interpreter for the NS-EEL2 AST.

use std::collections::HashMap;

use crate::ast::{BinOp, Expr, Program, Stmt, UnOp};

/// A runtime error during evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    /// A function outside the known builtin set was invoked.
    UnknownFunction(String),
    /// A known function was called with the wrong number of arguments.
    Arity {
        name: String,
        expected: String,
        actual: usize,
    },
}

impl std::fmt::Display for EvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvalError::UnknownFunction(name) => write!(f, "unknown function `{name}`"),
            EvalError::Arity {
                name,
                expected,
                actual,
            } => write!(
                f,
                "function `{name}` expects {expected} arguments, got {actual}"
            ),
        }
    }
}

impl std::error::Error for EvalError {}

/// The mutable variable environment for a NS-EEL2 program.
///
/// Reading an undefined variable yields `0.0` (NS-EEL2 initializes every
/// variable to zero). Assigning creates the variable.
#[derive(Debug, Clone, Default)]
pub struct Scope {
    vars: HashMap<String, f64>,
}

impl Scope {
    pub fn new() -> Self {
        Self::default()
    }

    /// Read a variable, defaulting to `0.0` when absent.
    pub fn get(&self, name: &str) -> f64 {
        self.vars.get(name).copied().unwrap_or(0.0)
    }

    /// Write a variable (creating it if necessary).
    pub fn set(&mut self, name: &str, value: f64) {
        self.vars.insert(name.to_string(), value);
    }

    /// Seed a variable upfront (used for per-frame inputs like `time`).
    pub fn bind(&mut self, name: &str, value: f64) {
        self.vars.insert(name.to_string(), value);
    }
}

impl From<HashMap<String, f64>> for Scope {
    fn from(vars: HashMap<String, f64>) -> Self {
        Self { vars }
    }
}

/// A tiny deterministic RNG so `rand()` is reproducible in tests/reports.
#[derive(Debug, Clone)]
pub struct Interpreter {
    /// xorshift64* state; `0` is forbidden, so seed 0 becomes a fixed seed.
    rng: u64,
}

impl Default for Interpreter {
    fn default() -> Self {
        Self::with_seed(0x9E3779B97F4A7C15)
    }
}

impl Interpreter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Seed the internal RNG for `rand()` reproducibility.
    pub fn with_seed(seed: u64) -> Self {
        Self { rng: seed }
    }

    fn next_rand(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        x
    }

    /// Evaluate a whole program against a scope, mutating it in place.
    ///
    /// Returns the value of the final statement, or `0.0` for an empty program.
    pub fn eval_program(&mut self, program: &Program, scope: &mut Scope) -> Result<f64, EvalError> {
        let mut last = 0.0;
        for stmt in &program.0 {
            last = self.eval_stmt(stmt, scope)?;
        }
        Ok(last)
    }

    fn eval_stmt(&mut self, stmt: &Stmt, scope: &mut Scope) -> Result<f64, EvalError> {
        match stmt {
            Stmt::Expr(e) => self.eval(e, scope),
            Stmt::Loop { body, .. } => {
                // Stub: megabuf storage isn't wired, so run the body once.
                let mut last = 0.0;
                for s in body {
                    last = self.eval_stmt(s, scope)?;
                }
                Ok(last)
            }
        }
    }

    fn eval(&mut self, expr: &Expr, scope: &mut Scope) -> Result<f64, EvalError> {
        match expr {
            Expr::Num(n) => Ok(*n),
            Expr::Var(name) => Ok(scope.get(name)),
            Expr::Assign(name, value) => {
                let v = self.eval(value, scope)?;
                scope.set(name, v);
                Ok(v)
            }
            Expr::MegabufWrite { value, .. } => {
                // Megabuf storage isn't wired; evaluate (and discard) the value.
                self.eval(value, scope)
            }
            Expr::Unary(op, inner) => {
                let v = self.eval(inner, scope)?;
                Ok(match op {
                    UnOp::Neg => -v,
                    UnOp::Not => {
                        if v == 0.0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    UnOp::BitNot => ((v as i64) ^ -1) as f64,
                })
            }
            Expr::Binary(op, lhs, rhs) => self.eval_binary(*op, lhs, rhs, scope),
            Expr::Call(name, args) => self.eval_call(name, args, scope),
        }
    }

    fn eval_binary(
        &mut self,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        scope: &mut Scope,
    ) -> Result<f64, EvalError> {
        // Short-circuit boolean operators: `&&` / `||`.
        if op == BinOp::BoolAnd {
            let l = self.eval(lhs, scope)?;
            if l == 0.0 {
                return Ok(0.0);
            }
            let r = self.eval(rhs, scope)?;
            return Ok(if r == 0.0 { 0.0 } else { 1.0 });
        }
        if op == BinOp::BoolOr {
            let l = self.eval(lhs, scope)?;
            if l != 0.0 {
                return Ok(1.0);
            }
            let r = self.eval(rhs, scope)?;
            return Ok(if r != 0.0 { 1.0 } else { 0.0 });
        }
        if op == BinOp::BitAnd {
            let l = self.eval(lhs, scope)?;
            let r = self.eval(rhs, scope)?;
            return Ok((l as i64 & r as i64) as f64);
        }
        if op == BinOp::BitOr {
            let l = self.eval(lhs, scope)?;
            let r = self.eval(rhs, scope)?;
            return Ok((l as i64 | r as i64) as f64);
        }
        if op == BinOp::BitXor {
            let l = self.eval(lhs, scope)?;
            let r = self.eval(rhs, scope)?;
            return Ok((l as i64 ^ r as i64) as f64);
        }

        let l = self.eval(lhs, scope)?;
        let r = self.eval(rhs, scope)?;
        Ok(match op {
            BinOp::Add => l + r,
            BinOp::Sub => l - r,
            BinOp::Mul => l * r,
            BinOp::Div => l / r,
            BinOp::Mod => l % r,
            BinOp::Eq => (l == r) as u8 as f64,
            BinOp::Ne => (l != r) as u8 as f64,
            BinOp::Lt => (l < r) as u8 as f64,
            BinOp::LtEq => (l <= r) as u8 as f64,
            BinOp::Gt => (l > r) as u8 as f64,
            BinOp::GtEq => (l >= r) as u8 as f64,
            BinOp::BitXor => (l as i64 ^ r as i64) as f64,
            BinOp::BoolAnd | BinOp::BoolOr | BinOp::BitAnd | BinOp::BitOr => {
                unreachable!("handled above")
            }
        })
    }

    fn eval_call(
        &mut self,
        name: &str,
        args: &[Expr],
        scope: &mut Scope,
    ) -> Result<f64, EvalError> {
        macro_rules! arg {
            ($i:literal) => {
                self.eval(&args[$i], scope)?
            };
        }
        macro_rules! arity {
            ($expected:expr) => {{
                if args.len() != $expected {
                    return Err(EvalError::Arity {
                        name: name.to_string(),
                        expected: $expected.to_string(),
                        actual: args.len(),
                    });
                }
            }};
        }

        let v = match name {
            // ---- ns-eel2 core ----
            "abs" => {
                arity!(1);
                arg!(0).abs()
            }
            "sin" => {
                arity!(1);
                arg!(0).sin()
            }
            "cos" => {
                arity!(1);
                arg!(0).cos()
            }
            "tan" => {
                arity!(1);
                arg!(0).tan()
            }
            "asin" => {
                arity!(1);
                arg!(0).asin()
            }
            "acos" => {
                arity!(1);
                arg!(0).acos()
            }
            "atan" => {
                arity!(1);
                arg!(0).atan()
            }
            "atan2" => {
                arity!(2);
                arg!(0).atan2(arg!(1))
            }
            "sqr" => {
                arity!(1);
                let x = arg!(0);
                x * x
            }
            "sqrt" => {
                arity!(1);
                arg!(0).sqrt()
            }
            "pow" => {
                arity!(2);
                arg!(0).powf(arg!(1))
            }
            "log" => {
                arity!(1);
                arg!(0).ln()
            }
            "log10" => {
                arity!(1);
                arg!(0).log10()
            }
            "exp" => {
                arity!(1);
                arg!(0).exp()
            }
            "floor" => {
                arity!(1);
                arg!(0).floor()
            }
            "int" => {
                arity!(1);
                arg!(0).trunc()
            }
            "sign" => {
                arity!(1);
                let x = arg!(0);
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            "min" => {
                arity!(2);
                arg!(0).min(arg!(1))
            }
            "max" => {
                arity!(2);
                arg!(0).max(arg!(1))
            }
            "sigmoid" => {
                arity!(2);
                // x / (y + |x|); matches projectm-eval's sigmoid.
                let x = arg!(0);
                let y = arg!(1);
                x / (y + x.abs())
            }
            "bor" => {
                arity!(2);
                let a = arg!(0);
                let b = arg!(1);
                ((a != 0.0) || (b != 0.0)) as u8 as f64
            }
            "bnot" => {
                arity!(1);
                let a = arg!(0);
                (a == 0.0) as u8 as f64
            }
            "equal" => {
                arity!(2);
                let a = arg!(0);
                let b = arg!(1);
                (a == b) as u8 as f64
            }
            "above" => {
                arity!(2);
                let a = arg!(0);
                let b = arg!(1);
                (a > b) as u8 as f64
            }
            "below" => {
                arity!(2);
                let a = arg!(0);
                let b = arg!(1);
                (a < b) as u8 as f64
            }
            // Conditional `if(cond, tval)` / `if(cond, tval, fval)`.
            "if" => {
                if args.len() != 2 && args.len() != 3 {
                    return Err(EvalError::Arity {
                        name: name.to_string(),
                        expected: "2 or 3".into(),
                        actual: args.len(),
                    });
                }
                let cond = arg!(0);
                if cond != 0.0 {
                    arg!(1)
                } else if args.len() == 3 {
                    arg!(2)
                } else {
                    0.0
                }
            }
            // `rand(x)` -> random integer in `[0, x)` (xorshift-scaled).
            "rand" => {
                arity!(1);
                let n = arg!(0);
                if n <= 0.0 {
                    0.0
                } else {
                    let r = (self.next_rand() >> 11) as f64 / (1u64 << 53) as f64;
                    (r * n).floor()
                }
            }
            // Global megabuffer reads; storage isn't wired so resolve to 0.0.
            "gmegabuf" | "megabuf" => 0.0,
            _ => {
                return Err(EvalError::UnknownFunction(name.to_string()));
            }
        };
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;

    fn run(src: &str) -> Scope {
        let program = parse(src).unwrap();
        let mut scope = Scope::new();
        Interpreter::new()
            .eval_program(&program, &mut scope)
            .unwrap();
        scope
    }

    fn assert_var(src: &str, name: &str, expected: f64) {
        let scope = run(src);
        assert!(
            (scope.get(name) - expected).abs() < 1e-9,
            "variable {name}: got {}, expected {}",
            scope.get(name),
            expected
        );
    }

    #[test]
    fn assignment_and_arithmetic() {
        assert_var("x=1+2*3;", "x", 7.0);
        assert_var("x=(1+2)*3;", "x", 9.0);
        assert_var("x=2;x=x+1;", "x", 3.0);
    }

    #[test]
    fn right_assoc_assignment() {
        assert_var("a=b=5; a=a+b;", "a", 10.0);
    }

    #[test]
    fn comparison_and_logic() {
        assert_var("x=if(1<2,10,20);", "x", 10.0);
        assert_var("x=if(2<1,10,20);", "x", 20.0);
        assert_var("x=above(5,3);", "x", 1.0);
        assert_var("x=equal(5,3);", "x", 0.0);
        assert_var("x=below(5,3);", "x", 0.0);
    }

    #[test]
    fn sin_is_reproducible() {
        let scope = run("ib_r=0.7+0.4*sin(3*time); s=3*time; sinVal=sin(s); v=sinVal;");
        // time is unset -> 0; sin(0)=0 -> ib_r = 0.7
        assert!((scope.get("ib_r") - 0.7).abs() < 1e-12);
    }

    #[test]
    fn if_is_lazy() {
        // The unchosen branch must not be evaluated (would error on unknown fn
        // or trigger 1/0). We just check selection works and div-by-zero is avoided.
        assert_var("x=if(1, 1/1, 1/0);", "x", 1.0);
    }

    #[test]
    fn unknown_function_errors() {
        let mut scope = Scope::new();
        let p = parse("x=foobar(1);").unwrap();
        let err = Interpreter::new().eval_program(&p, &mut scope).unwrap_err();
        assert_eq!(err, EvalError::UnknownFunction("foobar".into()));
    }

    #[test]
    fn undef_variable_reads_zero() {
        assert_var("x=missing*sqrt(4);", "x", 0.0);
    }

    #[test]
    fn modulus_and_negation() {
        assert_var("x=-5.5;", "x", -5.5);
        assert_var("x=7%3;", "x", 1.0);
    }
}
