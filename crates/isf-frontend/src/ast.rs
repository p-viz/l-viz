//! AST extensions and metadata structures for ISF (Interactive Shader Format 2.x).

pub use glsl_frontend::ast::{
    AssignOp, BinOp, Decl, Expr, Function, Global, GlslProgram, RetTy, Stmt, StructDef,
    StructField, Ty, UnOp, expr, pretty,
};
use serde::Deserialize;

/// Deserialize the `ISFVSN` field, which ISF shaders write either as a JSON
/// string (`"2"`) or as a number (`2.0`). Accept both.
fn de_version<'de, D>(d: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = serde_json::Value::deserialize(d)?;
    Ok(match v {
        serde_json::Value::String(s) => Some(s),
        serde_json::Value::Number(n) => Some(n.to_string()),
        _ => None,
    })
}

/// `NAME`/`TYPE`/`MIN`/`MAX`/`DEFAULT` metadata for one ISF input uniform.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Deserialize)]
pub struct IsfInput {
    #[serde(alias = "NAME")]
    pub name: String,
    #[serde(rename = "type", alias = "TYPE")]
    pub type_: String,
    #[serde(alias = "MIN")]
    pub min: Option<serde_json::Value>,
    #[serde(alias = "MAX")]
    pub max: Option<serde_json::Value>,
    #[serde(alias = "DEFAULT")]
    pub default: Option<serde_json::Value>,
}

/// The per-pass `TARGET` / `PERSISTENT` / `FLOAT` / `WIDTH` / `HEIGHT` metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Deserialize)]
pub struct Pass {
    #[serde(alias = "TARGET")]
    pub target: Option<String>,
    #[serde(default, alias = "PERSISTENT")]
    pub persistent: bool,
    #[serde(default, alias = "FLOAT")]
    pub float: bool,
    #[serde(default, alias = "WIDTH")]
    pub width: Option<serde_json::Value>,
    #[serde(default, alias = "HEIGHT")]
    pub height: Option<serde_json::Value>,
}

/// The `/*{ ... */` JSON metadata block at the head of an ISF shader.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Deserialize)]
pub struct IsfMetadata {
    #[serde(alias = "CREDIT")]
    pub credit: Option<String>,
    #[serde(alias = "DESCRIPTION")]
    pub description: Option<String>,
    #[serde(default, alias = "CATEGORIES")]
    pub categories: Vec<String>,
    #[serde(default, alias = "INPUTS")]
    pub inputs: Vec<IsfInput>,
    #[serde(default, alias = "PASSES")]
    pub passes: Vec<Pass>,
    #[serde(default, alias = "ISFVSN", deserialize_with = "de_version")]
    pub version: Option<String>,
}

/// A parsed ISF shader: version directive + metadata + program structs/globals/functions.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IsfProgram {
    /// `#version NNN` directive value (e.g. `440`), if the shader declared one.
    pub version: Option<i32>,
    pub metadata: Vec<IsfMetadata>,
    pub structs: Vec<StructDef>,
    pub globals: Vec<Global>,
    pub funcs: Vec<Function>,
}

impl IsfProgram {
    /// Convert to a generic [`GlslProgram`].
    pub fn to_glsl(&self) -> GlslProgram {
        GlslProgram {
            version: self.version,
            structs: self.structs.clone(),
            globals: self.globals.clone(),
            funcs: self.funcs.clone(),
        }
    }
}
