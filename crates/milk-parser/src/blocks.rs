//! Structural extraction of code-bearing parameters from a preset.
//!
//! MilkDrop `.milk` files encode equations and shader bodies in specially-named
//! parameters (`per_frame_1`, `per_pixel_2`, `wave_0_per_point41`,
//! `warp_3`, `comp_4`, ...). This module recognizes those keys and groups the
//! values into ordered [`CodeBlock`]s without interpreting their content.

use crate::{Param, Preset};

/// The category of a code block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockKind {
    /// `per_frame_*` — runs once per frame.
    PerFrame,
    /// `per_frame_init_*` — runs once when the preset loads.
    PerFrameInit,
    /// `per_pixel_*` (a.k.a. `per_vertex_*`) — runs per mesh vertex.
    PerPixel,
    /// `wave_<w>_per_frame*`.
    WavePerFrame,
    /// `wave_<w>_per_point*` — runs per wave sample point.
    WavePerPoint,
    /// `wave_<w>_init*`.
    WaveInit,
    /// `shape_<w>_per_frame*`.
    ShapePerFrame,
    /// `shape_<w>_per_point*`.
    ShapePerPoint,
    /// `shape_<w>_init*`.
    ShapeInit,
    /// `warp_*` — HLSL warp shader body.
    Warp,
    /// `comp_*` — HLSL composite shader body.
    Composite,
}

impl BlockKind {
    fn from_wave_shape_key(suffix: &str, name: &str) -> Option<(Self, usize, usize)> {
        // `wave_<w>_per_frame<frag>` / `wave_<w>_per_point<frag>` / `wave_<w>_init<frag>`
        let rest = suffix;
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        let w: usize = digits.parse().ok()?;
        let tail = &rest[digits.len()..];
        let (kind, frag_text) = if let Some(t) = tail.strip_prefix("_per_frame") {
            (Self::WavePerFrame, t)
        } else if let Some(t) = tail.strip_prefix("_per_point") {
            (Self::WavePerPoint, t)
        } else {
            let t = tail.strip_prefix("_init")?;
            (Self::WaveInit, t)
        };
        let frag = if frag_text.is_empty() {
            0
        } else {
            frag_text.parse().ok()?
        };
        let _ = name;
        Some((kind, w, frag))
    }
}

/// One ordered piece of code extracted from a preset file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeBlock {
    pub kind: BlockKind,
    /// Wave/shape index for `wave_*` / `shape_*` keys, otherwise `0`.
    pub index: usize,
    /// Ordering fragment within a group (from the trailing number).
    pub fragment: usize,
    /// The verbatim value (leading editor backtick stripped).
    pub source: String,
    /// 1-based source line.
    pub line: usize,
}

impl CodeBlock {
    /// Groups are ordered by `(kind, index)`.
    pub fn group_key(&self) -> (BlockKind, usize) {
        (self.kind, self.index)
    }
}

/// Attempt to classify a parameter key. Returns `None` for non-code parameters.
fn classify(param: &Param) -> Option<CodeBlock> {
    let key_lower = param.key.to_ascii_lowercase();

    let (kind, index, fragment) = if let Some(rest) = key_lower.strip_prefix("per_frame_init_") {
        (BlockKind::PerFrameInit, 0, rest.parse().ok()?)
    } else if let Some(rest) = key_lower.strip_prefix("per_frame_") {
        (BlockKind::PerFrame, 0, rest.parse().ok()?)
    } else if let Some(rest) = key_lower.strip_prefix("per_pixel_") {
        (BlockKind::PerPixel, 0, rest.parse().ok()?)
    } else if let Some(rest) = key_lower.strip_prefix("per_vertex_") {
        // Historical alias for per_pixel.
        (BlockKind::PerPixel, 0, rest.parse().ok()?)
    } else if let Some(rest) = key_lower.strip_prefix("warp_") {
        (BlockKind::Warp, 0, rest.parse().ok()?)
    } else if let Some(rest) = key_lower.strip_prefix("comp_") {
        (BlockKind::Composite, 0, rest.parse().ok()?)
    } else if let Some(rest) = key_lower.strip_prefix("wave_") {
        let (kind, index, fragment) = BlockKind::from_wave_shape_key(rest, &key_lower)?;
        (kind, index, fragment)
    } else {
        let rest = key_lower.strip_prefix("shape_")?;
        let (kind, index, fragment) = match rest {
            r if r.chars().next().is_some_and(|c| c.is_ascii_digit()) => {
                let digits: String = r.chars().take_while(|c| c.is_ascii_digit()).collect();
                let w: usize = digits.parse().ok()?;
                let tail = &r[digits.len()..];
                if let Some(t) = tail.strip_prefix("_per_frame") {
                    let frag = if t.is_empty() { 0 } else { t.parse().ok()? };
                    (BlockKind::ShapePerFrame, w, frag)
                } else if let Some(t) = tail.strip_prefix("_per_point") {
                    let frag = if t.is_empty() { 0 } else { t.parse().ok()? };
                    (BlockKind::ShapePerPoint, w, frag)
                } else {
                    let t = tail.strip_prefix("_init")?;
                    let frag = if t.is_empty() { 0 } else { t.parse().ok()? };
                    (BlockKind::ShapeInit, w, frag)
                }
            }
            _ => return None,
        };
        (kind, index, fragment)
    };

    // Strip the editor's backtick line-continuation marker if present.
    let val = param.value.trim_start();
    let source = val.strip_prefix('`').unwrap_or(val).to_string();

    Some(CodeBlock {
        kind,
        index,
        fragment,
        source,
        line: param.line,
    })
}

impl Preset {
    /// All code blocks in file order.
    pub fn code_blocks(&self) -> Vec<CodeBlock> {
        self.params.iter().filter_map(classify).collect()
    }

    /// The code blocks for a single `(kind, index)` group, ordered by fragment.
    pub fn code_group(&self, kind: BlockKind, index: usize) -> Vec<CodeBlock> {
        let mut blocks: Vec<CodeBlock> = self
            .params
            .iter()
            .filter_map(classify)
            .filter(|b| b.group_key() == (kind, index))
            .collect();
        blocks.sort_by_key(|b| b.fragment);
        blocks
    }
}

pub fn join_sources<'a>(blocks: impl IntoIterator<Item = &'a CodeBlock>) -> String {
    let mut out = String::new();
    for b in blocks {
        let s = b.source.trim();
        if s.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            continue;
        }
        let is_hlsl = matches!(b.kind, BlockKind::Warp | BlockKind::Composite);
        if out.is_empty() {
            out.push_str(s);
            continue;
        }

        if is_hlsl {
            out.push('\n');
            out.push_str(s);
            continue;
        }

        let trimmed_out = out.trim_end();
        let last_char = trimmed_out.chars().last().unwrap_or(' ');
        let first_char = s.chars().next().unwrap_or(' ');

        // A trailing `//` comment ends the logical line: glueing the next
        // fragment onto it would swallow that fragment into the comment
        // (e.g. `//lok. MAXloop (num_res,` — the loop opener disappeared and
        // its closer later read as a stray `)`). Always break the line.
        if last_two_comment_prefix(trimmed_out) {
            out.push('\n');
            out.push_str(s);
            continue;
        }

        let mut depth: i32 = 0;
        for c in trimmed_out.chars() {
            match c {
                '(' | '[' => depth += 1,
                ')' | ']' => depth -= 1,
                _ => {}
            }
        }

        let is_cut_token = last_char == '.'
            || (depth > 0
                && ((last_char.is_ascii_alphanumeric() && first_char.is_ascii_alphanumeric())
                    || last_char == '_'
                    || first_char == '_')
                && (trimmed_out.len() >= 20));

        if is_cut_token {
            out.push_str(s);
        } else {
            out.push('\n');
            out.push_str(s);
        }
    }
    out
}

/// True when the accumulated source's final line contains an unterminated
/// `//` comment (the comment may contain `/`-containing text, so check the
/// last line's tail rather than the whole buffer).
fn last_two_comment_prefix(s: &str) -> bool {
    let last_line = s.rsplit('\n').next().unwrap_or(s);
    // split on `//` and see whether a `//` survives outside strings; EEL
    // presets have no string literals in equation lines, so the first `//`
    // starts the comment.
    last_line.contains("//")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse;

    fn blocks_of(src: &str) -> Vec<CodeBlock> {
        parse(src).unwrap().code_blocks()
    }

    #[test]
    fn classifies_all_block_kinds() {
        let src = "\
[preset00]
per_frame_1=a=1;
per_frame_init_2=b=2;
per_pixel_3=c=3;
per_vertex_4=d=4;
warp_1=`shader_body
comp_2=`ret=1;
wave_0_per_frame5=e=5;
wave_3_per_point6=f=6;
wave_1_init=g=7;
shape_2_per_frame8=h=8;
shape_0_init=i=9;
";
        let blocks = blocks_of(src);
        let kinds: Vec<BlockKind> = blocks.iter().map(|b| b.kind).collect();
        assert_eq!(
            kinds,
            vec![
                BlockKind::PerFrame,
                BlockKind::PerFrameInit,
                BlockKind::PerPixel,
                BlockKind::PerPixel,
                BlockKind::Warp,
                BlockKind::Composite,
                BlockKind::WavePerFrame,
                BlockKind::WavePerPoint,
                BlockKind::WaveInit,
                BlockKind::ShapePerFrame,
                BlockKind::ShapeInit,
            ]
        );

        // wave index + fragment extraction
        let wave_point = &blocks[7];
        assert_eq!(wave_point.index, 3);
        assert_eq!(wave_point.fragment, 6);

        // backtick stripping
        assert_eq!(blocks[4].source, "shader_body");
    }

    /// Corpus regression (2026-08-30, `$$$ Royal - Mashup` family): the
    /// continuation heuristic glued the next fragment onto a line ending in a
    /// `//` comment, swallowing that fragment into the comment
    /// (`//lok. MAXloop (num_res,` — the loop opener vanished and its closer
    /// later read as a stray `)`). A trailing `//` comment always ends the
    /// logical line, so fragments after it must go on a new line.
    #[test]
    fn join_does_not_glue_onto_comment_lines() {
        let src = "\
[preset00]
per_frame_1=gmegabuf(m+2) = 0.001; //lok. MW
per_frame_2=gmegabuf(m+3) = 0; //lok. MAX
per_frame_3=loop (num_res,
per_frame_4=  n = index + 1;
per_frame_5=  index += 1;
per_frame_6=);
";
        let joined = join_sources(
            blocks_of(src)
                .iter()
                .filter(|b| b.kind == BlockKind::PerFrame),
        );
        assert!(
            joined.contains("loop (num_res,\n"),
            "the loop opener must start its own line, not be glued onto the comment:\n{joined}"
        );
        assert!(
            !joined.contains("MAXloop"),
            "no fragment may be glued onto a comment line:\n{joined}"
        );
    }

    #[test]
    fn groups_and_orders_fragments() {
        let src = "\
[preset00]
per_frame_1=ib_r=0.7+0.4*
per_frame_2=   sin(3*time);
";
        let preset = parse(src).unwrap();
        let group = preset.code_group(BlockKind::PerFrame, 0);
        assert_eq!(group.len(), 2);
        let joined = join_sources(&group);
        assert_eq!(joined, "ib_r=0.7+0.4*\nsin(3*time);");
    }

    #[test]
    fn ignores_non_code_params() {
        let src = "[preset00]\nfDecay=0.98\nwave_r=1\n";
        assert!(parse(src).unwrap().code_blocks().is_empty());
    }
}
