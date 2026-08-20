//! Extraction and (de)serialization of the ISF JSON metadata header.
//!
//! ISF 2.x shaders begin with a `/*{ ... */` (or a SHADERDATA-compatible)
//! JSON block describing inputs, passes, and the ISF version. The rest of the
//! file is the GLSL body.

use crate::ast::IsfMetadata;

/// Extract the JSON metadata block from an ISF shader source.
///
/// Returns the JSON content (trimmed) or `None` if no block is found. Leading
/// `//` line comments and non-metadata `/* ... */` blocks (attribution/license
/// headers) are skipped so the `/*{ ... */` header can appear after them.
pub fn extract_metadata(src: &str) -> Option<String> {
    let b = src.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i] as char;
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '/' && i + 1 < b.len() && b[i + 1] == b'/' {
            // `//` line comment: skip to end of line.
            while i < b.len() && (b[i] as char) != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && i + 1 < b.len() && b[i + 1] == b'*' {
            // Block comment. If the next non-space char is `{` this is the
            // metadata header; otherwise skip the comment and keep scanning.
            let mut j = i + 2;
            while j < b.len() && (b[j] as char).is_whitespace() {
                j += 1;
            }
            if j < b.len() && b[j] == b'{' {
                // Scan balanced braces to the matching `*/`.
                let mut depth = 0;
                let mut in_str = false;
                let mut escape = false;
                let mut k = j;
                while k < b.len() {
                    let ch = b[k] as char;
                    if in_str {
                        if escape {
                            escape = false;
                        } else if ch == '\\' {
                            escape = true;
                        } else if ch == '"' {
                            in_str = false;
                        }
                    } else {
                        match ch {
                            '"' => in_str = true,
                            '{' => depth += 1,
                            '}' => {
                                depth -= 1;
                                if depth == 0 {
                                    // Expect `*/` right after the closing brace.
                                    let mut l = k + 1;
                                    while l < b.len() && (b[l] as char).is_whitespace() {
                                        l += 1;
                                    }
                                    if l + 1 < b.len() && b[l] == b'*' && b[l + 1] == b'/' {
                                        let text = String::from_utf8_lossy(&b[j..k + 1]);
                                        return Some(text.trim().to_string());
                                    }
                                    return None;
                                }
                            }
                            _ => {}
                        }
                    }
                    k += 1;
                }
                return None;
            }
            // Non-metadata block comment: skip to the closing `*/`.
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
            continue;
        }
        // Any other leading content means there is no metadata header.
        return None;
    }
    None
}

/// Deserialize an ISF metadata JSON string. Returns the parsed metadata or a
/// human-readable error when the block is malformed.
pub fn parse_metadata(json: &str) -> Result<IsfMetadata, String> {
    serde_json::from_str::<IsfMetadata>(json).map_err(|e| format!("ISF metadata: {e}"))
}

/// Extract `version ISFVSN` from the header. ISF shaders optionally declare a
/// version string (`"2"`); it is otherwise omitted.
pub fn header_version(json: &str) -> Option<String> {
    parse_metadata(json).ok().and_then(|m| m.version)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_metadata_with_braces_in_strings() {
        let src = r#"/*{
  "DESCRIPTION": "Shader with {curly} braces and \"escaped quotes\"",
  "ISFVSN": "2"
}*/
void main() {}"#;
        let json = extract_metadata(src).expect("extracted metadata");
        let meta = parse_metadata(&json).expect("parsed metadata");
        assert_eq!(
            meta.description.as_deref(),
            Some("Shader with {curly} braces and \"escaped quotes\"")
        );
        assert_eq!(meta.version.as_deref(), Some("2"));
    }
}
