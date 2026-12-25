//! Zero-dependency RFC-8259 JSON parser and serializer.
//!
//! Preserves exact 64-bit integer tokens (`Uint`/`Int`) without lossy `f64`
//! round-tripping, decodes UTF-16 surrogate pairs per RFC 8259 Section 7,
//! enforces strict 4-hex `\uXXXX` validation, rejects duplicate object keys,
//! and bounds recursion depth (`MAX_JSON_DEPTH = 64`).

use std::fmt::Write as FmtWrite;

use crate::error::{Error, Result};

/// Maximum permitted nesting depth for arrays and objects.
pub const MAX_JSON_DEPTH: usize = 64;

/// Owned JSON DOM value with lossless 64-bit integer preservation.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Uint(u64),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Looks up a field in a JSON object by key.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Result<&[(String, JsonValue)]> {
        match self {
            JsonValue::Object(entries) => Ok(entries),
            _ => Err(Error::JsonError {
                message: "expected JSON object".to_string(),
            }),
        }
    }

    pub fn as_array(&self) -> Result<&[JsonValue]> {
        match self {
            JsonValue::Array(items) => Ok(items),
            _ => Err(Error::JsonError {
                message: "expected JSON array".to_string(),
            }),
        }
    }

    pub fn as_str(&self) -> Result<&str> {
        match self {
            JsonValue::String(s) => Ok(s),
            _ => Err(Error::JsonError {
                message: "expected JSON string".to_string(),
            }),
        }
    }

    pub fn as_bool(&self) -> Result<bool> {
        match self {
            JsonValue::Bool(b) => Ok(*b),
            _ => Err(Error::JsonError {
                message: "expected JSON boolean".to_string(),
            }),
        }
    }

    pub fn as_f64(&self) -> Result<f64> {
        match self {
            JsonValue::Float(x) => Ok(*x),
            JsonValue::Uint(u) => Ok(*u as f64),
            JsonValue::Int(i) => Ok(*i as f64),
            _ => Err(Error::JsonError {
                message: "expected JSON number".to_string(),
            }),
        }
    }

    /// Extracts an exact non-negative 64-bit integer (rejecting fractional or out-of-range floats).
    pub fn as_u64(&self) -> Result<u64> {
        match self {
            JsonValue::Uint(u) => Ok(*u),
            JsonValue::Int(i) if *i >= 0 => Ok(*i as u64),
            JsonValue::Int(i) => Err(Error::InvalidParameter {
                parameter: "integer".to_string(),
                message: format!("expected non-negative u64 integer, got {i}"),
            }),
            JsonValue::Float(x) => Err(Error::InvalidParameter {
                parameter: "integer".to_string(),
                message: format!("expected exact u64 integer token, got floating-point value {x}"),
            }),
            _ => Err(Error::JsonError {
                message: "expected JSON non-negative integer".to_string(),
            }),
        }
    }

    /// Extracts an exact non-negative `usize`.
    pub fn as_usize(&self) -> Result<usize> {
        let u = self.as_u64()?;
        usize::try_from(u).map_err(|_| Error::InvalidParameter {
            parameter: "integer".to_string(),
            message: format!("integer {u} exceeds platform usize::MAX"),
        })
    }

    /// Serializes this value to a compact RFC-8259 JSON string.
    pub fn to_json_string(&self) -> Result<String> {
        let mut out = String::new();
        self.write_to(&mut out)?;
        Ok(out)
    }

    fn write_to(&self, out: &mut String) -> Result<()> {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(true) => out.push_str("true"),
            JsonValue::Bool(false) => out.push_str("false"),
            JsonValue::Uint(u) => {
                let _ = write!(out, "{u}");
            }
            JsonValue::Int(i) => {
                let _ = write!(out, "{i}");
            }
            JsonValue::Float(x) => {
                if !x.is_finite() {
                    return Err(Error::NonFiniteInput {
                        context: "JSON serialization".to_string(),
                    });
                }
                let val = if *x == 0.0 { 0.0 } else { *x };
                let _ = write!(out, "{val}");
            }
            JsonValue::String(s) => write_escaped_string(s, out),
            JsonValue::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out)?;
                }
                out.push(']');
            }
            JsonValue::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_string(k, out);
                    out.push(':');
                    v.write_to(out)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }
}

fn write_escaped_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parses an RFC-8259 JSON string into a [`JsonValue`].
pub fn parse_json(input: &str) -> Result<JsonValue> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(Error::JsonError {
            message: format!("trailing characters at byte {}", parser.pos),
        });
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| Error::JsonError {
            message: "unexpected end of JSON input".to_string(),
        })?;
        match b {
            b'n' => self.parse_null(),
            b't' | b'f' => self.parse_bool(),
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(Error::JsonError {
                message: format!("unexpected byte '{}' at position {}", b as char, self.pos),
            }),
        }
    }

    fn parse_null(&mut self) -> Result<JsonValue> {
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(JsonValue::Null)
        } else {
            Err(Error::JsonError {
                message: format!("invalid literal at byte {}", self.pos),
            })
        }
    }

    fn parse_bool(&mut self) -> Result<JsonValue> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(JsonValue::Bool(true))
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(JsonValue::Bool(false))
        } else {
            Err(Error::JsonError {
                message: format!("invalid boolean at byte {}", self.pos),
            })
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        let is_neg = self.peek() == Some(b'-');
        if is_neg {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(Error::JsonError {
                    message: format!("invalid number at byte {}", self.pos),
                })
            }
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(Error::JsonError {
                    message: format!("invalid fraction at byte {}", self.pos),
                });
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(Error::JsonError {
                    message: format!("invalid exponent at byte {}", self.pos),
                });
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| Error::JsonError {
            message: "non-UTF8 number".to_string(),
        })?;
        if !is_float {
            if is_neg {
                if let Ok(i) = s.parse::<i64>() {
                    return Ok(JsonValue::Int(i));
                }
            } else if let Ok(u) = s.parse::<u64>() {
                return Ok(JsonValue::Uint(u));
            }
        }
        let val = s.parse::<f64>().map_err(|_| Error::JsonError {
            message: format!("failed to parse float `{s}`"),
        })?;
        if !val.is_finite() {
            return Err(Error::NonFiniteInput {
                context: format!("JSON number `{s}`"),
            });
        }
        Ok(JsonValue::Float(val))
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.peek() != Some(b'"') {
            return Err(Error::JsonError {
                message: format!("expected '\"' at byte {}", self.pos),
            });
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or_else(|| Error::JsonError {
                    message: "unterminated escape sequence".to_string(),
                })?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate: must be followed by \uXXXX low surrogate.
                            if self.pos + 2 > self.bytes.len()
                                || self.bytes[self.pos] != b'\\'
                                || self.bytes[self.pos + 1] != b'u'
                            {
                                return Err(Error::JsonError {
                                    message: format!("unpaired high surrogate \\u{code:04x}"),
                                });
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(Error::JsonError {
                                    message: format!(
                                        "invalid low surrogate \\u{low:04x} after \\u{code:04x}"
                                    ),
                                });
                            }
                            let scalar = 0x10000
                                + ((((code as u32) - 0xD800) << 10) | ((low as u32) - 0xDC00));
                            let ch = char::from_u32(scalar).ok_or_else(|| Error::JsonError {
                                message: format!("invalid surrogate scalar U+{scalar:04x}"),
                            })?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(Error::JsonError {
                                message: format!("unexpected lone low surrogate \\u{code:04x}"),
                            });
                        } else {
                            let ch = char::from_u32(code as u32).ok_or_else(|| Error::JsonError {
                                message: format!("invalid unicode scalar \\u{code:04x}"),
                            })?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(Error::JsonError {
                            message: format!("invalid escape '\\{}'", esc as char),
                        })
                    }
                }
            } else if b < 0x20 {
                return Err(Error::JsonError {
                    message: format!("unescaped control byte at {}", self.pos),
                });
            } else {
                let rest = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|_| {
                    Error::JsonError {
                        message: "invalid UTF-8 in string".to_string(),
                    }
                })?;
                let ch = rest.chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(Error::JsonError {
            message: "unterminated JSON string".to_string(),
        })
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        if self.pos + 4 > self.bytes.len() {
            return Err(Error::JsonError {
                message: "truncated \\uXXXX escape".to_string(),
            });
        }
        let slice = &self.bytes[self.pos..self.pos + 4];
        if !slice.iter().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::JsonError {
                message: "invalid non-hex character in \\uXXXX escape".to_string(),
            });
        }
        let s = std::str::from_utf8(slice).map_err(|_| Error::JsonError {
            message: "invalid \\uXXXX bytes".to_string(),
        })?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| Error::JsonError {
            message: format!("invalid hex escape `{s}`"),
        })
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(Error::JsonError {
                message: format!("JSON nesting depth exceeds limit {MAX_JSON_DEPTH}"),
            });
        }
        self.pos += 1; // skip '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(Error::JsonError {
                        message: format!("expected ',' or ']' at byte {}", self.pos),
                    })
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(Error::JsonError {
                message: format!("JSON nesting depth exceeds limit {MAX_JSON_DEPTH}"),
            });
        }
        self.pos += 1; // skip '{'
        self.skip_ws();
        let mut entries: Vec<(String, JsonValue)> = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            if entries.iter().any(|(k, _)| k == &key) {
                return Err(Error::JsonError {
                    message: format!("duplicate JSON object key `{key}`"),
                });
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(Error::JsonError {
                    message: format!("expected ':' at byte {}", self.pos),
                });
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => {
                    return Err(Error::JsonError {
                        message: format!("expected ',' or '}}' at byte {}", self.pos),
                    })
                }
            }
        }
    }
}

/// Helper constructors for compact JSON output assembly.
pub fn json_f64_vec(xs: &[f64]) -> JsonValue {
    JsonValue::Array(xs.iter().map(|&v| JsonValue::Float(v)).collect())
}

pub fn json_usize_vec(xs: &[usize]) -> JsonValue {
    JsonValue::Array(xs.iter().map(|&v| JsonValue::Uint(v as u64)).collect())
}

pub fn json_bool_vec(xs: &[bool]) -> JsonValue {
    JsonValue::Array(xs.iter().map(|&v| JsonValue::Bool(v)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trip_exact_u64_unicode_and_errors() {
        let raw = r#"{"a": [1, -2.5e-3, true, false, null], "b": "line\n\"quote\"", "seed": 9007199254740993, "max_u64": 18446744073709551615, "clef": "\uD834\uDD1E"}"#;
        let parsed = parse_json(raw).unwrap();
        assert_eq!(parsed.get("seed").unwrap().as_u64().unwrap(), 9007199254740993u64);
        assert_eq!(parsed.get("max_u64").unwrap().as_u64().unwrap(), u64::MAX);
        assert_eq!(parsed.get("clef").unwrap().as_str().unwrap(), "𝄞");

        let serialized = parsed.to_json_string().unwrap();
        assert!(serialized.contains("18446744073709551615"));
        let reparsed = parse_json(&serialized).unwrap();
        assert_eq!(parsed, reparsed);

        // Out-of-range u64 token (2^64) parses as Float and is rejected by as_u64().
        let big = parse_json("18446744073709551616").unwrap();
        assert!(big.as_u64().is_err());

        // Strict RFC 8259 rejections.
        assert!(parse_json("{bad}").is_err());
        assert!(parse_json("[1, 2,]").is_err());
        assert!(parse_json(r#""\u+041""#).is_err());
        assert!(parse_json(r#""\uD834""#).is_err());
        assert!(parse_json(r#""\uDD1E""#).is_err());
        assert!(parse_json(r#"{"x": 1, "x": 2}"#).is_err());
        assert!(JsonValue::Float(f64::NAN).to_json_string().is_err());

        // Nesting depth bound.
        let deep = "[".repeat(MAX_JSON_DEPTH + 1) + &"]".repeat(MAX_JSON_DEPTH + 1);
        assert!(parse_json(&deep).is_err());
    }
}
