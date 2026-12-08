//! Durable function starts supplied by a trusted symbol list.
//!
//! Discovery cannot see every function a symbol table names. A caller that
//! holds a verified `(name, address)` list can define the missing starts; they
//! are kept beside the binary's index and merged into the function index on
//! the next build. Defining a start drops the cached index, so the next query
//! sees it.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::onecall::Session;
use crate::store::object_directory;

const FILE: &str = "user-functions.json";

/// One row of the sidecar file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserFunction {
    /// The address as `0x`-prefixed hex.
    pub address: String,
    /// The trusted name, when the caller has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Path of the sidecar; `create` makes the object directory when absent.
fn path(root: &Path, binary_id: &str, create: bool) -> Result<PathBuf> {
    Ok(object_directory(root, binary_id, create)?.join(FILE))
}

fn parse_hex(text: &str) -> Option<u64> {
    let text = text.trim();
    let digits = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .unwrap_or(text);
    u64::from_str_radix(digits, 16).ok()
}

/// Read the defined starts, sorted by address. A missing file is empty.
///
/// # Errors
/// Fails when the file exists but cannot be read or parsed.
pub fn load(root: &Path, binary_id: &str) -> Result<Vec<(u64, Option<String>)>> {
    let path = match path(root, binary_id, false) {
        Ok(path) => path,
        Err(_) => return Ok(Vec::new()),
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
    };
    let rows: Vec<UserFunction> =
        serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
    let mut out: Vec<(u64, Option<String>)> = rows
        .into_iter()
        .filter_map(|row| parse_hex(&row.address).map(|address| (address, row.name)))
        .collect();
    out.sort_by_key(|(address, _)| *address);
    out.dedup_by_key(|(address, _)| *address);
    Ok(out)
}

/// Define (or rename) many starts, write once, and drop the cached index.
///
/// # Errors
/// Fails when the sidecar cannot be written or the index cannot be removed.
pub fn add_many(
    root: &Path,
    binary_id: &str,
    rows: Vec<(u64, Option<String>)>,
) -> Result<usize> {
    let mut existing = load(root, binary_id)?;
    for (address, name) in rows {
        match existing.iter_mut().find(|(known, _)| *known == address) {
            Some((_, known_name)) => {
                if name.is_some() {
                    *known_name = name;
                }
            }
            None => existing.push((address, name)),
        }
    }
    existing.sort_by_key(|(address, _)| *address);
    let path = path(root, binary_id, true)?;
    let body: Vec<UserFunction> = existing
        .iter()
        .map(|(address, name)| UserFunction {
            address: format!("0x{address:x}"),
            name: name.clone(),
        })
        .collect();
    let temp = path.with_extension("json.tmp");
    std::fs::write(&temp, serde_json::to_string_pretty(&body)? + "\n")
        .with_context(|| format!("write {}", temp.display()))?;
    std::fs::rename(&temp, &path).with_context(|| format!("rename {}", path.display()))?;
    crate::function_index::invalidate(root, binary_id)?;
    Ok(existing.len())
}

/// Define one start.
///
/// # Errors
/// Fails when the sidecar cannot be written.
pub fn add(
    root: &Path,
    binary_id: &str,
    address: u64,
    name: Option<String>,
) -> Result<usize> {
    add_many(root, binary_id, vec![(address, name)])
}

/// CLI entry: define many starts for the session's binary.
///
/// # Errors
/// Fails when the definitions cannot be persisted.
pub fn define_many(
    session: &Session<'_>,
    rows: Vec<(u64, Option<String>)>,
) -> Result<Value> {
    let requested = rows.len();
    let definitions = add_many(session.root, session.binary_id, rows)?;
    Ok(json!({
        "status": "defined",
        "binary_id": session.binary_id,
        "requested": requested,
        "definitions": definitions,
        "index": "invalidated; the next query rebuilds with the defined starts",
    }))
}

/// CLI/MCP entry: define one start for the session's binary.
///
/// # Errors
/// Fails when the definition cannot be persisted.
pub fn define(session: &Session<'_>, address: u64, name: Option<&str>) -> Result<Value> {
    let definitions = add(
        session.root,
        session.binary_id,
        address,
        name.map(ToOwned::to_owned),
    )?;
    Ok(json!({
        "status": "defined",
        "binary_id": session.binary_id,
        "address": format!("0x{address:x}"),
        "name": name,
        "definitions": definitions,
        "index": "invalidated; the next query rebuilds with the defined starts",
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_many_roundtrips_sorts_and_renames() {
        let root = std::env::temp_dir().join(format!("zword-user-fn-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let id = "00".repeat(32);
        add_many(&root, &id, vec![(0x20, Some("b".into())), (0x10, Some("a".into()))])
            .expect("add");
        let rows = load(&root, &id).expect("load");
        assert_eq!(
            rows,
            vec![(0x10, Some("a".into())), (0x20, Some("b".into()))]
        );
        add_many(&root, &id, vec![(0x20, Some("c".into()))]).expect("rename");
        assert_eq!(load(&root, &id).expect("load")[1].1.as_deref(), Some("c"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
