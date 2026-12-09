//! Field-offset inference from memory-access instructions.
//!
//! Recovering a structure from a stripped binary means reading what a function
//! dereferences: today the field offsets of `pmap` and `_vm_map` were read off
//! the disassembly by hand. This module aggregates the load and store offsets
//! that a code range applies through one base register, with widths and
//! read/write counts, so a layout can be stated as evidence instead of a guess.
//!
//! Only the plain A64 load/store forms are read: the unsigned-immediate
//! `ldr`/`str` and the unscaled `ldur`/`stur`. Register-offset addressing and
//! the pre/post-index writeback forms are not decoded, so a base register that
//! is updated by the access is recorded for nothing rather than for a wrong
//! offset. A negative displacement is stored as its two's-complement `u64`.

use std::collections::BTreeMap;

use serde::Serialize;

/// One offset that a code range dereferences through a base register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FieldAccess {
    /// Byte offset from the base register. A negative `ldur`/`stur`
    /// displacement is this offset's two's-complement `u64`.
    pub offset: u64,
    /// Bytes the access touches: 1, 2, 4, or 8.
    pub width: u8,
    /// Loads that touched this offset and width.
    pub reads: u32,
    /// Stores that touched this offset and width.
    pub writes: u32,
}

/// The offsets a code range applies through one base register.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BaseLayout {
    /// Base register name, `x0` through `x30`. `sp` and `xzr` are never
    /// recorded: in this encoding the base field 31 means `sp`.
    pub base: String,
    /// Field accesses sorted by offset, then width.
    pub fields: Vec<FieldAccess>,
}

/// The layouts inferred from a code range.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LayoutReport {
    /// One entry per base register with at least one field access, ordered by
    /// register number.
    pub layouts: Vec<BaseLayout>,
    /// Complete four-byte words the range holds, whether or not they decoded.
    pub instructions_scanned: usize,
}

/// Aggregate the field offsets that `code` accesses through base registers.
///
/// `base_address` is the address of `code[0]`. The offsets are relative to
/// each base register, so the scan does not depend on where the bytes are
/// mapped; the address is carried for callers that report provenance next to
/// the layout.
pub fn infer(code: &[u8], base_address: u64) -> LayoutReport {
    let _ = base_address;
    let mut layouts: BTreeMap<u8, BTreeMap<(u64, u8), (u32, u32)>> = BTreeMap::new();
    for chunk in code.chunks_exact(4) {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if let Some((base, offset, width, is_write)) = memory_access(word) {
            let field = layouts
                .entry(base)
                .or_default()
                .entry((offset, width))
                .or_insert((0, 0));
            if is_write {
                field.1 += 1;
            } else {
                field.0 += 1;
            }
        }
    }
    LayoutReport {
        layouts: layouts
            .into_iter()
            .map(|(base, fields)| BaseLayout {
                base: format!("x{base}"),
                fields: fields
                    .into_iter()
                    .map(|((offset, width), (reads, writes))| FieldAccess {
                        offset,
                        width,
                        reads,
                        writes,
                    })
                    .collect(),
            })
            .collect(),
        instructions_scanned: code.len() / 4,
    }
}

const REGISTER_MASK: u32 = 0x1f;
/// Bits 29:24 of a `ldr`/`str` unsigned-immediate form: `111001`.
const UNSIGNED_IMMEDIATE: u32 = 0x3900_0000;
/// Bits 29:24 and bit 21 of a `ldur`/`stur` unscaled form: `111000` and 0.
const UNSCALED: u32 = 0x3800_0000;
const UNSIGNED_IMMEDIATE_MASK: u32 = 0x3f00_0000;
const UNSCALED_MASK: u32 = 0x3f20_0000;

/// Decode one word as a plain load or store through a general base register.
///
/// Returns `(base_register, offset, width, is_write)`; `None` for anything
/// else, including `sp`, `xzr`, SIMD/FP forms, signed loads, the pre/post-index
/// forms, and the unprivileged `ldtr`/`sttr` forms.
fn memory_access(word: u32) -> Option<(u8, u64, u8, bool)> {
    let size = (word >> 30) & 0b11;
    let width = 1_u8 << size;
    let base = ((word >> 5) & REGISTER_MASK) as u8;
    if base == 31 {
        return None;
    }
    // opc 00 is a store, 01 a load; 10/11 are signed loads or a prefetch.
    let is_write = match (word >> 22) & 0b11 {
        0 => true,
        1 => false,
        _ => return None,
    };
    if word & UNSIGNED_IMMEDIATE_MASK == UNSIGNED_IMMEDIATE {
        // imm12 is scaled by the access size.
        let imm12 = (word >> 10) & 0xfff;
        return Some((base, u64::from(imm12) << size, width, is_write));
    }
    if word & UNSCALED_MASK == UNSCALED && (word >> 10) & 0b11 == 0 {
        // imm9 is signed; op 00 is the unscaled form with no writeback.
        let imm9 = (word >> 12) & 0x1ff;
        let signed = ((imm9 << 23) as i32) >> 23;
        return Some((base, signed as i64 as u64, width, is_write));
    }
    None
}

/// Infer the layouts in `length` bytes of code at `address` of `image`.
///
/// The bytes come from the verified code reader, so an encrypted or unbacked
/// range is reported as an error rather than scanned as zeros.
pub fn infer_image(
    image: &crate::image::Image,
    address: u64,
    length: usize,
) -> anyhow::Result<LayoutReport> {
    anyhow::ensure!(
        (4..=64 * 1024).contains(&length),
        "length must be between 4 and 65536 bytes"
    );
    let mapped = image.read_code_evidence(address, length)?;
    Ok(infer(&mapped.bytes, address))
}
