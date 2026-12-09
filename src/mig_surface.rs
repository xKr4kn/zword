//! MIG subsystem surface of a userland Mach-O image.
//!
//! `kernelcache` lists MIG subsystems and routines for a kernel collection,
//! but an app or daemon binary carries the same `mig_subsystem` records in
//! `__DATA`/`__DATA_CONST` and no view exposed them. This module decodes
//! those records and names the subsystem and its routines from the image's
//! symbols, or from printable strings the record points at when the image is
//! stripped.
//!
//! The record layout is `<mach/mig.h>`: a `mig_subsystem` header (server
//! pointer, start id, end id, maximum reply size, reserved) followed by
//! `mig_routine_descriptor` rows (implementation, stub, argc, descriptor
//! count, argument descriptor, maximum reply). Only the fields the surface
//! exposes are read; any read outside the supplied bytes rejects the
//! candidate, so a truncated or hostile section cannot produce a record.

use std::{borrow::Cow, collections::BTreeMap};

use anyhow::{anyhow, Result};

use crate::image::Image;
use crate::macho_meta::{pointer_source, MetaSection, PointerSource, PtrRead, MAX_SECTION_BYTES};

/// Routine descriptors kept for one subsystem.
const MAX_ROUTINES: u32 = 4096;
/// Longest accepted subsystem or routine name.
const MAX_NAME_BYTES: usize = 1024;
/// `mig_subsystem` header bytes in a 64-bit image.
const HEADER: usize = 32;
/// `mig_routine_descriptor` bytes in a 64-bit image.
const ROUTINE: usize = 40;
/// Pointer size of the Mach-O images this module reads.
const POINTER: usize = 8;
/// Symbol rows read to name a record.
const MAX_SYMBOL_ROWS: usize = 250_000;

/// One routine of a MIG subsystem.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Routine {
    /// The routine's name, when the stub or implementation resolves.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub name: Option<String>,
    /// The unmarshalling stub's address.
    pub stub_address: u64,
    /// Argument words the stub unmarshals.
    pub argc: u32,
}

/// One `mig_subsystem` record and the routines it dispatches.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Subsystem {
    /// The server routine's name, when it resolves.
    pub name: String,
    /// The record's virtual address (the byte offset for a bare decode).
    pub address: u64,
    pub routines: Vec<Routine>,
}

/// The MIG surface of one image.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Surface {
    pub subsystems: Vec<Subsystem>,
    /// How the records were found and named.
    pub note: &'static str,
}

/// Decode the `mig_subsystem` record at `bytes[at..]`.
///
/// `pointer_size` is 8 for a 64-bit Mach-O and 4 for a 32-bit one. `resolve`
/// names an address: the subsystem is named from its server routine and each
/// routine from its stub (or its implementation when the stub does not
/// resolve). A record whose name does not resolve to a printable string, or
/// whose fields do not fit in `bytes`, returns `None`.
///
/// `Subsystem::address` is `at`; [`scan`] replaces it with the record's
/// virtual address.
pub fn decode_subsystem(
    bytes: &[u8],
    at: usize,
    pointer_size: usize,
    resolve: impl Fn(u64) -> Option<String>,
) -> Option<Subsystem> {
    let (header, stride) = match pointer_size {
        8 => (HEADER, ROUTINE),
        4 => (20, 24),
        _ => return None,
    };
    let server = read_uint(bytes, at, pointer_size)?;
    let start = read_u32(bytes, at.checked_add(pointer_size)?)?;
    let end = read_u32(bytes, at.checked_add(pointer_size + 4)?)?;
    let _max_size = read_u32(bytes, at.checked_add(pointer_size + 8)?)?;
    // `reserved` is the header's last word; the 64-bit layout pads the four
    // bytes after `maxsize` so the word stays pointer-aligned.
    let reserved = read_uint(bytes, at.checked_add(header - pointer_size)?, pointer_size)?;
    if reserved != 0 {
        return None;
    }
    let count = end.checked_sub(start)?;
    if count == 0 || count > MAX_ROUTINES {
        return None;
    }
    let routines_len = (count as usize).checked_mul(stride)?;
    let record_end = at.checked_add(header)?.checked_add(routines_len)?;
    if record_end > bytes.len() {
        return None;
    }
    let name = resolve(server)?;
    if !printable(&name) {
        return None;
    }
    let mut routines = Vec::with_capacity(count as usize);
    for index in 0..count as usize {
        let base = at
            .checked_add(header)?
            .checked_add(index.checked_mul(stride)?)?;
        let implementation = read_uint(bytes, base, pointer_size)?;
        let stub = read_uint(bytes, base.checked_add(pointer_size)?, pointer_size)?;
        let argc = read_u32(bytes, base.checked_add(2 * pointer_size)?)?;
        if implementation == 0 && stub == 0 {
            return None;
        }
        let routine_name = resolve(stub)
            .or_else(|| resolve(implementation))
            .filter(|name| printable(name));
        routines.push(Routine {
            name: routine_name,
            stub_address: stub,
            argc,
        });
    }
    Some(Subsystem {
        name,
        address: at as u64,
        routines,
    })
}

/// Decode the MIG surface of a Mach-O image.
///
/// Every `__const`/`__data` section of the `__DATA`, `__AUTH` and `__TEXT`
/// segments is walked at pointer alignment. A candidate whose header fields
/// bound a routine array inside the section and whose server routine names a
/// printable string is kept. Names come from the image's symbols first, then
/// from a printable NUL-terminated string at the resolved address.
pub fn scan(image: &Image) -> Result<Surface> {
    const NOTE: &str = "candidates decoded from __DATA/__const records; names from symbols, then printable strings";
    if image.info.format != "macho" {
        return Ok(Surface {
            subsystems: Vec::new(),
            note: "not a Mach-O image; no MIG subsystem records",
        });
    }
    let metadata = crate::macho_meta_query::read_image(image)
        .map_err(|error| anyhow!("reading Mach-O metadata: {error}"))?;
    let Some(metadata) = metadata else {
        return Ok(Surface {
            subsystems: Vec::new(),
            note: NOTE,
        });
    };
    let fixups = image.macho_fixups();
    let pointers = pointer_source(&metadata.meta, fixups.as_deref());
    let symbols = symbol_names(image);
    let mut subsystems = Vec::new();
    for section in metadata
        .meta
        .sections
        .iter()
        .filter(|section| record_section(section))
    {
        let Some(data) = section_bytes(image, section) else {
            continue;
        };
        let limit = data.len().saturating_sub(HEADER);
        let mut at = 0;
        while at <= limit {
            match candidate(
                &data,
                at,
                section.address,
                pointers.as_ref(),
                &symbols,
                image,
            ) {
                Some(subsystem) => {
                    let span = HEADER + subsystem.routines.len() * ROUTINE;
                    at += span.max(POINTER);
                    subsystems.push(subsystem);
                }
                None => at += POINTER,
            }
        }
    }
    Ok(Surface {
        subsystems,
        note: NOTE,
    })
}

/// Try one pointer-aligned candidate in a section.
fn candidate(
    data: &[u8],
    at: usize,
    section_address: u64,
    pointers: &dyn PointerSource,
    symbols: &BTreeMap<u64, String>,
    image: &Image,
) -> Option<Subsystem> {
    let start = read_u32(data, at.checked_add(POINTER)?)?;
    let end = read_u32(data, at.checked_add(POINTER + 4)?)?;
    let count = end.checked_sub(start)?;
    if count == 0 || count > MAX_ROUTINES {
        return None;
    }
    let span = HEADER.checked_add((count as usize).checked_mul(ROUTINE)?)?;
    let window = data.get(at..at.checked_add(span)?)?;
    let address = section_address.checked_add(at as u64)?;
    // The section bytes are the stored pointers. Decode the three pointer
    // fields of each candidate through the image's fixups before decoding
    // the record, so a chained-fixup image yields VM addresses.
    let mut decoded = window.to_vec();
    write_pointer(
        &mut decoded,
        0,
        resolve_pointer(pointers, address, window, 0),
    );
    for index in 0..count as usize {
        let base = HEADER + index * ROUTINE;
        let implementation = address.checked_add(base as u64)?;
        let stub = implementation.checked_add(POINTER as u64)?;
        write_pointer(
            &mut decoded,
            base,
            resolve_pointer(pointers, implementation, window, base),
        );
        write_pointer(
            &mut decoded,
            base + POINTER,
            resolve_pointer(pointers, stub, window, base + POINTER),
        );
    }
    let resolve = |address: u64| -> Option<String> {
        symbols
            .get(&address)
            .cloned()
            .or_else(|| read_string(image, address))
    };
    let mut subsystem = decode_subsystem(&decoded, 0, POINTER, resolve)?;
    subsystem.address = address;
    Some(subsystem)
}

/// A pointer slot's target, falling back to its stored bytes when the image's
/// fixups do not decode it.
fn resolve_pointer(pointers: &dyn PointerSource, address: u64, raw: &[u8], offset: usize) -> u64 {
    match pointers.read_ptr(address) {
        PtrRead::Target { address, .. } => address,
        PtrRead::Null => 0,
        _ => read_uint(raw, offset, POINTER).unwrap_or(0),
    }
}

fn write_pointer(bytes: &mut [u8], at: usize, value: u64) {
    if let Some(slot) = at.checked_add(8).and_then(|end| bytes.get_mut(at..end)) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

/// The section's bytes: the metadata copy when one was made, otherwise the
/// mapped file bytes read in bounded chunks.
fn section_bytes<'a>(image: &Image, section: &'a MetaSection) -> Option<Cow<'a, [u8]>> {
    if let Some(data) = &section.data {
        return Some(Cow::Borrowed(data.as_slice()));
    }
    const CHUNK: u64 = 4096;
    let size = section.size.min(MAX_SECTION_BYTES);
    let mut out = Vec::with_capacity(usize::try_from(size).ok()?);
    let mut at = 0;
    while at < size {
        let length = (size - at).min(CHUNK);
        let mapped = image
            .read_mapped_bytes(section.address.checked_add(at)?, length as usize)
            .ok()?;
        out.extend_from_slice(&mapped.bytes);
        at += length;
    }
    Some(Cow::Owned(out))
}

/// Sections that can hold a `mig_subsystem` record.
fn record_section(section: &MetaSection) -> bool {
    matches!(section.name.as_str(), "__const" | "__data")
        && (section.segment.starts_with("__DATA")
            || section.segment.starts_with("__AUTH")
            || section.segment == "__TEXT")
}

/// Function symbols by address, for naming a record.
fn symbol_names(image: &Image) -> BTreeMap<u64, String> {
    image
        .macho_discovery_metadata(MAX_SYMBOL_ROWS)
        .ok()
        .flatten()
        .map(|discovery| {
            discovery
                .symbols
                .entries
                .into_iter()
                .filter_map(|(address, symbol)| symbol.name.map(|name| (address, name)))
                .collect()
        })
        .unwrap_or_default()
}

/// A printable NUL-terminated string at `address`, when the image maps one.
fn read_string(image: &Image, address: u64) -> Option<String> {
    let bytes = image
        .read_mapped_prefix(address, MAX_NAME_BYTES)
        .ok()?
        .bytes;
    let end = bytes.iter().position(|&byte| byte == 0)?;
    let text = std::str::from_utf8(&bytes[..end]).ok()?;
    printable(text).then(|| text.to_owned())
}

fn printable(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME_BYTES
        && name.bytes().all(|byte| (0x20..=0x7e).contains(&byte))
}

fn read_uint(bytes: &[u8], at: usize, width: usize) -> Option<u64> {
    let end = at.checked_add(width)?;
    match width {
        8 => Some(u64::from_le_bytes(bytes.get(at..end)?.try_into().ok()?)),
        4 => Some(u64::from(u32::from_le_bytes(
            bytes.get(at..end)?.try_into().ok()?,
        ))),
        _ => None,
    }
}

fn read_u32(bytes: &[u8], at: usize) -> Option<u32> {
    let end = at.checked_add(4)?;
    Some(u32::from_le_bytes(bytes.get(at..end)?.try_into().ok()?))
}
