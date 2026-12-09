//! External symbol tables (`addr name` kallsyms dumps) with prologue
//! verification.
//!
//! A symbol file is a claim, not evidence: a dump taken from a stripped kernel
//! lists string addresses and data alongside real function entries. A name is
//! accepted only when the bytes at its address decode as a function entry for
//! the image's architecture, and the rest stay unverified instead of being
//! bound to whatever function happens to contain the address.

use std::collections::HashSet;

use serde::Serialize;

/// One `<hex address> <name>` row of an external symbol file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Symbol {
    pub address: u64,
    pub name: String,
}

/// What one parse kept and dropped.
///
/// A dump repeats addresses (aliases and merged entries) and interleaves
/// non-symbol lines; both counts are reported so a caller can tell a short
/// file from a malformed one instead of trusting the row count alone.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParseReport {
    pub symbols: Vec<Symbol>,
    /// Lines whose address was already kept; the first name wins.
    pub duplicates: usize,
    /// Non-blank lines without both a hex address and a name.
    pub skipped: usize,
}

/// Parse an `addr name` dump, keeping the first row for each address.
///
/// Blank lines are tolerated, an address may carry a `0x` prefix, and the
/// name is everything after the first run of whitespace (names with spaces
/// survive). A line that does not start with a hex address is skipped: the
/// address is the only part that must be unambiguous.
pub fn parse(text: &str) -> Vec<Symbol> {
    parse_report(text).symbols
}

/// As [`parse`], with the counts of repeated and skipped lines.
pub fn parse_report(text: &str) -> ParseReport {
    // A dump line is an address and a name. Sizing the two tables from the
    // text length keeps a 23k-line dump from regrowing both a dozen times;
    // a short or padded input only over-reserves.
    let mut report = ParseReport {
        symbols: Vec::with_capacity(text.len() / 32 + 1),
        duplicates: 0,
        skipped: 0,
    };
    let mut seen = HashSet::with_capacity(report.symbols.capacity());
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some(split) = line.find(|c: char| c.is_ascii_whitespace()) else {
            report.skipped += 1;
            continue;
        };
        let name = line[split..].trim_start();
        if name.is_empty() {
            report.skipped += 1;
            continue;
        }
        let digits = &line[..split];
        let digits = digits
            .strip_prefix("0x")
            .or_else(|| digits.strip_prefix("0X"))
            .unwrap_or(digits);
        let Ok(address) = u64::from_str_radix(digits, 16) else {
            report.skipped += 1;
            continue;
        };
        if !seen.insert(address) {
            report.duplicates += 1;
            continue;
        }
        report.symbols.push(Symbol {
            address,
            name: name.to_owned(),
        });
    }
    report
}

/// How far one symbol can be trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryState {
    /// The bytes at the address decode as a function entry.
    Entry,
    /// The address names a string, data, or the middle of a function.
    Unverified,
}

/// A symbol with the evidence for its state.
///
/// The evidence is a fixed label, so a list of 23k rows costs no allocation
/// for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VerifiedSymbol {
    pub symbol: Symbol,
    pub state: EntryState,
    pub evidence: &'static str,
}

/// Classify each symbol by the four bytes at its address.
///
/// `probe` reads the first four bytes of the image at an address; it is a
/// closure so the caller decides how bytes are fetched (file, cache, test
/// table). Every symbol is returned in input order: a name that fails
/// verification is reported as [`EntryState::Unverified`], never dropped, so
/// a caller can still show the file's claim next to the code.
pub fn verify(symbols: Vec<Symbol>, probe: impl Fn(u64) -> Option<[u8; 4]>) -> Vec<VerifiedSymbol> {
    symbols
        .into_iter()
        .map(|symbol| match probe(symbol.address) {
            None => VerifiedSymbol {
                symbol,
                state: EntryState::Unverified,
                evidence: "no bytes at address",
            },
            Some(bytes) => match entry_evidence(bytes) {
                Some(evidence) => VerifiedSymbol {
                    symbol,
                    state: EntryState::Entry,
                    evidence,
                },
                None => VerifiedSymbol {
                    symbol,
                    state: EntryState::Unverified,
                    evidence: "not a function entry",
                },
            },
        })
        .collect()
}

// AArch64: `pacibsp`, `paciasp`, a frame setup, or a branch stub.
const PACIBSP: u32 = 0xd503_237f;
const PACIASP: u32 = 0xd503_233f;
/// `sub sp, sp, #imm{, lsl #12}`: sf=1 op=1 S=0 100010, Rn=Rd=31.
const SUB_SP_MASK: u32 = 0xff80_03ff;
const SUB_SP: u32 = 0xd100_03ff;
/// `stp x29, x30, [sp, #imm]!`: 64-bit pre-indexed store pair.
const STP_FRAME_MASK: u32 = 0xffc0_7fff;
const STP_FRAME: u32 = 0xa980_7bfd;
/// `b` / `bl` immediate.
const BRANCH_MASK: u32 = 0xfc00_0000;
const B: u32 = 0x1400_0000;
const BL: u32 = 0x9400_0000;
/// ARM32 `stmdb sp!, {..., lr}`: condition 1110, 100 P=1 U=0 S=0 W=1 L=0,
/// register list with bit 14 (LR) set.
const ARM32_PUSH_MASK: u32 = 0xffff_4000;
const ARM32_PUSH_LR: u32 = 0xe92d_4000;

/// The label of the entry encoding `bytes` holds, or `None`.
///
/// The probe gives no architecture, so every family is tried. A word that
/// two families both accept is still an entry for both (an AArch64 `bl`
/// whose bytes happen to be an ARM32 push is a branch either way), which is
/// the strongest claim four bytes alone support.
fn entry_evidence(bytes: [u8; 4]) -> Option<&'static str> {
    let word = u32::from_le_bytes(bytes);
    if word == PACIBSP {
        return Some("aarch64 pacibsp");
    }
    if word == PACIASP {
        return Some("aarch64 paciasp");
    }
    if word & SUB_SP_MASK == SUB_SP {
        return Some("aarch64 sub sp frame");
    }
    if word & STP_FRAME_MASK == STP_FRAME {
        return Some("aarch64 stp x29, x30 frame");
    }
    if word & BRANCH_MASK == B || word & BRANCH_MASK == BL {
        return Some("aarch64 branch stub");
    }
    if bytes[0] == 0x55 {
        return Some("x86-64 push rbp");
    }
    if bytes == [0xf3, 0x0f, 0x1e, 0xfa] {
        return Some("x86-64 endbr64");
    }
    if bytes[0] == 0x48 && bytes[1] == 0x83 && bytes[2] == 0xec {
        return Some("x86-64 sub rsp");
    }
    if bytes[0] == 0x48 && bytes[1] == 0x81 && bytes[2] == 0xec {
        return Some("x86-64 sub rsp");
    }
    if word & ARM32_PUSH_MASK == ARM32_PUSH_LR {
        return Some("arm32 push lr");
    }
    None
}

/// Verify `symbols` against the bytes of `image`.
///
/// The probe reads through the verified code reader, so an address in an
/// encrypted or unbacked range has no bytes and stays unverified rather than
/// being bound to the function that happens to contain it.
pub fn verify_image(image: &crate::image::Image, symbols: Vec<Symbol>) -> Vec<VerifiedSymbol> {
    verify(symbols, |address| {
        image
            .read_code_evidence(address, 4)
            .ok()
            .and_then(|mapped| <[u8; 4]>::try_from(mapped.bytes.get(..4)?).ok())
    })
}
