//! Graph-free direct-branch scanning.
//!
//! The recovered function graph is partial by construction: a call site whose
//! containing function was never discovered is invisible to `callers`, and
//! tools that open an image through the navigation layer refuse container
//! views outright. This module answers "which instructions branch to this
//! address" from the code bytes alone, so the answer does not depend on
//! discovery, on a completed sweep, or on a supported container format.

use anyhow::{Result, ensure};

use crate::function_index::executable_ranges;
use crate::image::Image;

/// The kind of direct transfer an instruction makes.
///
/// A `Call` returns to the instruction after it; a `Jump` does not. A caller
/// list that cannot tell them apart cannot say whether a site is a call or a
/// tail transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchKind {
    /// A direct call: A64 `BL`.
    Call,
    /// A direct unconditional branch: A64 `B`.
    Jump,
}

/// One direct branch instruction and where it transfers control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BranchSite {
    /// Address of the branch instruction itself.
    pub address: u64,
    /// Absolute address the branch transfers to.
    pub target: u64,
    /// Whether the transfer is a call or a jump.
    pub kind: BranchKind,
}

/// `B` and `BL` share these six high bits; bit 31 selects `BL`.
const BRANCH_MASK: u32 = 0xfc00_0000;
const B_OPCODE: u32 = 0x1400_0000;
const BL_OPCODE: u32 = 0x9400_0000;
/// `B`/`BL` carry a signed 26-bit word offset.
const IMM26_MASK: u32 = 0x03ff_ffff;

/// Scan `code`, mapped at `base`, for the direct branches that transfer to
/// `target`.
///
/// The answer comes from the bytes alone: no function index, sweep or graph
/// artifact is consulted, so a call site in an undiscovered function is still
/// reported. Instructions are decoded at a 4-byte stride from `base`, which
/// need not itself be word-aligned; the trailing 0 to 3 bytes that do not
/// fill a word are ignored.
///
/// Out of scope in this version: conditional branches (`B.cond`, `CBZ`,
/// `TBZ`), indirect transfers (`BR`, `BLR`, `RET`) and ADRP+ADD+BR thunks
/// name their destination through a condition or a register, so a byte-level
/// scan cannot resolve them. Embedded data is not distinguished from code: a
/// word that happens to encode `B` or `BL` is reported.
pub fn scan_direct_branches(code: &[u8], base: u64, target: u64) -> Vec<BranchSite> {
    scan(code, base, |site| site.target == target)
}

/// Scan `code`, mapped at `base`, for every direct `B` and `BL` it contains.
///
/// Each site carries its own absolute target, so one pass answers "what does
/// this range branch to" for a caller that later matches many addresses. The
/// decoding boundary is the same as [`scan_direct_branches`].
pub fn scan_direct_branches_all(code: &[u8], base: u64) -> Vec<BranchSite> {
    scan(code, base, |_| true)
}

/// Decode words at a 4-byte stride and keep the sites `keep` accepts.
///
/// `base` need not be word-aligned: the instruction address of word `i` is
/// `base + 4 * i`. The displacement is added with wrapping arithmetic, so a
/// target that leaves the address space wraps rather than panicking.
fn scan(code: &[u8], base: u64, mut keep: impl FnMut(&BranchSite) -> bool) -> Vec<BranchSite> {
    let mut sites = Vec::new();
    for (index, bytes) in code.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let kind = match word & BRANCH_MASK {
            B_OPCODE => BranchKind::Jump,
            BL_OPCODE => BranchKind::Call,
            _ => continue,
        };
        let address = base.wrapping_add((index as u64) * 4);
        let displacement = sign_extend(word & IMM26_MASK, 26) * 4;
        let site = BranchSite {
            address,
            target: address.wrapping_add_signed(displacement),
            kind,
        };
        if keep(&site) {
            sites.push(site);
        }
    }
    sites
}

/// Sign-extend the low `bits` of `value` into a signed 64-bit integer.
fn sign_extend(value: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((u64::from(value) << shift) as i64) >> shift
}

/// Result of scanning every executable range of an image.
#[derive(Debug)]
pub struct ScanReport {
    /// Branch sites in ascending address order.
    pub sites: Vec<BranchSite>,
    /// Executable ranges walked.
    pub ranges: usize,
    /// Bytes decoded.
    pub bytes: u64,
    /// True when `max_sites` stopped the scan before the last range.
    pub truncated: bool,
}

/// Scan every executable range of `image` for direct branches.
///
/// With `target` set only branches to that address are kept; with `None` every
/// direct `B` and `BL` is returned. Reads go through the verified code reader,
/// so an encrypted or unbacked range is skipped rather than guessed, and the
/// scan stops at `max_sites` with `truncated` set. Ranges come from the
/// image's executable segments, so a kernel collection or a fileset view is
/// scanned exactly like a plain Mach-O.
pub fn scan_image(image: &Image, target: Option<u64>, max_sites: usize) -> Result<ScanReport> {
    ensure!(max_sites > 0, "max_sites must be at least 1");
    let ranges = executable_ranges(image);
    let mut sites = Vec::new();
    let mut bytes = 0_u64;
    let mut truncated = false;
    'ranges: for (start, end) in &ranges {
        let mut address = *start;
        while address < *end {
            let remaining = (*end).saturating_sub(address).min(64 * 1024) as usize;
            let Ok(mapped) = image.read_code_evidence(address, remaining) else {
                break;
            };
            if mapped.bytes.is_empty() {
                break;
            }
            let found = match target {
                Some(target) => scan_direct_branches(&mapped.bytes, address, target),
                None => scan_direct_branches_all(&mapped.bytes, address),
            };
            bytes += mapped.bytes.len() as u64;
            sites.extend(found);
            if sites.len() >= max_sites {
                sites.truncate(max_sites);
                truncated = true;
                break 'ranges;
            }
            address += mapped.bytes.len() as u64;
        }
    }
    Ok(ScanReport {
        sites,
        ranges: ranges.len(),
        bytes,
        truncated,
    })
}
