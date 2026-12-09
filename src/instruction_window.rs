//! Bounded, linear inspection of an executable byte range. The caller supplies
//! the instruction boundary. Decoding neither follows branches nor proves that
//! an executable mapping contains code at every address.

use anyhow::{Context, Result, ensure};
use iced_x86::{FlowControl, Mnemonic, OpCodeOperandKind, OpKind};
use serde::Serialize;

use crate::{
    analysis::{DecodedInstruction, InstructionDecoder, InstructionSet, hex, observed_arm_mode},
    decompile::{
        callees::{CalleeNames, NameSource},
        calls::CalleeSource,
    },
    image::{Image, MappedBytes},
};

pub const MAX_INSTRUCTION_COUNT: usize = 64;
/// Bytes of a target's name one row carries, so that 64 rows of long
/// demangled names stay a bounded reply.
pub const MAX_NAME_BYTES: usize = 160;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowStatus {
    Complete,
    Partial,
    Unsupported,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowReason {
    UnsupportedArchitecture,
    UnknownArmMode,
    UnalignedAddress,
    OutsideAddressSpace,
    NotExecutable,
    EncryptedRange,
    EndOfCodeRange,
    UndecodedInstruction,
    ReadFailed,
}

#[derive(Debug, Serialize)]
pub struct InstructionWindow {
    pub status: WindowStatus,
    pub address: String,
    pub format: String,
    pub architecture: String,
    pub requested_count: usize,
    pub decode_start: &'static str,
    pub instructions: Vec<Instruction>,
    /// Only returned when the next instruction decoded in the same bounded
    /// mapping. It does not certify coverage beyond that instruction.
    pub next_address: Option<String>,
    /// Explains why the requested count or a continuation is unavailable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<WindowReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub undecoded: Option<ObservedBytes>,
    /// In an ARM64X image: the code map row that chose the decoder.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code_architecture: Option<crate::discovery::CodeArchitectureEvidence>,
}

#[derive(Debug, Serialize)]
pub struct Instruction {
    #[serde(flatten)]
    pub observed: ObservedBytes,
    /// Decoder output for the observed bytes at the given address.
    pub instruction: String,
    /// Explicit integer immediates from the instruction encoding, currently x86 only.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub immediates: Vec<InstructionImmediate>,
    /// The absolute address a direct branch or call transfers to, or a
    /// PC-relative operand forms or reads. Computed from this row's bytes
    /// and address alone, so it is as observed as the bytes. Absent when the
    /// instruction has no such operand (a register or stack operand, an
    /// indirect transfer through a register).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_kind: Option<TargetKind>,
    /// The instruction has a direct operand of `target_kind`, but adding
    /// its displacement to this row's address leaves the address space
    /// (below zero or past its top). A processor would wrap the sum; the
    /// wrapped value is no address of this image, so `target` is absent and
    /// no name is looked up.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub target_wraps: bool,
    /// A name that starts exactly at `target` (see [`name_targets`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_name: Option<String>,
    /// The table of the file `target_name` was read from.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_name_source: Option<&'static str>,
    /// `target_name` is only the first [`MAX_NAME_BYTES`] of the name.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub target_name_truncated: bool,
    /// Set instead of `target_name_source` when zword inferred the name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_name_inferred_from: Option<String>,
    /// AArch64 only: the address this `add` or load/store forms from the
    /// page of the `adrp` in the row above and its own low 12 bits. Derived
    /// from the two rows (`resolved_from`), and true only when this row runs
    /// after that `adrp`: a branch that lands on this row is not seen.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved: Option<String>,
    /// This row pairs with the `adrp` above, but the page plus its low 12
    /// bits passes the top of the address space: `resolved` is absent.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub resolved_wraps: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_from: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_name_source: Option<&'static str>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub resolved_name_truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_name_inferred_from: Option<String>,
    #[serde(skip)]
    target_value: Option<(u64, TargetKind)>,
    #[serde(skip)]
    resolved_value: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct InstructionImmediate {
    /// Zero-based index in the decoder's operand order.
    pub operand_index: u8,
    /// Exact decimal string: an unsigned bit pattern, or a signed value at
    /// `width_bits` when the instruction sign-extends `encoded_width_bits`.
    pub decimal: String,
    pub width_bits: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoded_width_bits: Option<u8>,
}

/// What the instruction does with its `target`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetKind {
    /// A direct call to `target`.
    Call,
    /// A direct jump or conditional branch to `target`.
    Branch,
    /// The instruction forms the address `target` (`adr`, `lea [rip+d]`).
    Address,
    /// AArch64 `adrp`: `target` is a 4 KiB page base, not yet an address.
    Page,
    /// The instruction reads, writes, calls or jumps through memory at
    /// `target` (an x86-64 RIP-relative operand, an AArch64 literal load).
    Memory,
}

#[derive(Debug, Serialize)]
pub struct ObservedBytes {
    pub address: String,
    pub bytes: String,
    pub size: usize,
    pub source_index: u32,
    /// Absolute offset in this image's backing file for source_index.
    pub file_offset: u64,
}

impl ObservedBytes {
    fn at(mapped: &MappedBytes, offset: usize, size: usize) -> Self {
        Self {
            address: format!("0x{:x}", mapped.address + offset as u64),
            bytes: hex(&mapped.bytes[offset..offset + size]),
            size,
            source_index: mapped.source_index,
            file_offset: mapped.file_offset + offset as u64,
        }
    }
}

impl InstructionWindow {
    fn stop(
        mut self,
        status: WindowStatus,
        reason: WindowReason,
        message: impl Into<String>,
    ) -> Self {
        self.status = status;
        self.reason = Some(reason);
        self.message = Some(message.into());
        self
    }
}

/// Decode up to count instructions from the executable bytes in image.
///
/// Read provenance describes the opened backing file. Use the original image
/// or a view of original bytes to compare with an external disassembler. A
/// synthetic object layout would have provenance in its synthetic backing.
/// A complete response means the requested window decoded, even when no safe
/// continuation exists. No function index or graph artifact is consulted.
pub fn instructions_at(image: &Image, address: u64, count: usize) -> Result<InstructionWindow> {
    decode_window(image, address, count, false)
}

/// Largest number of instructions [`before_start`] accepts.
pub const MAX_INSTRUCTION_BEFORE: usize = 64;

/// Where a window must start to include instructions before `address`.
pub enum BeforeStart {
    /// The window starts at `address` and carries `before` preceding rows.
    Start { address: u64, before: usize },
    /// The instruction set has no fixed instruction width, so stepping
    /// backwards is ambiguous (x86, Thumb, compressed RISC-V, Xtensa, or a
    /// Power ISA with prefixed 8-byte instructions). The caller should decode
    /// forward from a known start instead of guessing.
    UnsupportedWidth,
}

/// Compute the start address for a window that includes up to `before`
/// instructions ahead of `address`.
///
/// Stepping backwards is only exact for a fixed-width instruction set, so the
/// walk stops at the first address that is not file-backed executable memory
/// and reports how many instructions it actually moved back.
pub fn before_start(image: &Image, address: u64, before: usize) -> Result<BeforeStart> {
    ensure!(
        before <= MAX_INSTRUCTION_BEFORE,
        "before must be between 0 and {MAX_INSTRUCTION_BEFORE}"
    );
    if before == 0 {
        return Ok(BeforeStart::Start { address, before: 0 });
    }
    let Some(isa) = InstructionSet::for_image(image) else {
        return Ok(BeforeStart::UnsupportedWidth);
    };
    let Some(width) = fixed_instruction_bytes(isa) else {
        return Ok(BeforeStart::UnsupportedWidth);
    };
    let mut start = address;
    let mut moved = 0;
    while moved < before {
        let Some(previous) = start.checked_sub(width as u64) else {
            break;
        };
        if !image.is_executable_address(previous) {
            break;
        }
        start = previous;
        moved += 1;
    }
    Ok(BeforeStart::Start {
        address: start,
        before: moved,
    })
}

/// The instruction width for instruction sets where every instruction is the
/// same size, so an address can be stepped backwards exactly.
fn fixed_instruction_bytes(isa: InstructionSet) -> Option<usize> {
    match isa {
        InstructionSet::Aarch64
        | InstructionSet::Arm32(crate::arm32::ArmMode::Arm)
        | InstructionSet::MipsI
        | InstructionSet::R5900
        | InstructionSet::Cell(_)
        | InstructionSet::Mips(_)
        | InstructionSet::Sparc(_) => Some(4),
        InstructionSet::X86
        | InstructionSet::X86_32
        | InstructionSet::Arm32(crate::arm32::ArmMode::Thumb)
        | InstructionSet::Riscv(_)
        | InstructionSet::Power(_)
        | InstructionSet::Avr
        | InstructionSet::Xtensa => None,
    }
}

/// Decode a bounded instruction window with optional exact integer immediates.
pub fn decode_window(
    image: &Image,
    address: u64,
    count: usize,
    include_immediates: bool,
) -> Result<InstructionWindow> {
    use WindowReason::*;
    use WindowStatus::*;

    ensure!(
        (1..=MAX_INSTRUCTION_COUNT).contains(&count),
        "instruction count must be between 1 and {MAX_INSTRUCTION_COUNT}"
    );
    let mut window = InstructionWindow {
        status: Complete,
        address: format!("0x{address:x}"),
        format: image.info.format.clone(),
        architecture: image.info.architecture.clone(),
        requested_count: count,
        decode_start: "caller_supplied_address",
        instructions: Vec::new(),
        next_address: None,
        reason: None,
        message: None,
        undecoded: None,
        code_architecture: None,
    };
    let hybrid = (image.info.format == "pe" && image.info.architecture == "aarch64")
        .then(|| image.pe_hybrid())
        .flatten()
        .filter(|hybrid| hybrid.kind == crate::image::pe_hybrid::HybridKind::Arm64x);
    let (isa, bound) = if let Some(hybrid) = hybrid {
        // An ARM64X image: the code map row at the address chooses.
        let Some(row) = hybrid.range_at(address) else {
            return Ok(window.stop(
                Unsupported,
                UnsupportedArchitecture,
                "The ARM64X code map declares no instruction set at this address.",
            ));
        };
        window.code_architecture = Some(crate::discovery::CodeArchitectureEvidence::of(row));
        let isa = if row.architecture.is_arm64() {
            InstructionSet::Aarch64
        } else {
            window.architecture = "x86_64".to_owned();
            InstructionSet::X86
        };
        (isa, hybrid.run_end(address))
    } else if image.info.architecture == "arm"
        && (image.is_arm32_elf() || image.info.format == "macho")
    {
        let Some(mode) = observed_arm_mode(image, address) else {
            return Ok(window.stop(
                Unsupported,
                UnknownArmMode,
                "No verified ARM or Thumb instruction mode at this address.",
            ));
        };
        let bound = if image.info.format == "macho" {
            image.armv7_macho_entry_window().map(|(_, end)| end)
        } else {
            image.arm32_mode_boundary(address)
        };
        (InstructionSet::Arm32(mode), bound)
    } else if let Some(isa) = InstructionSet::for_image(image) {
        (isa, None)
    } else {
        return Ok(window.stop(
            Unsupported,
            UnsupportedArchitecture,
            "No native instruction decoder or supported code mapping for this image.",
        ));
    };
    let upper = isa.address_space_end().min(bound.unwrap_or(u64::MAX));
    if address >= upper {
        return Ok(window.stop(
            Unsupported,
            OutsideAddressSpace,
            "Address is outside the selected instruction mode or address space.",
        ));
    }
    if !isa.is_aligned(address) {
        return Ok(window.stop(
            Unsupported,
            UnalignedAddress,
            "Address is not aligned for the selected instruction decoder.",
        ));
    }
    if let Some(encryption) = image.encryption_at(address) {
        return Ok(window.stop(
            Unsupported,
            EncryptedRange,
            encryption.target_message(address),
        ));
    }
    if !image.is_executable_address(address) {
        return Ok(window.stop(
            Unsupported,
            NotExecutable,
            "Address is outside file-backed executable memory.",
        ));
    }

    let max_width = isa.max_instruction_bytes();
    // A one-instruction lookahead prevents pagination into a gap, ciphertext,
    // a different ARM mode or bytes the decoder does not recognize.
    let byte_limit =
        ((count + 1) * max_width).min(usize::try_from(upper - address).unwrap_or(usize::MAX));
    let mapped = match read_verified_code(image, address, byte_limit) {
        Ok(mapped) => mapped,
        Err(error) => return Ok(window.stop(Failed, ReadFailed, format!("{error:#}"))),
    };
    window.instructions.reserve(count);
    let mut decoder = InstructionDecoder::new(isa, &mapped.bytes, address);
    let mut formatter = None;
    // The register and page of an `adrp` in the row just pushed.
    let mut pair: Option<(u32, u64)> = None;
    let mut offset = 0;
    while offset < mapped.bytes.len() {
        let instruction = decoder.decode();
        let remaining = mapped.bytes.len() - offset;
        let Some(size) = decoded_size(&instruction, remaining) else {
            // The decoder's rejected bytes remain evidence, without a
            // fabricated operand or an inferred instruction boundary.
            let size = instruction.len().max(1).min(remaining);
            let status = if window.instructions.len() == count {
                Complete
            } else {
                window.undecoded = Some(ObservedBytes::at(&mapped, offset, size));
                Partial
            };
            return Ok(window.stop(
                status,
                UndecodedInstruction,
                "The next bytes are unrecognized or end inside an instruction.",
            ));
        };
        if window.instructions.len() == count {
            window.next_address = Some(format!("0x{:x}", mapped.address + offset as u64));
            return Ok(window);
        }
        let rest = &mapped.bytes[offset..];
        let direct = direct_target(&instruction, mapped.address + offset as u64, rest);
        let target_kind = direct.map(|(_, kind)| kind);
        let target_wraps = matches!(direct, Some((None, _)));
        let target_value = direct.and_then(|(target, kind)| Some((target?, kind)));
        let paired = pair
            .take()
            .and_then(|(register, page)| aarch64_pair(&instruction, rest, register, page));
        let resolved_wraps = matches!(paired, Some(None));
        let resolved_value = paired.flatten();
        if let Some((page, TargetKind::Page)) = target_value {
            pair = aarch64_word(&instruction, rest).map(|word| (word & 31, page));
        }
        window.instructions.push(Instruction {
            observed: ObservedBytes::at(&mapped, offset, size),
            instruction: instruction.text(&mut formatter),
            immediates: if include_immediates {
                instruction_immediates(&decoder, &instruction)
            } else {
                Vec::new()
            },
            target: target_value.map(|(target, _)| format!("0x{target:x}")),
            target_kind,
            target_wraps,
            target_name: None,
            target_name_source: None,
            target_name_truncated: false,
            target_name_inferred_from: None,
            resolved: resolved_value.map(|address| format!("0x{address:x}")),
            resolved_wraps,
            resolved_from: resolved_value.map(|_| "adrp_pair"),
            resolved_name: None,
            resolved_name_source: None,
            resolved_name_truncated: false,
            resolved_name_inferred_from: None,
            target_value,
            resolved_value,
        });
        offset += size;
    }

    let status = if window.instructions.len() == count {
        Complete
    } else {
        Partial
    };
    Ok(window.stop(
        status,
        EndOfCodeRange,
        "The bounded file-backed executable range ended.",
    ))
}

impl InstructionWindow {
    /// Whether any row has an address a name could start at.
    pub fn has_nameable_targets(&self) -> bool {
        self.instructions.iter().any(|row| {
            row.resolved_value.is_some()
                || matches!(row.target_value, Some((_, kind)) if kind != TargetKind::Page)
        })
    }
}

/// Add the name that starts exactly at each row's `target` (and `resolved`)
/// from the names decompilation prints for call targets: symbol tables,
/// exports, import stubs and slots, Go's function table and Objective-C or
/// Swift metadata. A name read from a table carries `target_name_source`; a
/// name zword inferred carries `target_name_inferred_from` instead. A page
/// base (`adrp`) is not an address and is never named. Nothing is decoded or
/// discovered here: an address without a row in those tables stays unnamed,
/// which is not evidence that nothing is there.
pub fn name_targets(window: &mut InstructionWindow, names: &CalleeNames) {
    for row in &mut window.instructions {
        if let Some((target, kind)) = row.target_value
            && let Some(found) = name_at(names, target, kind)
        {
            row.target_name_truncated = found.truncated;
            row.target_name = Some(found.name);
            row.target_name_source = found.source;
            row.target_name_inferred_from = found.inferred_from;
        }
        if let Some(address) = row.resolved_value
            && let Some(found) = name_at(names, address, TargetKind::Address)
        {
            row.resolved_name_truncated = found.truncated;
            row.resolved_name = Some(found.name);
            row.resolved_name_source = found.source;
            row.resolved_name_inferred_from = found.inferred_from;
        }
    }
}

/// `target_name_inferred_from` of a target named as MSVC's stack-cookie check.
pub const STACK_COOKIE_CHECK_EVIDENCE: &str = "stack_cookie_check_call";

/// `xor rcx, rsp` and `xor rcx, rbp` in both encodings: the cookie the
/// function loaded, scrambled with its frame, as the check's first argument.
const COOKIE_SCRAMBLES: [&str; 4] = ["4833cc", "4831e1", "4833cd", "4831e9"];

/// Name the unnamed local targets that are MSVC's `__security_check_cookie`:
/// those in `known` (call targets a decompilation of this binary took to be
/// the check, `onecall::stack_cookie_check_targets`) and, in x86-64 PE code
/// (`x64_pe`), a direct call whose row directly follows `xor rcx, rsp` (or
/// `rbp`), the same shape the decompiler recognises. The name is inferred
/// from that shape, so rows carry `target_name_inferred_from` and no
/// `target_name_source`. Returns the targets named.
pub fn name_stack_cookie_checks(
    window: &mut InstructionWindow,
    known: &std::collections::BTreeSet<u64>,
    x64_pe: bool,
) -> std::collections::BTreeSet<u64> {
    let mut checks = known.clone();
    if x64_pe {
        for pair in window.instructions.windows(2) {
            if let Some((target, TargetKind::Call)) = pair[1].target_value
                && pair[1].target_name.is_none()
                && COOKIE_SCRAMBLES.contains(&pair[0].observed.bytes.as_str())
            {
                checks.insert(target);
            }
        }
    }
    let mut named = std::collections::BTreeSet::new();
    for row in &mut window.instructions {
        if let Some((target, TargetKind::Call | TargetKind::Branch)) = row.target_value
            && row.target_name.is_none()
            && checks.contains(&target)
        {
            row.target_name = Some(crate::decompile::calls::SECURITY_CHECK_COOKIE.to_owned());
            row.target_name_source = None;
            row.target_name_inferred_from = Some(STACK_COOKIE_CHECK_EVIDENCE.to_owned());
            named.insert(target);
        }
    }
    named
}

/// The longest prefix of a name within [`MAX_NAME_BYTES`].
fn bounded_name(name: &str) -> &str {
    let mut end = name.len().min(MAX_NAME_BYTES);
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    &name[..end]
}

struct FoundName {
    name: String,
    truncated: bool,
    source: Option<&'static str>,
    inferred_from: Option<String>,
}

fn name_at(names: &CalleeNames, address: u64, kind: TargetKind) -> Option<FoundName> {
    let observed = |name: &str, source| FoundName {
        name: bounded_name(name).to_owned(),
        truncated: name.len() > MAX_NAME_BYTES,
        source: Some(source),
        inferred_from: None,
    };
    let inferred = |name: &str, from: String| FoundName {
        name: bounded_name(name).to_owned(),
        truncated: name.len() > MAX_NAME_BYTES,
        source: None,
        inferred_from: Some(from),
    };
    let function = || {
        let (name, source) = names.function(address)?;
        Some(match source {
            NameSource::GoRuntime => observed(name, "go_runtime_function"),
            NameSource::Symbol | NameSource::LocalSymbol => observed(name, "symbol"),
            NameSource::Export => observed(name, "pe_export"),
            NameSource::LoadConfig => observed(name, "pe_load_config"),
            NameSource::ImportStub => observed(name, "import_stub"),
            NameSource::ImportSlot => observed(name, "import_table"),
            NameSource::ObjcMetadata => observed(name, "objc_swift_metadata"),
            // The jump is decoded; that the start is only a thunk is not.
            NameSource::JumpThunk => inferred(name, "jump_thunk".to_owned()),
            NameSource::Identified | NameSource::VtableSlot | NameSource::EntryArgument => {
                inferred(
                    name,
                    names
                        .name_evidence(address)
                        .unwrap_or_else(|| "code_pattern".to_owned()),
                )
            }
        })
    };
    let data = || {
        names
            .slot(address)
            .map(|name| observed(name, "import_table"))
            .or_else(|| {
                names
                    .data_name(address)
                    .map(|name| observed(&name, "symbol"))
            })
    };
    match kind {
        TargetKind::Page => None,
        TargetKind::Call | TargetKind::Branch => function(),
        TargetKind::Address => function().or_else(data),
        TargetKind::Memory => data().or_else(function),
    }
}

/// The absolute address a direct transfer or PC-relative operand of one
/// decoded instruction names. `bytes` starts at the instruction.
///
/// The address is `None` when the instruction has such an operand but its
/// arithmetic leaves the address space (see [`Instruction::target_wraps`]).
fn direct_target(
    instruction: &DecodedInstruction,
    address: u64,
    bytes: &[u8],
) -> Option<(Option<u64>, TargetKind)> {
    if let Some(word) = aarch64_word(instruction, bytes) {
        return aarch64_target(address, word);
    }
    if let DecodedInstruction::X86(x86) = instruction {
        // Only 64-bit code adds to a 64-bit address. In 32-bit code a
        // displacement that wraps 2^32 is how a far address is reached, and
        // an EIP-relative operand is cut to 32 bits by definition: both are
        // the address the instruction names.
        let long = x86.code_size() == iced_x86::CodeSize::Code64;
        if x86.is_ip_rel_memory_operand() {
            let kind = if x86.mnemonic() == Mnemonic::Lea {
                TargetKind::Address
            } else {
                TargetKind::Memory
            };
            let target = x86.ip_rel_memory_address();
            let checked = long && x86.memory_base() == iced_x86::Register::RIP;
            let reached = !checked || x86_in_reach(address, target);
            return Some((reached.then_some(target), kind));
        }
        let kind = match instruction.flow()? {
            FlowControl::Call => TargetKind::Call,
            FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch => TargetKind::Branch,
            _ => return None,
        };
        let target = instruction.direct_target(address)?;
        let checked = long && x86.op0_kind() == iced_x86::OpKind::NearBranch64;
        let reached = !checked || x86_in_reach(address, target);
        return Some((reached.then_some(target), kind));
    }
    let kind = match instruction.flow()? {
        FlowControl::Call => TargetKind::Call,
        FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch => TargetKind::Branch,
        _ => return None,
    };
    Some((Some(instruction.direct_target(address)?), kind))
}

/// Whether an x86 relative `target` is one its instruction at `address`
/// reaches without wrapping. The decoder adds a displacement of at most 32
/// signed bits to the end of an instruction of at most 15 bytes with
/// wrapping arithmetic, so an unwrapped target lies within 2^31 + 15 bytes
/// of the instruction; a wrapped one is almost the whole address space
/// away.
fn x86_in_reach(address: u64, target: u64) -> bool {
    target.abs_diff(address) <= (1 << 31) + 15
}

/// The little-endian word of a decoded AArch64 instruction.
fn aarch64_word(instruction: &DecodedInstruction, bytes: &[u8]) -> Option<u32> {
    if !matches!(instruction, DecodedInstruction::Aarch64(Ok(_), 4)) {
        return None;
    }
    Some(u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?))
}

fn sign_extend(value: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((u64::from(value) << shift) as i64) >> shift
}

/// The PC-relative target an A64 instruction word encodes at `address`
/// (Arm ARM C4.1: branches, PC-relative addressing, literal loads).
fn aarch64_target(address: u64, word: u32) -> Option<(Option<u64>, TargetKind)> {
    let imm26 = || sign_extend(word & 0x03ff_ffff, 26) * 4;
    let imm19 = || sign_extend((word >> 5) & 0x7_ffff, 19) * 4;
    let imm14 = || sign_extend((word >> 5) & 0x3fff, 14) * 4;
    let imm21 = || sign_extend((((word >> 5) & 0x7_ffff) << 2) | ((word >> 29) & 3), 21);
    let (base, offset, kind) = if word & 0xfc00_0000 == 0x9400_0000 {
        (address, imm26(), TargetKind::Call)
    } else if word & 0xfc00_0000 == 0x1400_0000 {
        (address, imm26(), TargetKind::Branch)
    } else if word & 0xff00_0000 == 0x5400_0000 || word & 0x7e00_0000 == 0x3400_0000 {
        // b.cond and bc.cond; cbz and cbnz.
        (address, imm19(), TargetKind::Branch)
    } else if word & 0x7e00_0000 == 0x3600_0000 {
        // tbz and tbnz.
        (address, imm14(), TargetKind::Branch)
    } else if word & 0x9f00_0000 == 0x1000_0000 {
        (address, imm21(), TargetKind::Address)
    } else if word & 0x9f00_0000 == 0x9000_0000 {
        (address & !0xfff, imm21() << 12, TargetKind::Page)
    } else if word & 0x3b00_0000 == 0x1800_0000 {
        // ldr, ldrsw and prfm from a literal, integer or SIMD.
        (address, imm19(), TargetKind::Memory)
    } else {
        return None;
    };
    // None when the sum leaves the address space: the instruction then
    // names no address, and the row says so instead of printing the wrap.
    Some((base.checked_add_signed(offset), kind))
}

/// The address an instruction forms from `register`, which the `adrp`
/// directly before it set to `page`: `add xd, xn, #imm12` (unshifted) or a
/// load/store `[xn, #imm12]` with an unsigned scaled offset.
///
/// `Some(None)` when the row pairs but the sum passes the top of the address
/// space.
fn aarch64_pair(
    instruction: &DecodedInstruction,
    bytes: &[u8],
    register: u32,
    page: u64,
) -> Option<Option<u64>> {
    aarch64_low12(aarch64_word(instruction, bytes)?, register).map(|low| page.checked_add(low))
}

fn aarch64_low12(word: u32, register: u32) -> Option<u64> {
    if register == 31 || (word >> 5) & 31 != register {
        return None;
    }
    let imm12 = u64::from((word >> 10) & 0xfff);
    if word & 0xffc0_0000 == 0x9100_0000 {
        Some(imm12)
    } else if word & 0x3b00_0000 == 0x3900_0000 {
        let size = word >> 30;
        // A 128-bit SIMD access: V set, size 00, opc 1x.
        let scale = if word & 0x0480_0000 == 0x0480_0000 && size == 0 {
            4
        } else {
            size
        };
        Some(imm12 << scale)
    } else {
        None
    }
}

fn decoded_size(instruction: &DecodedInstruction, remaining: usize) -> Option<usize> {
    let size = instruction.len();
    (size > 0 && size <= remaining && instruction.flow().is_some()).then_some(size)
}

fn instruction_immediates(
    decoder: &InstructionDecoder<'_>,
    instruction: &DecodedInstruction,
) -> Vec<InstructionImmediate> {
    let (InstructionDecoder::X86(decoder), DecodedInstruction::X86(instruction)) =
        (decoder, instruction)
    else {
        return Vec::new();
    };
    let offsets = decoder.get_constant_offsets(instruction);
    if !offsets.has_immediate() {
        return Vec::new();
    }

    instruction
        .op_kinds()
        .enumerate()
        .filter_map(|(index, kind)| {
            let operand = index as u32;
            let signed_width_bits = match kind {
                OpKind::Immediate8to16 => Some(16),
                OpKind::Immediate8to32 => Some(32),
                OpKind::Immediate8to64 | OpKind::Immediate32to64 => Some(64),
                OpKind::Immediate8
                    if instruction.op_code().op_kind(operand) == OpCodeOperandKind::imm4_m2z =>
                {
                    return None;
                }
                OpKind::Immediate8
                | OpKind::Immediate8_2nd
                | OpKind::Immediate16
                | OpKind::Immediate32
                | OpKind::Immediate64 => None,
                _ => return None,
            };
            let encoded_bytes = if kind == OpKind::Immediate8_2nd {
                offsets.immediate_size2()
            } else {
                offsets.immediate_size()
            };
            if encoded_bytes == 0 {
                return None;
            }

            let encoded_width_bits = (encoded_bytes * 8) as u8;
            let value = instruction.immediate(operand);
            Some(InstructionImmediate {
                operand_index: index as u8,
                decimal: match signed_width_bits {
                    Some(_) => (value as i64).to_string(),
                    None => value.to_string(),
                },
                width_bits: signed_width_bits.unwrap_or(encoded_width_bits),
                encoded_width_bits: signed_width_bits.map(|_| encoded_width_bits),
            })
        })
        .collect()
}

fn read_verified_code(image: &Image, address: u64, byte_limit: usize) -> Result<MappedBytes> {
    // The code reader caps the range at executable backing and encryption
    // boundaries. The mapped reader independently rejects conflicting
    // mappings and unsupported backing, and yields raw source offsets.
    let mapped = image.read_code_evidence(address, byte_limit)?;
    let verified = image
        .read_mapped_bytes(address, mapped.bytes.len())
        .context("verifying the executable byte mapping")?;
    ensure!(
        mapped == verified,
        "the executable byte mapping is inconsistent"
    );
    Ok(verified)
}

#[cfg(test)]
mod tests {
    use std::{fs, path::Path, sync::Arc};

    use super::*;

    const ENTRY: u64 = 0x400000;
    const OFFSET: usize = 0x1000;

    fn elf(machine: u16, code: &[u8]) -> Image {
        elf_at(machine, ENTRY, code)
    }

    /// As [`elf`], mapped at `entry`.
    fn elf_at(machine: u16, entry: u64, code: &[u8]) -> Image {
        let mut bytes = vec![0; OFFSET];
        bytes[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        bytes[16..18].copy_from_slice(&2u16.to_le_bytes());
        bytes[18..20].copy_from_slice(&machine.to_le_bytes());
        bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
        bytes[24..32].copy_from_slice(&entry.to_le_bytes());
        bytes[32..40].copy_from_slice(&64u64.to_le_bytes());
        bytes[52..54].copy_from_slice(&64u16.to_le_bytes());
        bytes[54..56].copy_from_slice(&56u16.to_le_bytes());
        bytes[56..58].copy_from_slice(&1u16.to_le_bytes());
        bytes[64..68].copy_from_slice(&1u32.to_le_bytes());
        bytes[68..72].copy_from_slice(&5u32.to_le_bytes());
        bytes[72..80].copy_from_slice(&(OFFSET as u64).to_le_bytes());
        bytes[80..88].copy_from_slice(&entry.to_le_bytes());
        bytes[88..96].copy_from_slice(&entry.to_le_bytes());
        bytes[96..104].copy_from_slice(&(code.len() as u64).to_le_bytes());
        bytes[104..112].copy_from_slice(&(code.len() as u64).to_le_bytes());
        bytes[112..120].copy_from_slice(&(OFFSET as u64).to_le_bytes());
        bytes.extend_from_slice(code);
        Image::open_snapshot_bytes(Path::new("sectionless.elf"), Arc::from(bytes)).unwrap()
    }

    #[test]
    fn reads_x86_from_supplied_boundary_and_proves_continuation() {
        let image = elf(62, &[0x31, 0xc0, 0xc3]);
        let page = instructions_at(&image, ENTRY, 1).unwrap();
        assert_eq!(page.status, WindowStatus::Complete);
        assert_eq!(page.next_address.as_deref(), Some("0x400002"));
        let row = &page.instructions[0];
        assert_eq!(&row.observed.bytes, "31c0");
        assert_eq!(row.observed.address, "0x400000");
        assert_eq!(row.observed.source_index, 0);
        assert_eq!(row.observed.file_offset, OFFSET as u64);
        assert_eq!(row.observed.size, 2);
        assert!(row.instruction.starts_with("xor"));

        let tail = instructions_at(&image, ENTRY + 2, 2).unwrap();
        assert_eq!(tail.status, WindowStatus::Partial);
        assert_eq!(tail.reason, Some(WindowReason::EndOfCodeRange));
        assert_eq!(tail.instructions[0].observed.bytes, "c3");
        assert!(tail.next_address.is_none());
    }

    #[test]
    fn a_target_that_wraps_the_address_space_is_not_printed_as_an_address() {
        // Finding 2-L16. AArch64 at 0x1000: `b .-0x2000` and
        // `adrp x0, .-0x2000`, both below address zero.
        let b = (0x1400_0000_u32 | (((-0x2000_i32 / 4) as u32) & 0x03ff_ffff)).to_le_bytes();
        // adrp x0 with a page offset of -2 pages: immlo = 2, immhi = -1.
        let adrp = (0x9000_0000_u32 | (2 << 29) | (0x7_ffff << 5)).to_le_bytes();
        // add x0, x0, #0x10
        let add = 0x9100_4000_u32.to_le_bytes();
        let code = [b, adrp, add].concat();
        let image = elf_at(183, 0x1000, &code);
        let page = instructions_at(&image, 0x1000, 3).unwrap();
        assert_eq!(page.instructions.len(), 3);
        for row in &page.instructions[..2] {
            assert!(row.target.is_none(), "{row:?}");
            assert!(row.target_name.is_none(), "{row:?}");
        }
        assert!(page.instructions[2].resolved.is_none());
        let json = serde_json::to_value(&page).unwrap();
        assert_eq!(json["instructions"][0]["target_wraps"], true, "{json}");
        assert_eq!(json["instructions"][0]["target_kind"], "branch");
        assert_eq!(json["instructions"][1]["target_wraps"], true, "{json}");
        // An ordinary branch is unchanged and carries no mark.
        let image = elf(183, &0x1400_0002_u32.to_le_bytes());
        let page = instructions_at(&image, ENTRY, 1).unwrap();
        assert_eq!(page.instructions[0].target.as_deref(), Some("0x400008"));
        let json = serde_json::to_value(&page).unwrap();
        assert!(json["instructions"][0].get("target_wraps").is_none());
    }

    #[test]
    fn rejects_bad_alignment_and_does_not_guess_undecoded_operands() {
        let image = elf(183, &[0xc0, 0x03, 0x5f, 0xd6]);
        let bad = instructions_at(&image, ENTRY + 1, 1).unwrap();
        assert_eq!(bad.status, WindowStatus::Unsupported);
        assert_eq!(bad.reason, Some(WindowReason::UnalignedAddress));
        assert!(bad.instructions.is_empty());
        let too_far = instructions_at(&image, ENTRY + 4, 1).unwrap();
        assert_eq!(too_far.reason, Some(WindowReason::NotExecutable));
        assert!(instructions_at(&image, ENTRY, 0).is_err());
        assert!(instructions_at(&image, ENTRY, MAX_INSTRUCTION_COUNT + 1).is_err());

        let truncated = elf(62, &[0x90, 0x0f]);
        let page = instructions_at(&truncated, ENTRY, 2).unwrap();
        assert_eq!(page.status, WindowStatus::Partial);
        assert_eq!(page.reason, Some(WindowReason::UndecodedInstruction));
        assert!(page.next_address.is_none());
        assert_eq!(page.instructions.len(), 1);
        assert_eq!(page.undecoded.unwrap().bytes, "0f");
        let first = instructions_at(&truncated, ENTRY, 1).unwrap();
        assert_eq!(first.status, WindowStatus::Complete);
        assert!(first.next_address.is_none());
        assert!(first.undecoded.is_none());
    }

    #[test]
    fn refuses_conflicting_virtual_address_mappings() {
        let mut image = elf(62, &[0x90, 0xc3, 0x90]);
        let mut overlap = image.info.segments[0].clone();
        overlap.file_offset += 1;
        overlap.file_size -= 1;
        overlap.memory_size -= 1;
        image.info.segments.push(overlap);

        let page = instructions_at(&image, ENTRY, 1).unwrap();
        assert_eq!(page.status, WindowStatus::Failed);
        assert_eq!(page.reason, Some(WindowReason::ReadFailed));
        assert!(page.instructions.is_empty());
    }

    #[test]
    fn pe_and_macho_windows_match_original_files() {
        let project = Path::new(env!("CARGO_MANIFEST_DIR"));
        for (relative, architecture, address) in [
            ("tests/fixtures/types/pdb/t64.exe", "x86_64", None),
            (
                "tests/fixtures/macho_fixups/lld-arm64-chained.dylib",
                "aarch64",
                Some(0x450),
            ),
        ] {
            let path = project.join(relative);
            let image = Image::open(&path).unwrap();
            let bytes = fs::read(&path).unwrap();
            let address = address.or(image.info.entry).unwrap();
            let report = instructions_at(&image, address, 2).unwrap();
            assert_eq!(report.architecture, architecture);
            assert_eq!(report.status, WindowStatus::Complete, "{report:?}");
            for row in &report.instructions {
                let original = row.observed.file_offset as usize;
                assert_eq!(
                    row.observed.bytes,
                    hex(&bytes[original..original + row.observed.size])
                );
            }
        }
    }

    #[test]
    fn aarch64_target_arithmetic_covers_both_directions() {
        use TargetKind::*;
        let at = |address, word| match aarch64_target(address, word) {
            Some((Some(target), kind)) => Some((target, kind)),
            Some((None, kind)) => panic!("{kind:?} at {address:#x} wraps"),
            None => None,
        };
        // bl +12, bl -8, b -4.
        assert_eq!(at(0x1000, 0x9400_0003), Some((0x100c, Call)));
        assert_eq!(at(0x1000, 0x97ff_fffe), Some((0xff8, Call)));
        assert_eq!(at(0x1000, 0x17ff_ffff), Some((0xffc, Branch)));
        // The widest reach: +-128 MiB.
        assert_eq!(at(0x1000_0000, 0x9600_0000), Some((0x800_0000, Call)));
        assert_eq!(at(0x1000_0000, 0x95ff_ffff), Some((0x17ff_fffc, Call)));
        // b.le +0x28, b.ne -4.
        assert_eq!(at(0x1000, 0x5400_014d), Some((0x1028, Branch)));
        assert_eq!(at(0x1000, 0x54ff_ffe1), Some((0xffc, Branch)));
        // cbz x0, +8; cbnz w3, -8.
        assert_eq!(at(0x1000, 0xb400_0040), Some((0x1008, Branch)));
        assert_eq!(at(0x1000, 0x35ff_ffc3), Some((0xff8, Branch)));
        // tbz w0, #0, +0x10; tbnz w0, #0, -4.
        assert_eq!(at(0x1000, 0x3600_0080), Some((0x1010, Branch)));
        assert_eq!(at(0x1000, 0x3707_ffe0), Some((0xffc, Branch)));
        // adr x0, -1 and adr x0, +5 keep byte precision.
        assert_eq!(at(0x1000, 0x70ff_ffe0), Some((0xfff, Address)));
        assert_eq!(at(0x1000, 0x3000_0020), Some((0x1005, Address)));
        // adrp x1, +0x324000 is relative to the page of the instruction,
        // not to the instruction; adrp x0, -0x1000.
        assert_eq!(at(0x1_0000_3a4c, 0x9000_1921), Some((0x1_0032_7000, Page)));
        assert_eq!(at(0x1_0000_3a4c, 0xf0ff_ffe0), Some((0x1_0000_2000, Page)));
        // ldr x0, +16 (literal).
        assert_eq!(at(0x1000, 0x5800_0080), Some((0x1010, Memory)));
        // ret; add x1, x1, #0x123.
        assert_eq!(at(0x1000, 0xd65f_03c0), None);
        assert_eq!(at(0x1000, 0x9104_8c21), None);
        // A sum that leaves the address space names no address: bl +4 at
        // the top, b -8 at 4, adrp -1 page in page zero.
        assert_eq!(
            aarch64_target(u64::MAX - 3, 0x9400_0001),
            Some((None, Call))
        );
        assert_eq!(aarch64_target(4, 0x17ff_fffe), Some((None, Branch)));
        assert_eq!(aarch64_target(0x10, 0xf0ff_ffe0), Some((None, Page)));
        // The last address below the top is still one.
        assert_eq!(at(u64::MAX - 7, 0x9400_0001), Some((u64::MAX - 3, Call)));
        assert_eq!(at(4, 0x17ff_ffff), Some((0, Branch)));

        // x86-64: a displacement reaches 2^31 + 15 bytes at most; a target
        // further away is a wrapped sum.
        assert!(x86_in_reach(0x40_0000, 0x40_0005));
        assert!(x86_in_reach(0x1_0000_0000, 0x8000_0005));
        assert!(!x86_in_reach(0x1000, u64::MAX - 0xfff));
        assert!(!x86_in_reach(u64::MAX - 0xf, 0x20));

        // The low 12 bits an adrp pair completes with.
        assert_eq!(aarch64_low12(0x9104_8c21, 1), Some(0x123));
        assert_eq!(aarch64_low12(0x9104_8c21, 2), None);
        // add x1, x1, #1, lsl #12 is not a low-12 completion.
        assert_eq!(aarch64_low12(0x9140_0421, 1), None);
        // ldr x2, [x1, #16]; ldr w2, [x1, #8]; ldrb w2, [x1, #2].
        assert_eq!(aarch64_low12(0xf940_0822, 1), Some(16));
        assert_eq!(aarch64_low12(0xb940_0822, 1), Some(8));
        assert_eq!(aarch64_low12(0x3940_0822, 1), Some(2));
        // ldr q0, [x1, #32]; str d0, [x1, #16].
        assert_eq!(aarch64_low12(0x3dc0_0820, 1), Some(32));
        assert_eq!(aarch64_low12(0xfd00_0820, 1), Some(16));
        // sp is never an adrp destination.
        assert_eq!(aarch64_low12(0x9100_43ff, 31), None);

        let long = "\u{e9}".repeat(MAX_NAME_BYTES);
        assert_eq!(bounded_name(&long).len(), MAX_NAME_BYTES);
        assert_eq!(bounded_name(&format!("a{long}")).len(), MAX_NAME_BYTES - 1);
        assert_eq!(bounded_name("main"), "main");
    }

    fn rows(image: &Image, count: usize) -> Vec<serde_json::Value> {
        let page = instructions_at(image, ENTRY, count).unwrap();
        assert_eq!(page.status, WindowStatus::Complete, "{page:?}");
        let value = serde_json::to_value(&page).unwrap();
        value["instructions"].as_array().unwrap().clone()
    }

    #[test]
    fn x86_rows_carry_exact_explicit_immediates() {
        let image = elf(
            62,
            &[
                0xbf, 0xb5, 0x01, 0x00, 0x00, // mov edi, 0x1b5
                0x48, 0x83, 0xc0, 0x80, // add rax, -128
                0x48, 0xb8, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                0xff, // mov rax, u64::MAX
                0xc8, 0x34, 0x12, 0x05, // enter 0x1234, 5
                0xd1, 0xe0, // shl eax, 1 (implicit)
                0xeb, 0xfe, // jmp to this instruction
            ],
        );
        assert!(rows(&image, 1)[0].get("immediates").is_none());
        let page = decode_window(&image, ENTRY, 6, true).unwrap();
        assert_eq!(page.status, WindowStatus::Complete, "{page:?}");
        let value = serde_json::to_value(&page).unwrap();
        let rows = value["instructions"].as_array().unwrap();
        assert_eq!(rows[0]["bytes"], "bfb5010000");
        assert_eq!(
            rows[0]["immediates"],
            serde_json::json!([{"operand_index": 1, "decimal": "437", "width_bits": 32}])
        );
        assert_eq!(
            rows[1]["immediates"],
            serde_json::json!([{
                "operand_index": 1,
                "decimal": "-128",
                "width_bits": 64,
                "encoded_width_bits": 8
            }])
        );
        assert_eq!(
            rows[2]["immediates"],
            serde_json::json!([{
                "operand_index": 1, "decimal": "18446744073709551615", "width_bits": 64
            }])
        );
        assert_eq!(
            rows[3]["immediates"],
            serde_json::json!([
                {"operand_index": 0, "decimal": "4660", "width_bits": 16},
                {"operand_index": 1, "decimal": "5", "width_bits": 8}
            ])
        );
        assert!(rows[4].get("immediates").is_none());
        assert!(rows[5].get("immediates").is_none());
        assert_eq!(rows[5]["target"], rows[5]["address"]);
    }

    #[test]
    fn x86_rows_carry_absolute_targets_and_omit_absent_ones() {
        let image = elf(
            62,
            &[
                0xe8, 0xfb, 0xff, 0xff, 0xff, // call 0x400000 (backward)
                0x74, 0x02, // je 0x400009
                0xeb, 0xf7, // jmp 0x400000 (backward)
                0x48, 0x8d, 0x05, 0xf0, 0xff, 0xff, 0xff, // lea rax, [rip-0x10]
                0xff, 0x15, 0x00, 0x10, 0x00, 0x00, // call [rip+0x1000]
                0x48, 0x8b, 0x05, 0xf9, 0xff, 0xff, 0xff, // mov rax, [rip-7]
                0xff, 0xd0, // call rax
                0x48, 0x89, 0xc8, // mov rax, rcx
                0xc3, 0x90,
            ],
        );
        let rows = rows(&image, 9);
        let expect = [
            (Some("0x400000"), Some("call")),
            (Some("0x400009"), Some("branch")),
            (Some("0x400000"), Some("branch")),
            (Some("0x400000"), Some("address")),
            (Some("0x401016"), Some("memory")),
            (Some("0x400016"), Some("memory")),
            (None, None),
            (None, None),
            (None, None),
        ];
        for (row, (target, kind)) in rows.iter().zip(expect) {
            assert_eq!(row.get("target").and_then(|v| v.as_str()), target, "{row}");
            assert_eq!(row.get("target_kind").and_then(|v| v.as_str()), kind);
            // No null noise, and no private fields.
            let keys = row.as_object().unwrap();
            assert_eq!(keys.len(), if target.is_some() { 8 } else { 6 }, "{row}");
        }
    }

    #[test]
    fn a_stack_cookie_check_target_is_named_as_inferred() {
        let code = [
            0x48, 0x8b, 0x4c, 0x24, 0x20, // mov rcx, [rsp+0x20]
            0x48, 0x33, 0xcc, // xor rcx, rsp
            0xe8, 0x07, 0x00, 0x00, 0x00, // call ENTRY+20
            0xe9, 0x02, 0x00, 0x00, 0x00, // jmp ENTRY+20
            0x90, 0x90, 0xc3, 0x90,
        ];
        let image = elf(62, &code);
        let target = ENTRY + 20;
        let named = |known: &[u64], x64_pe| {
            let mut window = instructions_at(&image, ENTRY, 7).unwrap();
            let set =
                name_stack_cookie_checks(&mut window, &known.iter().copied().collect(), x64_pe);
            (set, serde_json::to_value(&window).unwrap())
        };
        let (set, json) = named(&[], true);
        assert_eq!(set.into_iter().collect::<Vec<_>>(), [target]);
        for index in [2, 3] {
            let row = &json["instructions"][index];
            assert_eq!(row["target_name"], "__security_check_cookie", "{row}");
            assert_eq!(
                row["target_name_inferred_from"],
                STACK_COOKIE_CHECK_EVIDENCE
            );
            assert!(row.get("target_name_source").is_none(), "{row}");
        }
        // Outside x86-64 PE code only a decompilation's recognition counts.
        let (set, json) = named(&[], false);
        assert!(set.is_empty());
        assert!(json["instructions"][2].get("target_name").is_none());
        let (set, json) = named(&[target], false);
        assert_eq!(set.len(), 1);
        assert_eq!(
            json["instructions"][3]["target_name"],
            "__security_check_cookie"
        );
        // Only targets some row reaches are reported as named.
        let (set, _) = named(&[ENTRY + 21], true);
        assert!(set.contains(&target) && !set.contains(&(ENTRY + 21)));
    }

    #[test]
    fn aarch64_rows_resolve_an_adrp_pair_only_on_the_same_register() {
        let words: [u32; 8] = [
            0xb000_0001, // adrp x1, +0x1000
            0x9104_8c21, // add x1, x1, #0x123
            0x9104_8c21, // add x1, x1, #0x123: the adrp is two rows up
            0x9000_0002, // adrp x2, +0
            0xf940_0823, // ldr x3, [x1, #16]: another register
            0x97ff_fffb, // bl ENTRY
            0xd65f_03c0, // ret
            0xd503_201f, // nop
        ];
        let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let rows = rows(&elf(183, &code), 7);
        assert_eq!(rows[0]["target"], "0x401000");
        assert_eq!(rows[0]["target_kind"], "page");
        assert_eq!(rows[1]["resolved"], "0x401123");
        assert_eq!(rows[1]["resolved_from"], "adrp_pair");
        assert!(rows[1].get("target").is_none());
        for index in [2, 4, 6] {
            let row = rows[index].as_object().unwrap();
            assert_eq!(row.len(), 6, "{row:?}");
        }
        assert_eq!(rows[3]["target"], "0x400000");
        assert_eq!(rows[5]["target"], "0x400000");
        assert_eq!(rows[5]["target_kind"], "call");
        // The decoder's own PC-relative operand agrees for every row but
        // adrp, whose operand is relative to the page.
        assert_eq!(rows[5]["instruction"], "bl $-0x14");
    }
}
