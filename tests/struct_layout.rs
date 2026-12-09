//! Field-offset inference on hand-assembled A64 words.
//!
//! Every word below is built from its encoding fields, then decoded once with
//! the crate's own A64 decoder (`instruction_window::instructions_at`) so the
//! aggregate is asserted against bytes the decoder accepts as the intended
//! instruction, not against a mnemonic guessed from the field layout.

#[path = "common/native_fixtures.rs"]
mod fixtures;

use zword::instruction_window::{instructions_at, InstructionWindow, WindowStatus};
use zword::struct_layout::{infer, FieldAccess};

/// `ldr|str {b,h,w,x}, [Xn, #imm12]`, unsigned immediate, scaled offset.
fn unsigned_immediate(size: u32, load: bool, imm12: u32, rn: u32, rt: u32) -> u32 {
    (size << 30)
        | (0b111 << 27)
        | (0b01 << 24)
        | ((load as u32) << 22)
        | (imm12 << 10)
        | (rn << 5)
        | rt
}

/// `ldur|stur {b,h,w,x}, [Xn, #imm9]`, unscaled signed offset, no writeback.
fn unscaled(size: u32, load: bool, imm9: u32, rn: u32, rt: u32) -> u32 {
    (size << 30) | (0b111 << 27) | ((load as u32) << 22) | (imm9 << 12) | (rn << 5) | rt
}

/// A minimal AArch64 ELF64 executable: one R+X `PT_LOAD` mapping `code` at
/// 0x1000 from file offset 0x100, entry 0x1000.
fn aarch64_elf(code: &[u8]) -> Vec<u8> {
    fn put16(b: &mut [u8], at: usize, v: u16) {
        b[at..at + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn put32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put64(b: &mut [u8], at: usize, v: u64) {
        b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }
    let mut b = vec![0_u8; 0x100 + code.len()];
    b[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    put16(&mut b, 16, 2); // ET_EXEC
    put16(&mut b, 18, 183); // EM_AARCH64
    put32(&mut b, 20, 1);
    put64(&mut b, 24, 0x1000); // e_entry
    put64(&mut b, 32, 64); // e_phoff
    put16(&mut b, 52, 64); // e_ehsize
    put16(&mut b, 54, 56); // e_phentsize
    put16(&mut b, 56, 1); // e_phnum
    put32(&mut b, 64, 1); // PT_LOAD
    put32(&mut b, 68, 5); // R+X
    put64(&mut b, 72, 0x100); // p_offset
    put64(&mut b, 80, 0x1000); // p_vaddr
    put64(&mut b, 88, 0x1000); // p_paddr
    put64(&mut b, 96, code.len() as u64); // p_filesz
    put64(&mut b, 104, code.len() as u64); // p_memsz
    put64(&mut b, 112, 0x1000); // p_align
    b[0x100..].copy_from_slice(code);
    b
}

/// Decode one word at 0x1000 in a one-instruction image.
fn decode_one(word: u32) -> InstructionWindow {
    let scratch = fixtures::Scratch::new("struct-layout");
    let path = scratch.0.join("one.elf");
    std::fs::write(&path, aarch64_elf(&word.to_le_bytes())).unwrap();
    let image = zword::image::Image::open(&path).unwrap();
    instructions_at(&image, 0x1000, 1).unwrap()
}

/// Self-check a hand-assembled word: the crate's decoder must read it as an
/// AArch64 instruction containing every expected fragment.
fn assert_decodes(word: u32, expected: &[&str]) {
    let window = decode_one(word);
    assert_eq!(window.architecture, "aarch64");
    assert_eq!(
        window.status,
        WindowStatus::Complete,
        "word {word:#010x}: {:?}",
        window.message
    );
    let text = &window.instructions[0].instruction;
    for fragment in expected {
        assert!(
            text.contains(fragment),
            "word {word:#010x} decoded {text:?}, missing {fragment:?}"
        );
    }
}

fn only_layout(report: &zword::struct_layout::LayoutReport) -> (&str, &[FieldAccess]) {
    assert_eq!(report.layouts.len(), 1, "{:?}", report.layouts);
    let layout = &report.layouts[0];
    (layout.base.as_str(), &layout.fields)
}

fn field(offset: u64, width: u8, reads: u32, writes: u32) -> FieldAccess {
    FieldAccess {
        offset,
        width,
        reads,
        writes,
    }
}

#[test]
fn unsigned_immediate_loads_and_stores_scale_their_offset() {
    // ldr x16, [x8, #0x40]
    let ldr_x = unsigned_immediate(0b11, true, 0x40 >> 3, 8, 16);
    assert_decodes(ldr_x, &["ldr x16", "x8", "0x40"]);
    let report = infer(&ldr_x.to_le_bytes(), 0x1000);
    assert_eq!(report.instructions_scanned, 1);
    assert_eq!(only_layout(&report), ("x8", &[field(0x40, 8, 1, 0)][..]));

    // str w2, [x3, #0x18]
    let str_w = unsigned_immediate(0b10, false, 0x18 >> 2, 3, 2);
    assert_decodes(str_w, &["str w2", "x3", "0x18"]);
    let report = infer(&str_w.to_le_bytes(), 0x1000);
    assert_eq!(only_layout(&report), ("x3", &[field(0x18, 4, 0, 1)][..]));

    // ldrb w4, [x5, #0x7]
    let ldrb = unsigned_immediate(0b00, true, 7, 5, 4);
    assert_decodes(ldrb, &["ldrb w4", "x5", "0x7"]);
    let report = infer(&ldrb.to_le_bytes(), 0x1000);
    assert_eq!(only_layout(&report), ("x5", &[field(7, 1, 1, 0)][..]));

    // ldrh w6, [x7, #0x2]
    let ldrh = unsigned_immediate(0b01, true, 0x2 >> 1, 7, 6);
    assert_decodes(ldrh, &["ldrh w6", "x7", "0x2"]);
    let report = infer(&ldrh.to_le_bytes(), 0x1000);
    assert_eq!(only_layout(&report), ("x7", &[field(2, 2, 1, 0)][..]));
}

#[test]
fn unscaled_negative_offset_appears_as_twos_complement() {
    // ldur x9, [x10, #-8]
    let ldur = unscaled(0b11, true, (-8i32 as u32) & 0x1ff, 10, 9);
    assert_decodes(ldur, &["ldur x9", "x10", "-0x8"]);
    let report = infer(&ldur.to_le_bytes(), 0x1000);
    let expected = (-8i64) as u64;
    assert_eq!(
        only_layout(&report),
        ("x10", &[field(expected, 8, 1, 0)][..])
    );
}

#[test]
fn same_offset_read_then_written_merges_into_one_field() {
    let load = unsigned_immediate(0b11, true, 0x10 >> 3, 2, 1);
    let store = unsigned_immediate(0b11, false, 0x10 >> 3, 2, 1);
    assert_decodes(load, &["ldr x1", "x2", "0x10"]);
    assert_decodes(store, &["str x1", "x2", "0x10"]);
    let mut code = Vec::new();
    code.extend_from_slice(&load.to_le_bytes());
    code.extend_from_slice(&store.to_le_bytes());
    let report = infer(&code, 0x1000);
    assert_eq!(report.instructions_scanned, 2);
    assert_eq!(only_layout(&report), ("x2", &[field(0x10, 8, 1, 1)][..]));
}

#[test]
fn base_registers_are_kept_separate_and_fields_sorted_by_offset() {
    let a = unsigned_immediate(0b11, true, 0x40 >> 3, 1, 0);
    let b = unsigned_immediate(0b10, false, 0x18 >> 2, 1, 2);
    let c = unsigned_immediate(0b00, true, 0x8, 1, 3);
    let d = unsigned_immediate(0b11, true, 0, 2, 4);
    let mut code = Vec::new();
    for word in [a, b, c, d] {
        code.extend_from_slice(&word.to_le_bytes());
    }
    let report = infer(&code, 0x1000);
    assert_eq!(report.layouts.len(), 2, "{:?}", report.layouts);
    assert_eq!(report.layouts[0].base, "x1");
    assert_eq!(
        report.layouts[0].fields,
        vec![
            field(0x8, 1, 1, 0),
            field(0x18, 4, 0, 1),
            field(0x40, 8, 1, 0),
        ]
    );
    assert_eq!(report.layouts[1].base, "x2");
    assert_eq!(report.layouts[1].fields, vec![field(0, 8, 1, 0)]);
}

#[test]
fn non_memory_words_are_scanned_but_record_nothing() {
    // nop; add x0, x1, x2
    let mut code = Vec::new();
    for word in [0xD503_201Fu32, 0x8B02_0020u32] {
        code.extend_from_slice(&word.to_le_bytes());
    }
    assert_decodes(0xD503_201F, &["nop"]);
    assert_decodes(0x8B02_0020, &["add x0", "x1", "x2"]);
    let report = infer(&code, 0x1000);
    assert_eq!(report.instructions_scanned, 2);
    assert!(report.layouts.is_empty(), "{:?}", report.layouts);
}

#[test]
fn sp_base_and_writeback_forms_are_not_recorded() {
    // ldr x0, [sp, #0x10]
    let sp = unsigned_immediate(0b11, true, 0x10 >> 3, 31, 0);
    assert_decodes(sp, &["ldr x0", "sp", "0x10"]);
    // ldr x0, [x1], #8  (post-index)
    let post = (0b11 << 30) | (0b111 << 27) | (1 << 22) | (8 << 12) | (0b01 << 10) | (1 << 5);
    // ldr x0, [x1, #8]! (pre-index)
    let pre = (0b11 << 30) | (0b111 << 27) | (1 << 22) | (8 << 12) | (0b11 << 10) | (1 << 5);
    assert_decodes(post, &["ldr x0", "x1"]);
    assert_decodes(pre, &["ldr x0", "x1"]);

    let mut code = Vec::new();
    for word in [sp, post, pre] {
        code.extend_from_slice(&word.to_le_bytes());
    }
    let report = infer(&code, 0x1000);
    assert_eq!(report.instructions_scanned, 3);
    assert!(report.layouts.is_empty(), "{:?}", report.layouts);
}

#[test]
fn empty_buffer_yields_an_empty_report() {
    let report = infer(&[], 0x1000);
    assert!(report.layouts.is_empty());
    assert_eq!(report.instructions_scanned, 0);
}

#[test]
fn instructions_scanned_counts_complete_words_only() {
    let word = unsigned_immediate(0b11, true, 0, 1, 0);
    let mut code = Vec::new();
    for _ in 0..3 {
        code.extend_from_slice(&word.to_le_bytes());
    }
    assert_eq!(infer(&code, 0x1000).instructions_scanned, 3);
    // Two complete words and a trailing partial word: the partial is not a
    // scanned instruction.
    let mut partial = code[..8].to_vec();
    partial.extend_from_slice(&[0xff, 0xff]);
    assert_eq!(infer(&partial, 0x1000).instructions_scanned, 2);
    assert_eq!(infer(&[0xff; 5], 0x1000).instructions_scanned, 1);
}
