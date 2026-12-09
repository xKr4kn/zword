//! MIG subsystem surface: the hand-built `mig_subsystem` record (a
//! `mig_subsystem` header and `mig_routine_descriptor` rows from
//! `<mach/mig.h>`) and a thin Mach-O whose `__DATA_CONST,__const` section
//! holds one such record. Expected offsets and addresses are the values
//! written into the fixtures, not output of the decoder.

#[path = "common/native_fixtures.rs"]
mod fixtures;
#[path = "objc_builder.rs"]
mod objc_builder;

use fixtures::Scratch;
use objc_builder::{
    MachO, BASE, CPU_TYPE_X86_64, S_ATTR_PURE_INSTRUCTIONS, S_ATTR_SOME_INSTRUCTIONS,
    S_CSTRING_LITERALS,
};
use zword::image::Image;
use zword::mig_surface::{decode_subsystem, scan};

/// String offsets in the hand-built buffer.
const NAME: usize = 0x200;
const ALPHA: usize = 0x210;
const BETA: usize = 0x220;
const GAMMA: usize = 0x230;

fn put(bytes: &mut [u8], at: usize, value: &[u8]) {
    bytes[at..at + value.len()].copy_from_slice(value);
}

fn u32_at(bytes: &mut [u8], at: usize, value: u32) {
    put(bytes, at, &value.to_le_bytes());
}

fn u64_at(bytes: &mut [u8], at: usize, value: u64) {
    put(bytes, at, &value.to_le_bytes());
}

/// A 64-bit `mig_subsystem`: server at 0, start at 8, end at 12, maxsize at
/// 16, reserved at 24, routine rows at 32 (40 bytes each: impl at 0, stub at
/// 8, argc at 16).
fn record_buffer() -> Vec<u8> {
    let mut bytes = vec![0_u8; 0x300];
    put(&mut bytes, NAME, b"com.example.mig\0");
    put(&mut bytes, ALPHA, b"routine.alpha\0");
    put(&mut bytes, BETA, b"routine.beta\0");
    put(&mut bytes, GAMMA, b"routine.gamma\0");
    u64_at(&mut bytes, 0, NAME as u64);
    u32_at(&mut bytes, 8, 0x10);
    u32_at(&mut bytes, 12, 0x13);
    u32_at(&mut bytes, 16, 0x100);
    // Routine 0: implementation 0, stub at ALPHA, argc 3.
    u64_at(&mut bytes, 40, ALPHA as u64);
    u32_at(&mut bytes, 48, 3);
    // Routine 1: implementation 0, stub at BETA, argc 0.
    u64_at(&mut bytes, 80, BETA as u64);
    // Routine 2: implementation 0, stub at GAMMA, argc 7.
    u64_at(&mut bytes, 120, GAMMA as u64);
    u32_at(&mut bytes, 128, 7);
    bytes
}

fn resolve_in(bytes: &[u8]) -> impl Fn(u64) -> Option<String> + '_ {
    move |address| {
        let tail = bytes.get(address as usize..)?;
        let end = tail.iter().position(|&byte| byte == 0)?;
        std::str::from_utf8(&tail[..end]).ok().map(str::to_owned)
    }
}

#[test]
fn decodes_a_hand_built_subsystem() {
    let bytes = record_buffer();
    let subsystem = decode_subsystem(&bytes, 0, 8, resolve_in(&bytes)).expect("record decodes");
    assert_eq!(subsystem.name, "com.example.mig");
    assert_eq!(subsystem.address, 0);
    assert_eq!(subsystem.routines.len(), 3);
    let rows: Vec<(Option<&str>, u64, u32)> = subsystem
        .routines
        .iter()
        .map(|routine| (routine.name.as_deref(), routine.stub_address, routine.argc))
        .collect();
    assert_eq!(
        rows,
        vec![
            (Some("routine.alpha"), ALPHA as u64, 3),
            (Some("routine.beta"), BETA as u64, 0),
            (Some("routine.gamma"), GAMMA as u64, 7),
        ]
    );
}

#[test]
fn rejects_a_truncated_record() {
    let bytes = record_buffer();
    // The record needs 32 + 3 * 40 = 152 bytes. A cut inside the last
    // routine, and a cut inside the header, both reject the candidate.
    assert!(decode_subsystem(&bytes[..130], 0, 8, resolve_in(&bytes)).is_none());
    assert!(decode_subsystem(&bytes[..20], 0, 8, resolve_in(&bytes)).is_none());
}

#[test]
fn rejects_a_non_printable_name() {
    let mut bytes = record_buffer();
    put(&mut bytes, 0x240, b"bad\x01name\0");
    u64_at(&mut bytes, 0, 0x240);
    assert!(decode_subsystem(&bytes, 0, 8, resolve_in(&bytes)).is_none());
}

/// Thin x86-64 Mach-O with a `__DATA_CONST,__const` MIG record whose server
/// and stub pointers name strings in `__TEXT,__cstring`.
fn mig_macho() -> Vec<u8> {
    let mut m = MachO::new(CPU_TYPE_X86_64);
    m.section(
        "__TEXT",
        "__text",
        0x1000,
        0x100,
        S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
    );
    m.section("__TEXT", "__cstring", 0x2000, 0x200, S_CSTRING_LITERALS);
    let record = m.section("__DATA_CONST", "__const", 0x4000, 0x100, 0);
    let name = m.string(BASE + 0x2000, "com.example.mig");
    let alpha = m.string(BASE + 0x2020, "do_thing");
    let beta = m.string(BASE + 0x2040, "do_other");
    m.u64(record, name);
    m.u32(record + 8, 0x10);
    m.u32(record + 12, 0x12);
    m.u32(record + 16, 0x100);
    m.u64(record + 24, 0);
    m.u64(record + 32, 0);
    m.u64(record + 40, alpha);
    m.u32(record + 48, 3);
    m.u64(record + 72, 0);
    m.u64(record + 80, beta);
    m.u32(record + 88, 1);
    m.finish()
}

#[test]
fn scans_a_mach_o_const_record() -> anyhow::Result<()> {
    let scratch = Scratch::new("mig-surface");
    let path = fixtures::write(&scratch.0, &mig_macho());
    let image = Image::open(&path)?;
    let surface = scan(&image)?;
    assert_eq!(surface.subsystems.len(), 1, "{}", surface.note);
    let subsystem = &surface.subsystems[0];
    assert_eq!(subsystem.name, "com.example.mig");
    assert_eq!(subsystem.address, BASE + 0x4000);
    assert_eq!(subsystem.routines.len(), 2);
    assert_eq!(subsystem.routines[0].name.as_deref(), Some("do_thing"));
    assert_eq!(subsystem.routines[0].stub_address, BASE + 0x2020);
    assert_eq!(subsystem.routines[0].argc, 3);
    assert_eq!(subsystem.routines[1].name.as_deref(), Some("do_other"));
    assert_eq!(subsystem.routines[1].stub_address, BASE + 0x2040);
    assert_eq!(subsystem.routines[1].argc, 1);
    Ok(())
}
