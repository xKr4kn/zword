//! Parsing and prologue verification of external `addr name` dumps.

#[path = "common/native_fixtures.rs"]
mod fixtures;

use zword::kallsyms::{EntryState, parse, parse_report, verify, verify_image};

const PACIBSP: [u8; 4] = [0x7f, 0x23, 0x03, 0xd5];

#[test]
fn parse_keeps_the_first_row_per_address_and_counts_the_rest() {
    let text = "\
  ffffff8000100000 _start

ffffff8000100000 duplicate_of_start
ffffff8000100008 gKernelData
not-an-address junk
0xffffff8000100010 foo bar
\tffffff8000100018 str_hello
ffffff8000100020
zzzz junk
";
    let report = parse_report(text);
    assert_eq!(report.symbols, parse(text));

    let addresses: Vec<u64> = report.symbols.iter().map(|symbol| symbol.address).collect();
    assert_eq!(
        addresses,
        [
            0xffff_ff80_0010_0000,
            0xffff_ff80_0010_0008,
            0xffff_ff80_0010_0010,
            0xffff_ff80_0010_0018,
        ]
    );
    let names: Vec<&str> = report
        .symbols
        .iter()
        .map(|symbol| symbol.name.as_str())
        .collect();
    assert_eq!(names, ["_start", "gKernelData", "foo bar", "str_hello"]);
    // The first row of a repeated address wins, so the duplicate's name is
    // not what names the address.
    assert_eq!(report.symbols[0].name, "_start");
    assert_eq!(report.duplicates, 1);
    assert_eq!(report.skipped, 3);
}

#[test]
fn verify_accepts_entries_and_keeps_every_unverified_name() {
    let symbols = parse("1000 alpha\n2000 beta\n3000 gamma\n4000 delta\n");
    let verified = verify(symbols, |address| match address {
        0x1000 => Some(PACIBSP),
        0x2000 => Some([0x48, 0x83, 0xec, 0x20]),
        0x3000 => None,
        0x4000 => Some([0xde, 0xad, 0xbe, 0xef]),
        _ => None,
    });

    assert_eq!(verified.len(), 4);
    assert_eq!(verified[0].state, EntryState::Entry);
    assert_eq!(verified[0].evidence, "aarch64 pacibsp");
    assert_eq!(verified[1].state, EntryState::Entry);
    assert_eq!(verified[1].evidence, "x86-64 sub rsp");
    assert_eq!(verified[2].state, EntryState::Unverified);
    assert_eq!(verified[2].evidence, "no bytes at address");
    assert_eq!(verified[3].state, EntryState::Unverified);
    assert_eq!(verified[3].evidence, "not a function entry");

    // Unverified names stay in the result, in input order.
    let names: Vec<&str> = verified
        .iter()
        .map(|entry| entry.symbol.name.as_str())
        .collect();
    assert_eq!(names, ["alpha", "beta", "gamma", "delta"]);
}

#[test]
fn every_listed_entry_encoding_is_accepted() {
    let cases: &[(&str, [u8; 4])] = &[
        ("aarch64", [0x3f, 0x23, 0x03, 0xd5]), // paciasp
        ("aarch64", [0xff, 0xc3, 0x00, 0xd1]), // sub sp, sp, #0x30
        ("aarch64", [0xfd, 0x7b, 0xbf, 0xa9]), // stp x29, x30, [sp, #-16]!
        ("aarch64", [0x00, 0x00, 0x00, 0x14]), // b
        ("aarch64", [0x00, 0x00, 0x00, 0x94]), // bl
        ("x86-64", [0x55, 0x48, 0x89, 0xe5]),  // push rbp
        ("x86-64", [0xf3, 0x0f, 0x1e, 0xfa]),  // endbr64
        ("x86-64", [0x48, 0x83, 0xec, 0x20]),  // sub rsp, imm8
        ("x86-64", [0x48, 0x81, 0xec, 0x20]),  // sub rsp, imm32
        ("arm32", [0x00, 0x40, 0x2d, 0xe9]),   // push {lr}
    ];

    let symbols = cases
        .iter()
        .enumerate()
        .map(|(index, _)| zword::kallsyms::Symbol {
            address: 0x1000 * (index as u64 + 1),
            name: format!("symbol_{index}"),
        })
        .collect();
    let verified = verify(symbols, |address| {
        let index = (address / 0x1000 - 1) as usize;
        Some(cases[index].1)
    });

    for (entry, (family, _)) in verified.iter().zip(cases) {
        assert_eq!(entry.state, EntryState::Entry, "{entry:?}");
        assert!(
            entry.evidence.starts_with(family),
            "{entry:?} is not labelled {family}"
        );
    }
}

#[test]
fn verify_image_reads_the_image_and_rejects_a_non_entry() -> anyhow::Result<()> {
    let scratch = fixtures::Scratch::new("kallsyms-image");
    // pacibsp at 0x1000 (a real entry), `ret` at 0x1004 (not one).
    let code: Vec<u8> = [0xd503_233fu32, 0xd65f_03c0, 0xd503_233f, 0xd65f_03c0]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let mut bytes = fixtures::elf64_code(&code);
    bytes[18] = 0xb7; // EM_AARCH64
    bytes[19] = 0x00;
    let path = fixtures::write(&scratch.0, &bytes);
    let image = zword::image::Image::open(&path)?;

    let rows = verify_image(
        &image,
        parse("0x1000 entry\n0x1004 tail\n0x9000 unmapped\n"),
    );
    assert_eq!(rows.len(), 3);
    assert!(matches!(rows[0].state, EntryState::Entry), "{:?}", rows[0]);
    assert!(
        matches!(rows[1].state, EntryState::Unverified),
        "{:?}",
        rows[1]
    );
    assert!(
        matches!(rows[2].state, EntryState::Unverified),
        "an address outside the mapping has no bytes to accept: {:?}",
        rows[2]
    );
    Ok(())
}
