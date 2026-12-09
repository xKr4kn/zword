//! Direct-branch scanning. Every encoding is built here from the Arm ARM
//! field layout (opcode plus a signed 26-bit word offset), not taken from the
//! implementation's output.

#[path = "common/native_fixtures.rs"]
mod fixtures;

use zword::branch_scan::{
    BranchKind, BranchSite, scan_direct_branches, scan_direct_branches_all, scan_image,
};

/// `BL` to the instruction `displacement` bytes away (forward or backward).
fn bl(displacement: i32) -> [u8; 4] {
    let imm26 = ((displacement >> 2) as u32) & 0x03ff_ffff;
    (0x9400_0000u32 | imm26).to_le_bytes()
}

/// `B` to the instruction `displacement` bytes away (forward or backward).
fn b(displacement: i32) -> [u8; 4] {
    let imm26 = ((displacement >> 2) as u32) & 0x03ff_ffff;
    (0x1400_0000u32 | imm26).to_le_bytes()
}

fn site(address: u64, target: u64, kind: BranchKind) -> BranchSite {
    BranchSite {
        address,
        target,
        kind,
    }
}

#[test]
fn bl_forward_displacement_is_a_call() {
    let code = bl(0x10);
    assert_eq!(
        scan_direct_branches(&code, 0x1000, 0x1010),
        vec![site(0x1000, 0x1010, BranchKind::Call)]
    );
}

#[test]
fn bl_backward_displacement_is_a_call() {
    let code = bl(-0x10);
    assert_eq!(
        scan_direct_branches(&code, 0x1000, 0xff0),
        vec![site(0x1000, 0xff0, BranchKind::Call)]
    );
}

#[test]
fn b_is_a_jump() {
    let code = b(0x8);
    assert_eq!(
        scan_direct_branches(&code, 0x2000, 0x2008),
        vec![site(0x2000, 0x2008, BranchKind::Jump)]
    );
}

#[test]
fn a_branch_to_another_address_is_not_returned() {
    let code = bl(0x10);
    assert!(scan_direct_branches(&code, 0x1000, 0x1014).is_empty());
    // The same bytes scanned for the right address still match, so the miss
    // above is the target filter, not a decode failure.
    assert_eq!(scan_direct_branches(&code, 0x1000, 0x1010).len(), 1);
}

#[test]
fn a_non_branch_word_is_ignored() {
    // pacibsp: a hint, not a branch.
    let code = 0xd503_233fu32.to_le_bytes();
    assert!(scan_direct_branches(&code, 0x1000, 0x1000).is_empty());
    assert!(scan_direct_branches_all(&code, 0x1000).is_empty());
}

#[test]
fn empty_and_partial_word_buffers_are_empty() {
    assert!(scan_direct_branches(&[], 0x1000, 0x1000).is_empty());
    assert!(scan_direct_branches_all(&[], 0x1000).is_empty());

    let three = [0x00u8, 0x00, 0x00];
    assert!(scan_direct_branches(&three, 0x1000, 0x1000).is_empty());
    assert!(scan_direct_branches_all(&three, 0x1000).is_empty());
}

#[test]
fn an_unaligned_base_keeps_the_target_arithmetic() {
    // The instruction address is the base itself; the target is base plus
    // displacement, not rounded down to a word boundary.
    let code = bl(0x10);
    assert_eq!(
        scan_direct_branches(&code, 0x1002, 0x1012),
        vec![site(0x1002, 0x1012, BranchKind::Call)]
    );
}

#[test]
fn scan_all_returns_every_branch_with_its_own_target() {
    let mut code = Vec::new();
    code.extend_from_slice(&bl(0x8)); // 0x3000 -> 0x3008
    code.extend_from_slice(&0xd503_233fu32.to_le_bytes()); // ignored
    code.extend_from_slice(&b(-0x4)); // 0x3008 -> 0x3004
    code.extend_from_slice(&bl(0x0)); // 0x300c -> 0x300c

    assert_eq!(
        scan_direct_branches_all(&code, 0x3000),
        vec![
            site(0x3000, 0x3008, BranchKind::Call),
            site(0x3008, 0x3004, BranchKind::Jump),
            site(0x300c, 0x300c, BranchKind::Call),
        ]
    );
}

#[test]
fn scan_image_finds_a_call_site_through_the_executable_segment() -> anyhow::Result<()> {
    let scratch = fixtures::Scratch::new("branch-scan-image");
    // `bl` from 0x1000 to 0x1010 (imm26 = 4), then filler words.
    let code: Vec<u8> = [0x9400_0004u32, 0xd503_233f, 0xd503_233f, 0xd503_233f]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let mut bytes = fixtures::elf64_code(&code);
    bytes[18] = 0xb7; // EM_AARCH64
    bytes[19] = 0x00;
    let path = fixtures::write(&scratch.0, &bytes);
    let image = zword::image::Image::open(&path)?;

    let report = scan_image(&image, Some(0x1010), 64)?;
    assert_eq!(report.sites.len(), 1, "{report:?}");
    assert_eq!(report.sites[0].address, 0x1000);
    assert_eq!(report.sites[0].target, 0x1010);
    assert_eq!(report.sites[0].kind, BranchKind::Call);
    assert!(!report.truncated);
    assert!(report.ranges >= 1);
    assert!(report.bytes >= 16);

    let capped = scan_image(&image, None, 1)?;
    assert!(capped.truncated, "one site cannot cover four words");
    Ok(())
}
