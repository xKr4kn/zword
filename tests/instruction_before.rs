#[path = "common/native_fixtures.rs"]
mod fixtures;

use anyhow::Result;
use zword::instruction_window::{BeforeStart, before_start};

/// The window start for `before` must be exact for a fixed-width instruction
/// set and refused for a variable-width one: a wrong start silently attributes
/// instructions to the wrong addresses.
#[test]
fn before_start_steps_back_only_on_fixed_width_instruction_sets() -> Result<()> {
    let scratch = fixtures::Scratch::new("instruction-before");
    let code: Vec<u8> = [0xD503_233F_u32; 8]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();

    let path = fixtures::write(&scratch.0, &fixtures::elf64_code(&code));
    let x86 = zword::image::Image::open(&path)?;
    assert!(
        matches!(
            before_start(&x86, 0x1000 + 8, 2)?,
            BeforeStart::UnsupportedWidth
        ),
        "x86 has no fixed instruction width"
    );

    let mut aarch64 = fixtures::elf64_code(&code);
    aarch64[18..20].copy_from_slice(&183_u16.to_le_bytes()); // EM_AARCH64
    let path = fixtures::write(&scratch.0, &aarch64);
    let image = zword::image::Image::open(&path)?;

    match before_start(&image, 0x1000 + 8, 2)? {
        BeforeStart::Start { address, before } => {
            assert_eq!(address, 0x1000, "two 4-byte instructions back from 0x1008");
            assert_eq!(before, 2);
        }
        BeforeStart::UnsupportedWidth => panic!("aarch64 is a fixed-width decoder"),
    }

    // The walk stops at the first address that is not executable, so the
    // caller learns how many rows it actually moved.
    match before_start(&image, 0x1000, 3)? {
        BeforeStart::Start { address, before } => {
            assert_eq!(address, 0x1000);
            assert_eq!(before, 0);
        }
        BeforeStart::UnsupportedWidth => panic!("aarch64 is a fixed-width decoder"),
    }

    Ok(())
}
