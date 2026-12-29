// ensure_no_std/src/main.rs
#![no_std]
#![no_main]

use core::panic::PanicInfo;

/// This function is called on panic.
#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    trap()
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    trap()
}

// This ARM fixture is compiled and linked to check no_std support.
fn trap() -> ! {
    unsafe { core::arch::asm!("udf #0", options(noreturn, nomem, nostack)) }
}
