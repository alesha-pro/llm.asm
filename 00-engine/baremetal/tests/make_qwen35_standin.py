#!/usr/bin/env python3
"""Generate stand-in payloads and NASM includes for no-GPU QEMU tests of BOOTX64_QWEN35.EFI.

Writes MODEL.DAT, GSP.DAT (minimal valid RISC-V ELF64 passing fw_sections),
model.gguf (minimal valid GGUF v3), manifest.inc, and ga102_blobs.inc into the
output directory so CI and hosts without NVIDIA GSP firmware or real GGUF weights
can assemble and boot BOOTX64_QWEN35.EFI in QEMU/OVMF up to the m0> shell.
"""
import pathlib
import struct
import sys
import zlib

TESTS_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
from test_bmload import make_min_dense_gguf  # noqa: E402


def make_standin_gsp(chip: str = "GA102") -> bytes:
    """Build a minimal RISC-V ELF64 satisfying radix3.asm:fw_sections."""
    sig_sec = b".fwsignature_ad10x" if chip.upper().startswith("AD") else b".fwsignature_ga10x"
    shstrtab = b"\x00.shstrtab\x00.fwimage\x00.fwversion\x00" + sig_sec + b"\x00"
    off_shstr = 64
    off_fwimg = (off_shstr + len(shstrtab) + 15) & ~15
    fwimg = bytes(64)
    off_fwver = off_fwimg + len(fwimg)
    fwver = b"610.43.02\x00"
    off_fwsig = (off_fwver + len(fwver) + 15) & ~15
    fwsig = bytes(64)
    shoff = (off_fwsig + len(fwsig) + 15) & ~15

    # ELF64 header (64 bytes): ELF64 LE, ET_REL (1), EM_RISCV (0xf3), 5 section headers.
    ehdr = bytearray(64)
    ehdr[0:8] = b"\x7fELF\x02\x01\x01\x00"
    struct.pack_into("<HHI", ehdr, 16, 1, 0xF3, 1)
    struct.pack_into("<Q", ehdr, 40, shoff)
    struct.pack_into("<HHHH", ehdr, 52, 64, 0, 0, 64)
    struct.pack_into("<HH", ehdr, 60, 5, 1)

    def shdr(name_off: int, sh_type: int, offset: int, size: int) -> bytes:
        s = bytearray(64)
        struct.pack_into("<II", s, 0, name_off, sh_type)
        struct.pack_into("<QQ", s, 24, offset, size)
        return bytes(s)

    shdrs = b"".join((
        bytes(64),
        shdr(shstrtab.index(b".shstrtab"), 3, off_shstr, len(shstrtab)),
        shdr(shstrtab.index(b".fwimage"), 1, off_fwimg, len(fwimg)),
        shdr(shstrtab.index(b".fwversion"), 1, off_fwver, len(fwver)),
        shdr(shstrtab.index(sig_sec), 1, off_fwsig, len(fwsig)),
    ))

    buf = bytearray(max(4096, shoff + len(shdrs)))
    buf[0:64] = ehdr
    buf[off_shstr:off_shstr + len(shstrtab)] = shstrtab
    buf[off_fwimg:off_fwimg + len(fwimg)] = fwimg
    buf[off_fwver:off_fwver + len(fwver)] = fwver
    buf[off_fwsig:off_fwsig + len(fwsig)] = fwsig
    buf[shoff:shoff + len(shdrs)] = shdrs
    return bytes(buf)


def main() -> None:
    if len(sys.argv) not in (2, 3):
        raise SystemExit(f"Usage: {sys.argv[0]} OUT_DIR [GA102|AD102]")
    out = pathlib.Path(sys.argv[1])
    chip = sys.argv[2] if len(sys.argv) == 3 else "GA102"
    out.mkdir(parents=True, exist_ok=True)

    model_dat = b"ASML" + bytes(4092)
    gsp_dat = make_standin_gsp(chip)
    (out / "MODEL.DAT").write_bytes(model_dat)
    (out / "GSP.DAT").write_bytes(gsp_dat)
    (out / "model.gguf").write_bytes(make_min_dense_gguf())

    manifest = []
    for name, magic, payload in (
        ("MODEL.DAT", b"ASML", model_dat),
        ("GSP.DAT", b"\x7fELF", gsp_dat),
    ):
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        manifest.append(
            f"    dd 0x{int.from_bytes(magic, 'little'):08x}, 0x{crc:08x}\n"
            f"    dq {len(payload)}\n"
            f"    dw __utf16__(`{name}`),0\n"
            f"    align 8, db 0"
        )
    (out / "manifest.inc").write_text("\n".join(manifest) + "\n")

    (out / "ga102_blobs.inc").write_text(
        "; Stand-in GA102 bindata symbols for no-GPU QEMU/OVMF tests.\n"
        "BOOTER_LOAD_SIZE equ 16\n"
        "BOOTER_LOAD_CODE_OFF equ 0\n"
        "BOOTER_LOAD_IMEM_SIZE equ 16\n"
        "BOOTER_LOAD_DATA_OFF equ 0\n"
        "BOOTER_LOAD_DMEM_SIZE equ 16\n"
        "BOOTER_LOAD_PATCH_LOC equ 0\n"
        "BOOTER_LOAD_SIG_DMEM equ 0\n"
        "BOOTER_LOAD_ENG_MASK equ 1\n"
        "BOOTER_LOAD_UCODE_ID equ 1\n"
        "BOOTER_LOAD_NUM_SIGS equ 1\n"
        "BOOTER_LOAD_SIG_SIZE equ 16\n"
        "GSPRM_BOOT_SIZE equ 16\n"
        "GSPRM_BOOT_APP_VER equ 0\n"
        "GSPRM_BOOT_MANIFEST_OFF equ 0\n"
        "GSPRM_BOOT_DATA_OFF equ 0\n"
        "GSPRM_BOOT_CODE_OFF equ 0\n\n"
        "align 16, db 0\n"
        "ga102_booter_load_img: times 16 db 0\n"
        "align 16, db 0\n"
        "ga102_booter_load_sigs: times 16 db 0\n"
        "align 16, db 0\n"
        "ga102_gsp_rm_boot_img: times 16 db 0\n"
    )


if __name__ == "__main__":
    main()
