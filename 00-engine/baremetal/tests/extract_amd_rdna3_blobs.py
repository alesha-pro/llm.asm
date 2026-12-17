#!/usr/bin/env python3
"""Pin the gfx1100 linux-firmware blobs and emit an embedded NASM include.

Mirrors extract_ga102_blobs.py: verify a pinned release, then emit a generated
build/*.inc that the kernel image embeds directly. Unlike GSP.DAT (84 MB, loaded
at runtime through build/manifest.inc) the whole RDNA3 set is 2.16 MB across 9 blobs, so it is
embedded with incbin and never needs a media payload.
"""
import hashlib
import pathlib
import subprocess
import sys

# gfx1100 (Navi31) firmware as shipped by linux-firmware, decompressed sha256.
BLOBS = [
    ("psp_13_0_0_sos", "4a51299f6d0a15bbba9694419f7891e6accc01dbd2dd67c06add7bfd75a45ac6"),
    ("psp_13_0_0_ta", "6bed2492c65a078a03cf28239f6edfe70909e22598e83b0187027ae1ee721087"),
    ("smu_13_0_0", "3551e1ef1f0cf542d1a728bdff123142e7cf86b550974d229668b01804c3992d"),
    ("gc_11_0_0_imu", "b4f8fc056b45709a6abf48e7885fb1b4ab8d3cc092cbfa2c554a78564a6403bc"),
    ("gc_11_0_0_pfp", "d57b34a2bd45c1c944834df16655612f5b3e34f59649cab138cc3095891f61b3"),
    ("gc_11_0_0_me", "f274dc44529d749b1a9fa06276b8f32a2968a16ae801896bd11c53b234cc8e1b"),
    ("gc_11_0_0_mec", "da5903d0d11566f4c808a8b9e8f7abba0a86959610e5f598d508ebd15d1d3ee8"),
    ("gc_11_0_0_rlc", "dabd49039772d02f5fd5e48dc21d35ad52a6b1283b470dabca86ca159c4c7c8e"),
    ("sdma_7_0_0", "beaafb53993a106edd392392d5896245ae2a957c6d0f495d0002eec72ad8ad38"),
]


def load_blob(src: pathlib.Path) -> bytes:
    if src.suffix == ".zst":
        return subprocess.run(["zstd", "-q", "-d", "-c", str(src)],
                              check=True, capture_output=True).stdout
    return src.read_bytes()


def main() -> None:
    fw = pathlib.Path(sys.argv[1])
    out_path = pathlib.Path(sys.argv[2])
    raw_dir = out_path.parent / "amdfw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = ["; Auto-generated from linux-firmware gfx1100 (Navi31) blobs", ""]
    total = 0
    for name, expected in BLOBS:
        src = fw / f"{name}.bin.zst"
        if not src.exists():
            src = fw / f"{name}.bin"
        assert src.exists(), f"missing {name} firmware in {fw}"
        data = load_blob(src)
        digest = hashlib.sha256(data).hexdigest()
        assert digest == expected, f"unexpected {src} release"
        raw = raw_dir / f"{name}.bin"
        raw.write_bytes(data)
        label = "amd_fw_" + name
        lines.append(f"align 4096, db 0\n{label}:\n    incbin \"build/amdfw/{name}.bin\"")
        lines.append(f"AMD_{name.upper()}_SIZE equ ($ - {label})")
        total += len(data)
        print(f"{name} {len(data)} bytes sha256={digest}")

    lines.append("")
    lines.append(f"AMD_FW_TOTAL equ {total}")
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path}: {len(BLOBS)} blobs, {total} bytes embedded")


if __name__ == "__main__":
    main()
