#!/usr/bin/env python3
"""Render the m136 guest-boot serial log as a terminal-style PNG screenshot.

Reads boot-log.txt (the real QEMU serial capture of the ARM64 EL2 hypervisor
booting Debian arm64 6.12.117) and writes boot-screenshot.png: a dark terminal
with per-stage colour coding so a PR reviewer can see the whole boot at once.
"""
import sys
from PIL import Image, ImageDraw, ImageFont

SRC = sys.argv[1] if len(sys.argv) > 1 else "boot-log.txt"
DST = sys.argv[2] if len(sys.argv) > 2 else "boot-screenshot.png"

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FS = 15                      # font size
LH = FS + 4                  # line height
PADX, PADY = 18, 16
HEADER_H = 54

BG      = (12, 14, 20)       # terminal background
FG      = (208, 212, 220)    # default text
DIM     = (120, 128, 140)    # [DBG] chatter
GREEN   = (78, 201, 176)     # success markers
CYAN    = (86, 156, 214)     # hypervisor stage tags
YELLOW  = (220, 200, 90)     # kernel init progress
RED     = (240, 100, 100)    # panic
HDRFG   = (230, 234, 240)

def colour(line):
    s = line.strip()
    if not s:
        return FG
    # panic / error
    if "Kernel panic" in s or "end Kernel panic" in s or "Unable to mount root" in s:
        return RED
    # success / milestone markers
    if any(k in s for k in ("Booting Linux", "Linux version", "EL2-RT-OK", "RING1-M",
                            "GUEST-HELLO", "GUEST-EXIT-HANDLED", "SECONDARY-ALIVE",
                            "guest ready", "Entering guest", "TRAP-RT-OK", "PSCI-PROBE",
                            "PASS", "PASSED", "SUCCESS", "ENGINE-OK", "DONE", " OK",
                            "JEV_GUEST", "mounted filesystem", "virtio_blk")):
        return GREEN
    # hypervisor stage tags
    if s.startswith(("[EL2]", "[LBOOT]", "[SMP]", "[LLM]", "[DBG]")):
        return DIM if s.startswith("[DBG]") else CYAN
    # kernel boot progress (timestamped lines)
    if s.startswith("["):
        return YELLOW
    return FG

with open(SRC, "r", errors="replace") as f:
    lines = f.read().splitlines()

font  = ImageFont.truetype(FONT_PATH, FS)
fontb = ImageFont.truetype(FONT_BOLD, FS + 3)

# measure width
tmp = Image.new("RGB", (10, 10))
dtmp = ImageDraw.Draw(tmp)

# CJK fallback: DejaVu Sans Mono has no CJK glyphs so Chinese titles/subtitles
# rendered as tofu boxes.  Droid Sans Fallback covers CJK+Latin; draw_mixed
# switches font per character (ASCII stays DejaVu mono to match the body).
FONT_CJK = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
fontc  = ImageFont.truetype(FONT_CJK, FS)
fontcb = ImageFont.truetype(FONT_CJK, FS + 3)
fontcs = ImageFont.truetype(FONT_CJK, FS - 3)
fontsl = ImageFont.truetype(FONT_PATH, FS - 3)
def _is_cjk(ch):
    cp = ord(ch)
    return (0x2E80 <= cp <= 0x9FFF) or (0x3000 <= cp <= 0x303F) or (0xFF00 <= cp <= 0xFFEF)
def draw_mixed(d, x, y, text, f_latin, f_cjk, fill):
    for ch in text:
        fnt = f_cjk if _is_cjk(ch) else f_latin
        d.text((x, y), ch, font=fnt, fill=fill)
        x += dtmp.textlength(ch, font=fnt)
    return x
maxw = 0
for ln in lines:
    w = dtmp.textlength(ln, font=font)
    if w > maxw:
        maxw = w
W = int(maxw) + PADX * 2
H = HEADER_H + PADY + len(lines) * LH + PADY

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)

# header bar
d.rectangle([0, 0, W, HEADER_H], fill=(22, 26, 34))
d.rectangle([0, HEADER_H - 2, W, HEADER_H], fill=(60, 70, 90))
title = (sys.argv[3] if len(sys.argv) > 3 else
         "m136  ·  ARM64 EL2 hypervisor  ·  guest Debian arm64 6.12.117 boots under EL2 (QEMU virt, cortex-a72)")
draw_mixed(d, PADX, (HEADER_H - FS - 3) // 2 + 2, title, fontb, fontcb, HDRFG)
sub = (sys.argv[4] if len(sys.argv) > 4 else
       "serial console capture — real execution record (kernel.elf + vmlinuz @0x41000000, -M virt,virtualization=on -smp 2 -m 512M)")
draw_mixed(d, PADX, HEADER_H + 2, sub, fontsl, fontcs, DIM)

y = HEADER_H + PADY + (FS)
for ln in lines:
    d.text((PADX, y), ln, font=font, fill=colour(ln))
    y += LH

img.save(DST)
print(f"wrote {DST}  {W}x{H}px  ({len(lines)} lines)")