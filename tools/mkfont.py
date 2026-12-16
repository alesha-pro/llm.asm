#!/usr/bin/env python3
"""Build a console font module (.fnt) for 02-baremetal-os from PCF or BDF bitmap fonts.

    tools/mkfont.py -o console.fnt 9x18.pcf.gz 18x18ko.pcf.gz
    tools/mkfont.py -o zh.fnt 9x18.pcf.gz gb16st.pcf.gz:gb2312

The fonts are merged in the order given: a code point comes from the first font that has
it. A font is taken to be Unicode-encoded unless ":gb2312" follows its name. The cell size
is that of the first font (its widest advance x ascent + descent) unless --cell WxH is
given. A glyph no wider than the cell takes one cell, anything wider takes two.

Sources and licences:
    The example uses Debian/Ubuntu `xfonts-base` (apt install xfonts-base), files in
    /usr/share/fonts/X11/misc/: 9x18.pcf.gz (Latin, Greek, Cyrillic; sets the 9x18 cell)
    and 18x18ko.pcf.gz (double-width Korean and CJK). Read the licence of each font in
    /usr/share/doc/xfonts-base/copyright; the .fnt is a derived work of its sources.
    To use another font (MIT, BSD, OFL, public domain, ...), give any PCF (.gz ok) or BDF
    file with the glyphs you need. The font with the Latin glyphs goes first, because it
    sets the cell size. Scalable fonts (TTF/OTF) must first be rendered to BDF at the
    size you want. `fc-query font.pcf.gz` shows which code points a font has; `dpkg -S
    <file>` names the package that owns it. mkfont warns, on stderr, about any glyph of the
    built-in console font (ASCII, Latin-1, euro, OE, Y-diaeresis) that the result lacks.

Load the result as an extra Multiboot module, in any position:
    module /boot/console.fnt

File format, little-endian (read by 02-baremetal-os/fbcon.asm):
    0   "AFNT"
    4   u32 version (1)
    8   u32 cell width in pixels
    12  u32 cell height in pixels
    16  u32 number of ranges
    20  u32 file size
    24  ranges, sorted by code point, 16 bytes each:
          u32 first code point, u32 count, u32 cells (1 or 2), u32 file offset of the glyphs
    ..  glyphs: cell height rows of ceil(cells * cell width / 8) bytes, bit 0 = leftmost pixel
    ..  4 zero bytes (the kernel reads a row as one dword)
"""
import argparse, gzip, struct, sys


def read_pcf(d):
    """-> (ascent, descent, {code: (advance, left, glyph_ascent, width, [row bits])})"""
    tables = {}
    for i in range(struct.unpack_from("<I", d, 4)[0]):
        t, f, _, o = struct.unpack_from("<4I", d, 8 + 16 * i)
        tables[t] = (f, o)

    def table(t):
        f, o = tables[t]
        return f, o + 4, (">" if f & 4 else "<")

    f, o, e = table(2 if 2 in tables else 256)  # accelerators
    ascent, descent = struct.unpack_from(e + "2i", d, o + 8)

    f, o, e = table(4)  # metrics
    metrics = []
    if f & 0x100:
        for k in range(struct.unpack_from(e + "H", d, o)[0]):
            metrics.append(tuple(b - 0x80 for b in d[o + 2 + 5 * k:o + 7 + 5 * k]))
    else:
        for k in range(struct.unpack_from(e + "I", d, o)[0]):
            metrics.append(struct.unpack_from(e + "5h", d, o + 4 + 12 * k))

    f, o, e = table(8)  # bitmaps
    n = struct.unpack_from(e + "I", d, o)[0]
    offsets = struct.unpack_from(f"{e}{n}I", d, o + 4)
    data = o + 4 + 4 * n + 16
    pad, msbit, msbyte, unit = 1 << (f & 3), bool(f & 8), bool(f & 4), 1 << ((f >> 4) & 3)

    f2, o2, e2 = table(32)  # encodings
    lo2, hi2, lo1, hi1, _ = struct.unpack_from(e2 + "5h", d, o2)
    w = hi2 - lo2 + 1
    glyphs = {}
    for k in range(w * (hi1 - lo1 + 1)):
        g = struct.unpack_from(e2 + "H", d, o2 + 10 + 2 * k)[0]
        if g == 0xFFFF:
            continue
        lsb, rsb, adv, asc, desc = metrics[g]
        width = rsb - lsb
        stride = (width + 8 * pad - 1) // (8 * pad) * pad
        rows = []
        for y in range(asc + desc):
            raw = bytearray(d[data + offsets[g] + y * stride:data + offsets[g] + (y + 1) * stride])
            if unit > 1 and msbit != msbyte:
                for j in range(0, len(raw), unit):
                    raw[j:j + unit] = raw[j:j + unit][::-1]
            bits = 0
            for x in range(width):
                if raw[x // 8] >> (7 - x % 8 if msbit else x % 8) & 1:
                    bits |= 1 << x
            rows.append(bits)
        glyphs[(lo1 + k // w) << 8 | (lo2 + k % w)] = (adv, lsb, asc, width, rows)
    return ascent, descent, glyphs


def read_bdf(d):
    ascent = descent = 0
    glyphs, code, adv, bbx, rows = {}, -1, 0, None, None
    for line in d.decode("latin-1").splitlines():
        p = line.split()
        if not p:
            continue
        k = p[0]
        if k == "FONT_ASCENT":
            ascent = int(p[1])
        elif k == "FONT_DESCENT":
            descent = int(p[1])
        elif k == "ENCODING":
            code = int(p[1])
        elif k == "DWIDTH":
            adv = int(p[1])
        elif k == "BBX":
            bbx = tuple(map(int, p[1:5]))
        elif k == "BITMAP":
            rows = []
        elif k == "ENDCHAR":
            if code >= 0:
                glyphs[code] = (adv, bbx[2], bbx[1] + bbx[3], bbx[0], rows)
            rows = None
        elif rows is not None:
            v, total = int(p[0], 16), 4 * len(p[0])
            rows.append(sum(1 << x for x in range(bbx[0]) if v >> (total - 1 - x) & 1))
    return ascent, descent, glyphs


def load(spec):
    path, _, enc = spec.partition(":")
    with open(path, "rb") as fh:
        d = fh.read()
    if d[:2] == b"\x1f\x8b":
        d = gzip.decompress(d)
    ascent, descent, glyphs = read_pcf(d) if d[:4] == b"\x01fcp" else read_bdf(d)
    if enc == "gb2312":
        out = {}
        for c, g in glyphs.items():
            try:
                out[ord(bytes([c >> 8 | 0x80, c & 0xFF | 0x80]).decode("gb2312"))] = g
            except (UnicodeDecodeError, TypeError):
                pass
        glyphs = out
    elif enc:
        sys.exit(f"mkfont: unknown encoding {enc!r} (known: gb2312)")
    return ascent, descent, glyphs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--cell", help="cell size in pixels, e.g. 9x18")
    ap.add_argument("fonts", nargs="+")
    a = ap.parse_args()

    cw = ch = base = 0
    merged = {}
    for spec in a.fonts:
        ascent, descent, glyphs = load(spec)
        if not glyphs:
            sys.exit(f"mkfont: no glyphs in {spec}")
        if not cw:
            cw, ch, base = max(g[0] for g in glyphs.values()), ascent + descent, ascent
            if a.cell:
                cw, ch = map(int, a.cell.lower().split("x"))
                base = ascent + (ch - ascent - descent) // 2
        # later fonts are centred vertically on the first font's line
        shift = (ch - ascent - descent) // 2 if merged else base - ascent
        for cp, g in glyphs.items():
            if cp >= 0x20 and cp not in merged:
                merged[cp] = (g, ascent + shift)
    if not (6 <= cw <= 16 and 8 <= ch <= 32):
        sys.exit(f"mkfont: cell {cw}x{ch} is outside 6..16 x 8..32")

    ranges, bitmaps = [], bytearray()
    for cp in sorted(merged):
        (adv, lsb, asc, width, rows), line = merged[cp]
        cells = 1 if adv <= cw else 2
        if cells == 2 and 0x20 <= cp <= 0x7E:
            sys.exit(f"mkfont: U+{cp:04X} is {adv} px wide, wider than the {cw} px cell; "
                     "printable ASCII must fit one cell (raise --cell or use another font first)")
        px = cells * cw
        left = lsb + max(0, (px - adv) // 2)
        out = [0] * ch
        for y, bits in enumerate(rows):
            yy = line - asc + y
            if 0 <= yy < ch:
                out[yy] = (bits << left if left >= 0 else bits >> -left) & ((1 << px) - 1)
        if ranges and ranges[-1][0] + ranges[-1][1] == cp and ranges[-1][2] == cells:
            ranges[-1][1] += 1
        else:
            ranges.append([cp, 1, cells, len(bitmaps)])
        for bits in out:
            bitmaps += bits.to_bytes((px + 7) // 8, "little")

    start = 24 + 16 * len(ranges)
    size = start + len(bitmaps) + 4
    with open(a.output, "wb") as fh:
        fh.write(struct.pack("<4s5I", b"AFNT", 1, cw, ch, len(ranges), size))
        for first, count, cells, off in ranges:
            fh.write(struct.pack("<4I", first, count, cells, start + off))
        fh.write(bitmaps + bytes(4))
    # What the built-in 8x8 console font draws. Once a font is loaded the built-in glyphs are
    # not used, so a code point missing here is shown as '?' (ASCII: as a blank cell).
    builtin = [*range(0x20, 0x7F), *range(0xA0, 0x100), 0x20AC, 0x152, 0x153, 0x178]
    missing = [c for c in builtin if c not in merged]
    if missing:
        print("mkfont: warning: the built-in console font has these, this font does not: "
              + " ".join(f"U+{c:04X}" for c in missing[:24]) + (" ..." if len(missing) > 24 else "")
              + f" ({len(missing)} in all)", file=sys.stderr)

    print(f"{a.output}: {len(merged)} glyphs in {len(ranges)} ranges, cell {cw}x{ch}, {size // 1024} KiB")


if __name__ == "__main__":
    main()
