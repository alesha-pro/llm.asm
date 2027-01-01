; Console font module format ("AFNT", made by tools/mkfont.py).
; Header (24 bytes): magic, version, then size, cell width/height, number of ranges;
; followed by the range table (16 bytes each: first code point, count, cells, glyph offset).
%define FONT_MAGIC      0x544E4641          ; "AFNT"
%define FONT_MAX        0x200000            ; bytes kept for the font, in .bss
%define FONT_HDR        24
%define FONT_CW         8
%define FONT_CH         12
%define FONT_NRANGES    16
%define FONT_SIZE       20
