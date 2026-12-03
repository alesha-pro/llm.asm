#!/usr/bin/env node
/* memmap.mjs — the ONE authority for every address/offset/size in the arm64 port.
 *
 * Rule (adopted after repeated hand-arithmetic bugs: 0x661800-for-6693888,
 * wk/wv missing the 9216 norm prefix): nothing computes an offset in prose.
 * Query this tool; `memmap.mjs audit kernel.S` verifies every literal.
 *
 * Commands
 *   header                     .asmbin header fields
 *   layout                     intra-layer tensor table + stride proof
 *   row    L T R               file offset + VA of layer L, tensor T, row R
 *   off    T [--layer L]       intra-layer (and absolute) offset of tensor T
 *   elf    [path]              symbol map: overlaps, NEON 16B alignment, table placement
 *   audit  file [file...]      tensor-offset literals in asm sources vs the table
 */
import fs from "node:fs";
import { execFileSync } from "node:child_process";

const MODEL = process.env.MODEL || "models/qwen3-0.6b-q8_0.asmbin";
const RAM_BASE = 0x48000000n;

const fd = fs.openSync(MODEL, "r");
const hdr = Buffer.alloc(128);
fs.readSync(fd, hdr, 0, 128, 0);
fs.closeSync(fd);
const u32 = (i) => hdr.readUInt32LE(i * 4);
const u64 = (i) => hdr.readBigUInt64LE(64 + i * 8);
const H = {
  magic: u32(0), version: u32(1), dim: u32(2), hidden: u32(3), n_layers: u32(4),
  n_heads: u32(5), n_kv: u32(6), head_dim: u32(7), vocab: u32(8), ctx: u32(9),
  eps_bits: u32(10), theta_bits: u32(11), bos: u32(12), eos: u32(13),
  ht_mask: u32(14), flags: u32(15),
  off_embed: u64(1), off_layers: u64(2), file_size: u64(3), off_final: u64(4),
};

const rs = (K) => { K = BigInt(K); return K + (K >> 4n); };                       // q8_0 v2 row stride for K cols
const X = (x) => "0x" + BigInt(x).toString(16).toUpperCase();
const b = Number;

const D = BigInt(H.dim), HID = BigInt(H.hidden), KH = BigInt(H.n_heads * H.head_dim), KK = BigInt(H.n_kv * H.head_dim);
const NORMS = [
  ["input_norm", 0n, D * 4n],
  ["q_norm", 4096n, BigInt(H.head_dim) * 4n],
  ["k_norm", 4608n, BigInt(H.head_dim) * 4n],
  ["post_norm", 5120n, D * 4n],
];
const SPECS = [["wq", KH, D], ["wk", KK, D], ["wv", KK, D], ["wo", D, KH], ["gate", HID, D], ["up", HID, D], ["down", D, HID]];
let acc = 9216n;
const MATS = SPECS.map(([name, rows, K]) => { const s = rs(K); const e = { name, rows, K, off: acc, stride: s, end: acc + rows * s }; acc = e.end; return e; });
const TOTAL = acc;
const EMB_RS = rs(H.dim);
const LSTRIDE = TOTAL; // by construction; cross-checked below against file_size consistency

function cmdHeader() {
  for (const [k, v] of Object.entries(H)) console.log(k.padEnd(11), X(v).padStart(14), ("" + v).padStart(14));
  const eps = new DataView(hdr.buffer.slice(hdr.byteOffset, hdr.byteOffset + 128)).getFloat32(40, true);
  console.log("eps(float)", eps);
}
function cmdLayout() {
  console.log("norms:");
  for (const [n, o, s] of NORMS) console.log("  " + n.padEnd(11), "@" + X(o), "size " + X(s));
  console.log("matrices (row_stride = K + K/16):");
  for (const m of MATS) console.log("  " + m.name.padEnd(5), String(m.rows) + "r", "K=" + m.K, "stride=" + X(m.stride), "@" + X(m.off), "end=" + X(m.end));
  console.log("layer total = " + X(TOTAL) + " (" + TOTAL + "); header-implied stride from layer spacing = " + X(LSTRIDE));
  console.log("embed @" + X(H.off_embed), "rows", H.vocab, "stride", X(EMB_RS), "; final_norm @" + X(H.off_final));
  const sum = H.off_layers + LSTRIDE * BigInt(H.n_layers);
  console.log("off_layers + 28*stride =", X(sum), "== off_final", X(H.off_final), sum === H.off_final ? "✓" : "✗ MISMATCH");
}
function findT(name) { const m = MATS.find(x => x.name === name); if (m) return m; const n = NORMS.find(x => x[0] === name); return n ? { name: n[0], off: n[1], size: n[2] } : null; }
function cmdRow(l, tname, r) {
  const m = findT(tname); if (!m) { console.error("unknown tensor " + tname); process.exit(2); }
  const rowOff = m.stride !== undefined ? BigInt(r) * m.stride : 0n;
  const f = H.off_layers + BigInt(l) * LSTRIDE + m.off + rowOff;
  const va = RAM_BASE + f;
  console.log("layer", l, tname, "row", r);
  console.log("  file  " + X(f) + "  (" + f + ")");
  console.log("  VA    " + X(va));
  console.log("  bytes " + (m.K !== undefined ? X(m.K + (m.K / 16n) * 2n) : X(m.size)));
}
function cmdOff(tname, layer) {
  const m = findT(tname); if (!m) { console.error("unknown tensor"); process.exit(2); }
  console.log("intra " + X(m.off), " abs(L" + layer + ") " + X(H.off_layers + BigInt(layer) * LSTRIDE + m.off), " VA " + X(RAM_BASE + H.off_layers + BigInt(layer) * LSTRIDE + m.off));
}
function cmdElf(path) {
  const out = execFileSync("nm", ["-S", path || "02-baremetal-os/arm64/kernel.elf"], { encoding: "utf8" });
  const rows = [];
  for (const line of out.split("\n")) {
    const m = line.match(/^([0-9a-f]+) ([0-9a-f]+) (.) (.+)$/);
    if (m) rows.push({ addr: BigInt("0x" + m[1]), size: BigInt("0x" + m[2]), type: m[3], name: m[4] });
  }
  rows.sort((x, y) => x.addr < y.addr ? -1 : 1);
  const issues = [];
  let prev = null;
  for (const r of rows) {
    if (prev && r.type.toLowerCase() === "b" && prev.type.toLowerCase() === "b" && r.addr >= prev.addr && r.addr < prev.addr + prev.size)
      issues.push("OVERLAP " + prev.name + " .. " + X(prev.addr + prev.size) + " vs " + r.name + " @" + X(r.addr));
    if (/^(k_cos|k_sin|k_buf[0-9]|k_att|k_ramp|k_logits|k_out|k_invf|q8_x)/.test(r.name) && r.type === "b" && r.addr % 16n)
      issues.push("NEON-MISALIGNED " + r.name + " @" + X(r.addr));
    prev = r;
  }
  const bssEnd = rows.find(r => r.name === "bss_end");
  for (const p of rows.filter(r => /pagetab/.test(r.name))) {
    if (bssEnd && p.addr < bssEnd.addr) issues.push("TABLE INSIDE ZERO-LOOP " + p.name + " @" + X(p.addr) + " < bss_end @" + X(bssEnd.addr));
    if (/l1/.test(p.name) && p.addr % 4096n) issues.push("TTBR MISALIGNED " + p.name + " @" + X(p.addr));
  }
  const want = ["k_buf1","k_buf2","k_out","k_cos","k_sin","k_att","k_ramp","k_buf7","k_buf8","k_buf9","k_logits","bss_end","pagetab_l1","q8_xq","q8_xs","g_dbg1"];
  for (const r of rows) if (want.includes(r.name)) console.log(X(r.addr).padStart(12), X(r.size).padStart(8), r.name);
  console.log(issues.length ? "\nISSUES:\n  " + issues.join("\n  ") : "\nclean: no overlaps, NEON buffers 16B-aligned, tables outside the zero-loop ✓");
  return issues.length ? 1 : 0;
}
function cmdAudit(files) {
  const known = Object.fromEntries(MATS.map(m => [m.name, m.off]));
  let bad = 0, seen = 0;
  for (const f of files) {
    const LINES = fs.readFileSync(f, "utf8").split("\n");
    LINES.forEach((line, i) => {
      const ctx = LINES.slice(Math.max(0, i - 3), i + 1).join("\n");  // label may be on the section comment above
      const m = line.match(/ldr\s+x6,=\s*(0x[0-9a-fA-F]+|\s*\d+)|ldr\s+x6,\s*=(0x[0-9a-fA-F]+|\s*\d+)/)
             && line.match(/=\s*(0x[0-9a-fA-F]+|\d+)/);   // only W-base literal loads count
      if (!m) return;
      // the tensor KEY must appear as a label ("wk:" / "wk at" / "gate/up" style) —
      // bare prose mentions (K=3072 lines etc.) do not count
      const key = ["wq","wk","wv","wo","gate","up","down"].find(t =>
        new RegExp("\\b" + t + "\\b\\s*[:@]").test(ctx))
        // short tensor words as used in loop-body comments: "q:", "k:", "v:", "o "
        || (/(^|[\/*\s])(q|k|v|o)[\s]*:/.test(ctx) ? { q: "wq", k: "wk", v: "wv", o: "wo" }[RegExp.$2] : null);
      if (!key) return;
      const raw = m[1];
      const val = /^0x/i.test(raw) ? BigInt(raw) : BigInt(parseInt(raw, 10));
      seen++;
      if (val !== known[key]) { console.log(f + ":" + (i + 1) + ": literal " + raw + " (" + val + ") for " + key + " but table says " + known[key] + " (" + X(known[key]) + ")"); bad++; }
    });
  }
  console.log(bad ? bad + " WRONG of " + seen : "all " + seen + " tensor literals match the table ✓");
  return bad ? 1 : 0;
}

const [cmd, ...args] = process.argv.slice(2);
if (cmd === "header") cmdHeader();
else if (cmd === "layout") cmdLayout();
else if (cmd === "row") cmdRow(+args[0], args[1], +args[2]);
else if (cmd === "off") cmdOff(args[0], +(args[1] || 0));
else if (cmd === "elf") process.exit(cmdElf(args[0]));
else if (cmd === "audit") process.exit(cmdAudit(args));
else { console.log("usage: memmap.mjs header|layout|row L T R|off T [L]|elf [elf]|audit files..."); process.exit(2); }
