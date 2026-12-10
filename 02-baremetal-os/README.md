# Phase 2: Bare-Metal Bootable Qwen3-0.6B OS in 50 KB of Pure Assembly

A standalone bootable x86-64 operating system that runs **Qwen/Qwen3-0.6B** directly on hardware or KVM with **no Linux, no Windows, no C, no Rust, and no libc**.

- **51,480 bytes** stripped static Multiboot 1 kernel (`FAST_Q8=1`, default: `.text` = 40,307 B, `.rodata` = 6,832 B, `.bss` = 3.1 MiB `NOBITS`, zero dynamic dependencies), or **44,232 bytes** (`FAST_Q8=0`, legacy Q8_0xFP32). This includes the xHCI USB keyboard driver (`shared/usb/`: the controller core `xhci.asm` plus the HID class driver `usb2ps2.asm`, about 6 KB; its DMA buffers are most of the extra `.bss`).
- **74-94 ms cold boot** to interactive `asm-llm>` multi-turn chat with persistent KV-cache across turns, all SMP cores online, and the `.asmbin` v2 (`614 MiB` FP16 scales), v1 (`649 MiB` FP32 scales), or v4 Q4_0 / Q4_K model bound zero-copy from physical RAM on 2 MiB huge pages. The banner prints `Q8_0`, `Q4_0`, or `Q4_K` (and `-mix` / `-all` when some tensors stay Q8 or the embedding is Q4).
- **100% token-exact and byte-for-byte parity** with [Phase 1](../01-qwen3-inference/) across `1..32` vCPUs.
- **134.9 tok/s** decode on QEMU KVM (AMD EPYC 7642, 16 vCPUs; **23.7 tok/s** at 1 vCPU, **118.1 tok/s** at 8 vCPUs, **136.6 tok/s** peak) and **55.4 tok/s** live on a **0 GB disk Proxmox VE VM** (Intel Xeon E5-2670 v3, 12 cores).

![Bare-Metal Qwen3-0.6B OS VGA Console](../assets/baremetal-vga.png)

*Running live on a diskless (`0 GB` storage) Proxmox VE VM booted from the hybrid BIOS+UEFI ISO (Intel Xeon E5-2670 v3, 12 cores, 2 GiB RAM):*

![Running on Real Proxmox VE VM (0 GB Disk, Intel Xeon KVM)](../assets/proxmox-vm250-vga.png)

---

## Prerequisites

- x86-64 CPU with **AVX2 + FMA + F16C**, or AVX + SSE4.1 only with `make os AVX1=1` (Sandy / Ivy Bridge; see [Phase 1: AVX1 build](../01-qwen3-inference/README.md#avx1-build-for-sandy-bridge--ivy-bridge-avx11)).
- Core build & QEMU KVM:
  ```bash
  sudo apt install nasm binutils qemu-system-x86
  ```
- Optional, for building a bootable BIOS+UEFI hybrid ISO (`make os-iso`):
  ```bash
  sudo apt install grub-pc-bin grub-efi-amd64-bin grub-common mtools xorriso
  ```
- An exported `models/qwen3-0.6b-q8_0.asmbin` file (`--scale-dtype fp16` v2 recommended, or legacy v1 `--scale-dtype fp32`; see [Phase 1 setup](../01-qwen3-inference/README.md#1-download-qwenqwen3-06b)).

---

## Build

From the repository root (`FAST_Q8=1` is enabled by default; pass `FAST_Q8=0` for legacy FP32-activation mode):

```bash
make os FAST_Q8=1
make os-check
```

The session limit defaults to one. This single-session build compiles out the
session manager, slot storage, and session commands. Set
`CHAT_SESSIONS=2` through `CHAT_SESSIONS=4` at build time to enable switching,
for example, `make os-run CHAT_SESSIONS=2`. Each session gets about 2 MiB of
private scratch space; KV-cache memory comes from a shared paged pool (see
below), so sessions only use memory for the tokens they actually hold.

Expected output (`FAST_Q8=1`):

```text
-rwxr-xr-x 1 user user 32572 build/asm-llm-os.elf
build/asm-llm-os.elf: ELF 32-bit LSB executable, Intel 80386, version 1 (SYSV), statically linked, stripped
There is no dynamic section in this file.
```

*(The kernel is linked as 64-bit ELF and wrapped into ELF32 via `objcopy -O elf32-i386` for standard Multiboot 1 loaders like QEMU `-kernel` and GRUB2; `boot.asm` transitions immediately into 64-bit Long Mode.)*

---

## Running & Deploying

### Option A: Instant QEMU KVM Boot (~85 ms)

Boot directly in the terminal over COM1 serial (`-nographic`):

```bash
qemu-system-x86_64 -enable-kvm -cpu host -m 2G -smp 16 \
  -kernel build/asm-llm-os.elf \
  -initrd models/qwen3-0.6b-q8_0.asmbin \
  -nographic
```

Or use the Makefile shortcut:

```bash
make os-run MODEL=models/qwen3-0.6b-q8_0.asmbin SMP=16
```

Run a one-shot batch prompt with clean ACPI shutdown:

```bash
make os-run MODEL=models/qwen3-0.6b-q8_0.asmbin SMP=16 \
  CMDLINE='prompt="Explain how a CPU cache works in 3 concise sentences." max_tokens=64 think=0 shutdown=1'
```

Open a live **80x25 VGA GUI window** with PS/2 keyboard input:

```bash
qemu-system-x86_64 -enable-kvm -cpu host -m 2G -smp 16 \
  -kernel build/asm-llm-os.elf \
  -initrd models/qwen3-0.6b-q8_0.asmbin \
  -vga std -serial stdio
```

### Option B: Bootable Hybrid BIOS+UEFI ISO

Packages the 50 KB kernel, GRUB2 Multiboot 1 config, and the 649 MiB `.asmbin` model into a single self-contained `~661 MiB` bootable ISO (`build/asm-llm-os.iso`):

```bash
make os-iso MODEL=models/qwen3-0.6b-q8_0.asmbin
```

Boot the ISO in QEMU KVM (SeaBIOS or UEFI OVMF):

```bash
# Legacy BIOS (SeaBIOS)
qemu-system-x86_64 -enable-kvm -cpu host -m 2G -smp 16 \
  -cdrom build/asm-llm-os.iso -nographic

# UEFI (OVMF)
qemu-system-x86_64 -enable-kvm -cpu host -m 2G -smp 16 \
  -bios /usr/share/ovmf/OVMF.fd \
  -cdrom build/asm-llm-os.iso -nographic
```

UEFI has no VGA text mode. On a UEFI boot GRUB hands the kernel the firmware's GOP framebuffer (`gfxpayload=keep`), and `fbcon.asm` draws the same 80x25 colour console on it: 8x16 cells from the public-domain font8x8 glyphs, scaled 2x on screens of at least 1280x800, centred. 24 and 32 bpp direct-RGB modes below 4 GiB are supported. Other modes, or no framebuffer, fall back to the serial console. BIOS boots are unchanged and keep real VGA text mode. To see the screen under OVMF, drop `-nographic` and add `-serial stdio`. On a UEFI board the firmware's USB-to-PS/2 emulation is usually off, so the kernel drives a USB keyboard on an xHCI controller itself (`shared/usb/usb2ps2.asm` on top of `shared/usb/xhci.asm`: boot-protocol keyboards, no hubs, devices present at boot) and feeds the same scancode path as the i8042. A PS/2 keyboard and COM1 serial work as before; a board with no COM1 is handled.

### Option C: Deploying on Proxmox VE (0 GB Disk VM)

Because the entire OS and model live inside the ISO and run out of RAM, the VM needs **zero hard disks**.

1. Upload `build/asm-llm-os.iso` to your Proxmox node's ISO storage (`local` -> **ISO Images** -> **Upload**, or `scp` into `/var/lib/vz/template/iso/asm-llm-os.iso`).
2. Create and start a diskless VM on the Proxmox host (pick an unused `<vmid>`, e.g. `250`):

```bash
qm create 250 \
  --name asm-llm-os \
  --machine pc \
  --bios seabios \
  --cpu host \
  --cores 12 \
  --memory 2048 \
  --balloon 0 \
  --vga std \
  --serial0 socket \
  --ide2 local:iso/asm-llm-os.iso,media=cdrom \
  --boot order=ide2

qm start 250
```

3. Interact either through the Proxmox web UI (**noVNC Console**, VGA + PS/2 keyboard) or over the virtual serial port:

```bash
qm terminal 250
```

*(Note: `--cpu host` is required so the VM exposes AVX2 + FMA, and `--balloon 0` ensures 2 GiB of contiguous guest RAM for the 649 MiB model plus the KV-cache pool, which grows on demand.)*

---

## Interactive Multi-Turn Chat & Kernel Cmdline

### Interactive Console (`asm-llm>`)

By default, the bare-metal console runs in **multi-turn chat mode with persistent KV-cache**: each new user turn prefills only the new Qwen3 chat tokens starting at `g_chat_pos` without recomputing earlier turns, closes every assistant turn in the KV-cache with `<|im_end|>\n`, and displays live context usage (`ctx=X/2048`) in the decode stats line. When the KV-cache approaches `max_seq` (`pos + n_prompt + 64 >= max_seq`), it prints `[chat] context full, resetting KV-cache` and resets cleanly. If booted with `prompt="..."` and `shutdown=0`, the initial batch turn stays in the first session's KV-cache so you can continue that conversation in the REPL.

When built with `CHAT_SESSIONS > 1`, the console supports up to that many switchable chat sessions. Each session has a private block table and inference workspace; all sessions point to the same zero-copy model weights. Inference is serialized on the single console. This is session separation, not user authentication or simultaneous network access.

**Paged KV-cache.** The KV-cache is split into blocks of 32 token positions (about 7 MiB each for Qwen3-0.6B). Each session maps logical blocks to physical blocks through its own block table, and all sessions draw from one shared pool. Blocks are mapped on demand as a conversation grows, returned to the pool by `/clear`, `/bench`, a context-full reset, or a `ctx_shift` that drops old turns, and zeroed before another session reuses them. `ctx=N` therefore sets the maximum length of a conversation, not memory reserved up front. If the pool runs out, generation stops with `[kv] out of KV-cache memory` and the session keeps its history; `/clear` a session to free its blocks. `/sessions` shows each session's position and mapped blocks, plus the pool size and free count.

Both PS/2 keyboard (VGA) and COM1 serial (`115200 8N1`) are polled simultaneously. Type any message and press Enter, or use a built-in command:

`/sessions` and `/use N` are included only in builds with `CHAT_SESSIONS`
greater than one. In single-session builds `/new` is an alias for `/clear`.

| Command | Action |
|---|---|
| `/clear`, `/reset` | Clear the current session's conversation history and return its KV blocks to the pool |
| `/more` | Continue a reply that was cut at `max_tokens` (the cut leaves the assistant turn open; any other input closes it first). Prints a hint when a reply is cut; "nothing to continue" otherwise |
| `/think` | Enable Qwen3 `<think>...</think>` reasoning mode |
| `/nothink` | Disable reasoning mode (direct answers, default) |
| `/tokens <text>` | Count the proposed prompt with the loaded tokenizer and current raw/think settings. Includes chat-template tokens in chat mode, before context-length clipping. Preserves history and pending `/more` continuation. |
| `/status` | Print one versioned JSON readiness record with the active core count and live chat context usage |
| `/bench` | Reset KV-cache and run built-in latency/throughput benchmark prompt |
| `/tlog`, `/tlog dump`, `/tlog wrap`, `/tlog nowrap`, `/tlog clear` | `TLOG=1` builds only. A bare `/tlog` shows the usage and the state; any other unrecognised `/tlog ...` line shows the usage. Token log of the current session: how many tokens it holds (of its capacity), how many were recorded and how many were not, and whether it overwrites when full; or print the kept token ids, oldest first, as one comma separated line; or switch overwriting on or off (all sessions); or `/tlog clear`, which shows what the log holds and asks for `/tlog clear yes`, which empties the current session's log (its counts and full-ring notices start again; other sessions are not touched). See `tlog=` |
| `/clock` | Print TSC MHz vs effective frequency from APERF/MPERF (`0` / `n/a` when APERF does not increment, e.g. QEMU TCG) |
| `/turbo on`, `/turbo off` | Apply or park the performance policy (EIST/HWP or `PERF_CTL`). Turbo is on at boot. Bare `/turbo` prints the current clock. |
| `/new` | Multi-session builds: allocate a fresh isolated session and switch to it. Single-session builds: same as `/clear` |
| `/sessions` | List active sessions with their position and KV blocks, plus pool usage (multi-session builds only) |
| `/use N` | Switch to active session `N` (multi-session builds only) |
| `/halt` or `/quit` | Trigger clean ACPI S5 poweroff |
| `/reboot` | Hard reset: `0xCF9 <- 0x02, 0x06, 0x0E` first, then 8042 pulse if present (skipped if port `0x64` reads `0xFF` or stays full), then triple fault. Serial markers: `rst:cf9`, `rst:kbc`, `rst:tf`. |
| `Ctrl-R` or serial BREAK | Same hard reset, works at any time over COM1, including mid-prefill/mid-generation (polled once per token) |
| `/help` | Show available console commands |

### Multiboot Kernel Cmdline Options

Pass via QEMU `-append "..."`, `make os-run CMDLINE='...'`, or `make os-iso CMDLINE='...'`:

| Option | Default | Description |
|---|---:|---|
| `prompt="..."` | *(none)* | Run a batch prompt immediately after boot (preserved in KV-cache if `shutdown=0`) |
| `max_tokens=N` | `128` | Maximum tokens to generate per prompt |
| `ctx=N` | `2048` | KV-cache context length |
| `threads=N` | `0` | Limit active SMP cores (`0` = all online cores) |
| `think=0\|1` | `0` | Enable or disable Qwen3 reasoning mode |
| `raw=0\|1` | `0` | Skip Qwen3 chat template |
| `ctx_shift=0..90` | `0` | `0`: when the context is full the whole chat is reset (unchanged). `P > 0`: drop only the oldest whole turns and keep the newest ones that fit in P% of the context (the first 4 tokens always stay). The KV-cache is moved in place, not recomputed, so it is instant; the kept turns are approximate. `raw=1` and the qwen35 kernel (its DeltaNet state cannot be rolled back) still reset |
| `single_turn=0\|1` | `0` | Disable multi-turn KV-cache retention (`0` = multi-turn chat by default) |
| `temp=F` | `0.0` | Sampling temperature (`0.0` = greedy) |
| `topp=F` | `0.95` | Top-p threshold |
| `seed=N` | `42` | PRNG seed |
| `print_tokens=0\|1` | `0` | Print `PROMPT_TOKENS:` and `GEN_TOKENS:` markers |
| `shutdown=0\|1` | `0` | Power off via ACPI after batch prompt completes |
| `selftest=0\|1` | `0` | UEFI boots: also run the RAM read/write and heap allocation tests above 4 GiB (skips the loaded model) |
| `tlog=KiB` | `1024` | `TLOG=1` builds only. Size of the token log, per chat session (with `MAX_CHAT_SESSIONS=4` the heap holds 4 of them): a buffer that records every prompt token that is prefilled and every token generated, 4 bytes each (1 MiB = 262,144 tokens), allocated from the heap before the model. `/clear` and context resets leave it alone, so it keeps the whole history while the KV-cache holds only the context. When less than one more turn fits (`ctx` + 2 x `max_tokens`, at most half the log) a notice is printed once, so there is still room to `/tlog dump` before anything is lost. When it is full it stops recording (the rest is counted as not recorded and a notice is printed once) unless overwriting is on. `0` turns it off. Every session has its own log and records only its own tokens |
| `tlog_wrap=0\|1` | `0` | `TLOG=1` builds only. `1`: a full token log overwrites its oldest tokens instead of stopping (`/tlog wrap` and `/tlog nowrap` change this while running) |
| `taps=0\|1` | `0` | qwen35 kernel only: print one `TAP` line (f64 sum, sum of abs, sum of squares, first 8 values) per layer and position, for comparison with a reference via `scripts/diff_taps.py` |
| `logits=0\|1` | `0` | qwen35 kernel only: print the top-5 logits (`LG id:f32bits`) of every sampled token |
| `batch=N` | `32` | Prefill chunk size (`0`/`1` = token by token); batched prefill is bit-identical |

---

## Token log (`TLOG=1`)

`make os TLOG=1` (output `build/asm-llm-os-tlog.elf`, its own object directory) keeps a log of every token the kernel prefills and generates, one ring per chat session, with `/tlog` to look at it. It is off by default; without it the kernel has none of its code or hooks. The log is in RAM: it survives `/clear` and context resets, not a reboot. It holds the prompt tokens as prefilled and the reply tokens as printed: the end-of-reply token and the `<|im_end|>` and newline that close a turn in the KV-cache are not recorded. A `/bench` run's prompt and reply go into the current session's log too. Size: `TLOG=1` adds 2,600 bytes to the kernel (65,824 against 63,224 at the time of writing; about 2.4 KB of it is `.text` and `.rodata`); the rings themselves come from the heap at boot (`tlog=KiB`).

## Architecture Overview

Phase 2 compiles the exact same `shared/math.asm`, `shared/matmul.asm`, `shared/tokenizer.asm`, and `shared/transformer.asm` with `-DBARE_METAL -DFAST_Q8=$(FAST_Q8)` and pairs them with 4,167 lines of bare-metal OS code:

- **Boot & Long Mode (`boot.asm`, `linker.ld`):** verifies Multiboot 1 magic (`0x2BADB002`), zeroes `.bss`, builds 4-level 2 MiB huge-page identity tables covering `0..4 GiB` (with `0xFE000000..0xFFFFFFFF` marked Strong Uncacheable for Local APIC MMIO), enters 64-bit Long Mode, installs a 32-entry exception IDT, verifies `XSAVE + AVX + AVX2 + FMA + F16C` via CPUID, and initializes `CR0`/`CR4`/`XCR0=7`/`MXCSR`.
- **Zero-Copy Weights & Physical Arena (`runtime.asm`):** binds the `.asmbin` (v2 FP16 scales or v1 FP32 scales) Multiboot module directly at its physical address (validating `"ASML"` magic) and carves the scratch arena and paged KV-cache blocks (allocated on demand) from the largest usable Multiboot memory-map region, zeroing them with AVX2.
- **Bare-Metal SMP (`smp.asm`):** parses ACPI RSDP -> RSDT/XSDT -> MADT (`"APIC"`) with a Local APIC broadcast fallback, installs a position-independent 16->32->64-bit trampoline at `0x8000`, wakes all AP cores via Local APIC `INIT-SIPI-SIPI`, enables AVX2/FMA/MXCSR identically on every core, and dispatches both `matmul_q8_0` and `gqa_attn_range` (`FAST_Q8=1`) with a lock-free cache-line-isolated spin-barrier.
- **Hardware Drivers (`drivers.asm`):**
  - **COM1 Serial (`0x3F8`, 115200 8N1):** raw UTF-8 TX and RX.
  - **UEFI framebuffer console (`fbcon.asm`):** on UEFI boots, the 80x25 cells are kept in a shadow buffer and painted onto the GOP framebuffer passed by GRUB (Multiboot 1 video flag, 24/32 bpp). Only changed cells are repainted.
  - **80x25 Color VGA (`0xB8000`):** colored boot banner, hardware scrolling, batched CRTC cursor updates, and UTF-8 decoding with Cyrillic-to-ASCII fallback on VGA while streaming raw UTF-8 to COM1.
  - **PS/2 Keyboard (`0x60`/`0x64`):** scancode set 1 to ASCII (Shift, Backspace, Enter).
  - **PIT Channel 2 + RDTSC:** 20 ms hardware PIT calibration for accurate nanosecond boot/prefill/decode profiling.
  - **ACPI Poweroff:** QEMU/Bochs ACPI S5 ports (`0x604`, `0xB004`, `0x4004`) plus `isa-debug-exit` fallback.

---

## Qwen3.5-2B

Qwen3.5-2B is a hybrid model: 18 Gated DeltaNet layers (linear attention with a recurrent state and a short causal convolution) and 6 full-attention layers with an output gate and partial RoPE, tied embeddings, 248k vocabulary. It runs on a second kernel that is selected at build time, like `FAST_Q8`: `make os-qwen35` (equivalent to `make os MODEL_ARCH=qwen35`) assembles the shared sources with `-DQWEN35=1` and writes `build/asm-llm-os-qwen35.elf` (52,376 bytes with `FAST_Q8=1`, 48,840 with `FAST_Q8=0`). The default build is unchanged: it produces the same kernel as `main`, byte for byte, and reads `.asmbin` v1/v2. The qwen35 kernel reads only `.asmbin` v3 (layout in [scripts/ASMBIN_V3.md](../scripts/ASMBIN_V3.md)) and rejects other versions. At load it checks the v3 header, the layer descriptor table and every tensor extent against the module size, and stops with an `error: ...` line if the file is damaged or has a shape it cannot run.

```bash
# Export (Qwen3.5 is detected from config.json and written as v3, about 2.0 GB)
python3 scripts/export_weights.py --model-dir models/qwen3.5-2b-bf16 --out models/qwen35-2b-q8_0-v3.asmbin

make os-qwen35
qemu-system-x86_64 -enable-kvm -cpu host -m 4G -smp 8 \
  -kernel build/asm-llm-os-qwen35.elf \
  -initrd models/qwen35-2b-q8_0-v3.asmbin \
  -nographic

# Makefile shortcuts (RAM defaults to 4G with MODEL_ARCH=qwen35)
make os-run MODEL_ARCH=qwen35 SMP=8 CMDLINE='prompt="Say hi in 5 words." print_tokens=1 shutdown=1'
make os-iso MODEL_ARCH=qwen35 MODEL=models/qwen35-2b-q8_0-v3.asmbin
make os-iso-dual     # one ISO, GRUB menu: MODEL on the default kernel, MODEL2 on the qwen35 kernel
python3 scripts/verify_qwen35.py --smp 1,4,8,16
```

The module is about 2 GB, so the guest needs `-m 4G`. The chat template is the same as for Qwen3 (`think=0` appends `<think>\n\n</think>\n\n` to the assistant turn, `think=1` appends `<think>\n`); there is no system prompt.

Checks:
- `scripts/verify_qwen35.py` boots the kernel on a fixed prompt and compares the prompt token ids and the generated ids with the Hugging Face float32 reference stored in `scripts/qwen35/golden_2b.json`. `scripts/qwen35/ref_numpy.py` is a small numpy implementation of the same model used to cross-check the layer math. Prompt `Say hi in 5 words.` gives the 19 reference prompt ids and `Hello there!` (ids 9419, 1017, 0) at 1, 4, 8 and 16 vCPUs.
- `scripts/test_model_check_v3.py` boots damaged copies of the v3 file (truncated, descriptor table or a tensor past the end, unknown flag bits, unknown layer type, ...) and expects each one to stop with its own error line.
- Greedy tokens are identical across vCPU counts on the prompts tried.
- Against the Hugging Face float32 reference, three longer prompts (Italian, code with indentation, a 150-token paragraph; 32 generated tokens each) follow the reference until one position each (tokens 21, 31 and 5), where the reference's two best candidates were 0.004, 0.076 and 0.033 logit apart; the text stays coherent. On the code prompt the logit difference to the reference is about 0.085 rms, the same size as for an independent numpy int8 emulation of this kernel (0.079), so the flips look like W8A8 rounding noise. This was analysed in depth on that one prompt only.

Measured on QEMU KVM (AMD Ryzen AI 9 HX 370 host): decode about 30 to 34 tok/s at 8 vCPUs (32 to 64 generated tokens) and about 19 tok/s at 1 vCPU; prefill about 37 tok/s (it runs token by token).

Limits:
- The tokenizer has no regex pre-tokenizer, so text is merged as one BPE stream. On 83 test prompts (21 run through the kernel, the rest through a replica of its merge algorithm) 29% tokenized differently from the Hugging Face tokenizer; the differences were whitespace runs, indentation and word-boundary re-segmentation, and prose prompts matched. Code and indented text are the likely trouble spots.
- Needs 4 GiB of guest RAM.
- Prefill is not batched.
- Tested at positions up to about 190. Sampling with `temp` > 0 was not tested for this model.
- `FAST_Q8=1` (the default) is the configuration that was tested most. `FAST_Q8=0` passes `scripts/verify_qwen35.py` at 1 and 8 vCPUs.

---

## Verification & Benchmarks

### Automated Verification Suite

```bash
python3 scripts/verify_os.py --model models/qwen3-0.6b-q8_0.asmbin --run-dir runs/os-verify
```

All 5 parity prompts (English technical, English concise, Russian UTF-8, arithmetic word problem, `--think` mode) match Phase 1 (`build/asm-llm`) **100% exact** in prompt tokens, generated tokens, and raw UTF-8 bytes.

### KVM SMP Scaling (`FAST_Q8=1`, `.asmbin` v2 FP16 Scales, AMD EPYC 7642, 34 prompt tok, 64 gen tok, greedy)

| vCPUs (KVM) | SMP Online | Boot Ready (ms) | Boot -> 1st Tok (ms) | Prefill (ms) | Prefill (`tok/s`) | Decode (ms) | Decode (`tok/s`) | Parity vs Phase 1 |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 1/1 | 73.47 | 1161.48 | 1071.98 | 31.72 | 2685.04 | **23.46** *(peak 23.67)* | **Exact (64/64)** |
| 4 | 4/4 | 84.10 | 425.11 | 324.82 | 104.67 | 805.95 | **78.17** *(peak 78.89)* | **Exact (64/64)** |
| 8 | 8/8 | 84.54 | 316.71 | 215.93 | 157.46 | 529.53 | **118.97** | **Exact (64/64)** |
| **16** | **16/16** | **84.88** | **312.87** | **211.89** | **160.46** | **466.88** | **134.94** *(peak 136.63)* | **Exact (64/64)** |
| 24 | 24/24 | 94.27 | 288.75 | 178.32 | **190.67** | 473.44 | **133.07** | **Exact (64/64)** |
| 32 | 32/32 | 89.84 | 313.82 | 203.53 | 167.05 | 475.72 | **132.43** *(peak 133.75)* | **Exact (64/64)** |

*(Because `boot.asm` identity-maps guest RAM with 2 MiB huge pages, the bare-metal kernel avoids 4 KiB page-table walks across the 614 MiB model and outperforms both Linux `mmap()` Phase 1 and `llama.cpp` CPU `Q8_0` at every thread count.)*

### Live Proxmox VE VM (Intel Xeon E5-2670 v3, 12 Cores, 2 GiB RAM, 0 GB Disk, BIOS GRUB ISO)

| Prompt | Prompt Tokens | Generated Tokens | Prefill | Decode |
|---|---:|---:|---:|---:|
| CPU cache explanation (3 sentences) | 25 | 52 | 286.20 ms (**87.35 tok/s**) | 920.15 ms (**55.43 tok/s**) |
| Alice & Bob apples word problem | 39 | 96 | 446.86 ms (**87.28 tok/s**) | 1770.49 ms (**53.66 tok/s**) |

---

## arm64 port (`arm64/`)

Bare-metal AArch64 kernel (Phase-2 port, in progress — the two-token prefill core is done,
see "stage 8" below; what remains vs x86 is listed in the known-gaps bullet): boots on `qemu -M virt` at EL1,
flat ET_EXEC at `0x40080000`, zero libc, GAS/`armv8-a` (see
[`../shared/arm64/Makefile.defs`](../shared/arm64/Makefile.defs) for ISA variants — same
toolchain story as the Phase-1 port).

- **Build / run:** `make -C 02-baremetal-os/arm64`, then `make -C 02-baremetal-os/arm64 qemu-run`
  (qemu loads the 614 MB `.asmbin` via `-device loader` — allow ~20 s before the banner appears).
  The kernel links the **same** `shared/arm64/math.S` + `shared/arm64/matmul.S` objects as the
  Phase-1 Linux port, and boots with `CPACR_EL1.FPEN=1` (FP trap at EL1 reset is EC=0x07 —
  the first bare-metal kernel run proves it: rmsnorm/dot match bit-exact at EL1).
- **Enabled:** 4-level identity-map MMU (1 GB block pages, `SCTLR.M` only), ARM architected
  timer (CNTPCT_EL0 uptime), a 2 KB exception vector table (16 slots x 128 B; sync/others
  panic with `ESR_EL1`/`FAR_EL1`, the EL1h IRQ slot routes to a real handler), GIC-400 with
  the EL1 **virtual** timer (PPI 27) and PL011 RX (SPI 33) delivered as live IRQs (boot banner
  prints the count), and a WFI-idle UART REPL (echo + `Ctrl-A X` quit + 256-byte hard cap
  for piped stdin).
- **Shared-kernel smoke test (runs every boot):** `rmsnorm_avx2` on an all-ones row with
  `eps=1e-6` must produce `1/sqrt(1+eps)` bit-exact (validates the eps fix path at EL1), and
  `dot_f32_avx2` must return exactly `64.0f` — prints `[test] ... rmsnorm+eps dot [ok]`.
- **model_check:** magic, version 1..2, 8 header dims non-zero, `dim<=16384 && dim%32==0`,  A final integrity stage (HDR_CHECK, u64 @ header byte 120 — position-weighted sum of the
  file's u64 words) refuses corrupted copies that pass every structural rule; the slot is
  written by the exporter and verified by both engines. The bare-metal loader does not
  run it (its tensor walk already reads and rotsums the hottest regions; a full-file
  scan at EL1 is a known follow-up).
  tied-emb + QK-norm flags, `HT_MASK==0x7FFFF` — each violation prints its own `[ERR]` line.
- **tensor walk (every boot):** pure-header navigation over the real `.asmbin` — embed/layers/
  final sections must fit each other and the declared file size (within the 896 MiB RAM
  window); rolling rotsum over embedding row 0 must equal `0x815C2055` and `final_norm[0]`
  must equal `3.9375f` (offline goldens from the real file) →
  `[test] model tensor walk @EL1: sections-fit, embed-rotsum, norm0 [ok]`.
- **prefill stage 1 (every boot, real model only):** `dequant_row_q8_0` of embedding row 0 →
  `rmsnorm_avx2` with the **final-norm weights from the file** and the **eps from the header**
  (the eps-fix path, now exercised on real data); whole-vector rolling rotsums must match
  `h0=0x93AB4931` / `normed=0xEF01E12A` — generated offline by
  `arm64/tests/stage1_golden.py` (numpy, independent code path; fmla ordering replicated
  with f64 intermediates). → `[test] prefill stage1 @EL1 ...: h0+normed [ok]`.
- **prefill stage 2 (every boot):** the stage-1 output is Q8_0-quantized (kernel semantics:
  scale=amax/127, RNE, clamp) and a real int8×int8 matmul runs over layer-0 `q_proj` rows
  0..15 (in-layer offset 9216 B after the four norm vectors); output rotsum must equal
  `qkv=0xBA14DBC1` — the golden's fmla is single-rounding fused, matching the kernel exactly.
  → `[test] prefill stage2 @EL1 (quant x, q_proj x16): qkv [ok]`.
- **prefill stage 3 (every boot):** full layer-0 attention inputs at EL1 — `init_rope_freqs`
  (64 f64, **bit-exact against the same kernel captured natively under Linux**: cross-OS
  engine equivalence), `compute_rope_cs` at pos 0 (f32 cos==1.0, sin==±0.0), and complete
  q/k/v projections (2048+1024+1024 rows, 8.4 MB of real weights) with rotsum goldens
  `q=0x1EAD913D k=0x02325CDE v=0x25CB2D3D` (stage3 in `arm64/tests/stage1_golden.py`).
  → `[test] prefill stage3 @EL1 (rope, cs@0, full qkv): rope cs q k v [ok]`.
- **prefill stage 4 (every boot):** `rope_apply_avx2` identity at pos 0 (synthetic nonzero
  ramp — x·1 ± p·0 == x bit-exact, order-sensitive checksum before/after) plus the full
  layer-0 MLP input: gate/up projections, 3072+3072 rows (intra-layer offsets 6693888 /
  10036224 — the running sum of all nine tensors equals `layer_stride` exactly).
  Goldens `gate=0x46BA1ADC up=0x5FD62F11`.
  → `[test] prefill stage4 @EL1 (rope-id@pos0, gate, up): identity gate up [ok]`.
- **attention for token 0 (every boot):** causal attention degenerates to a gather at pos 0 —
  `softmax_avx2` over one score must yield exactly 1.0 (checked), then `att[h*128:]=v[(h/2)*128:]`
  under the GQA head map, quantized at K=2048 and projected through wo (intra-layer 4465664,
  row stride 2176), plus the `vec_add_avx2` residual. Goldens `o_out=0x7BA6EFD1 resid=0xDFF3A5B2`.
  → `[test] attention@0 @EL1 (softmax1, gqa, o_proj, resid): sm o_proj resid [ok]`.
- **full layer 0, MLP half (every boot):** post-attention RMSNorm (weights at intra-layer 5120 —
  the fourth norm vector: input 4096 + q_norm 512 + k_norm 512), gate/up re-projected through the
  post-norm activations, `silu_mul_avx2` (in place; its `fast_expf` poly is bit-replicated by the
  golden generator, register-reuse included), down projection (K=3072, intra 13378560, row stride
  3264) and the second residual. Goldens `h1n=0x1BE4BF63 sl=0x1A76AA0B down=0xD9A01B8E h2=0x90F49F62`;
  after this k_buf1 holds the **layer-0 output for token 0** — the running hidden state.
  → `[test] mlp@0 @EL1 (postnorm, silu, down, resid): pn silu down h2 [ok]`.
- **MMU:** TCR.T0SZ=39 makes L1 the walk start; TTBR0 = the 4 KiB-aligned L1 block table;
  37 identity 1 GiB entries; IPS=40 bits (A72 PARange). TCR.IPS=0 means 32-bit PA: every
  4 GiB+ block (qemu RAM base!) faults as address-size-L1 — found via AT S1E1R self-test.
- **stage 7 (full prefill) is green:** all 28 layers run end to end — per-layer
  input_norm → QKV (incl. per-head Q/K RMSNorm, pos-0 rope = identity) → GQA gather →
  o_proj → residual → postnorm → gate/up → silu·up → down → residual, checked against
  the per-layer rotsum table in tests/layer_goldens.txt (generated by tests/fullchain.py,
  bit-for-bit the same kernel semantics). Then final RMSNorm (0xF2852243), tied-embedding
  logits over all 151936 vocab rows (0x88EADDC2) and argmax → **token 12478 — the very
  next token the phase-1 engine generates on the same prompt**. Full boot on qemu
  cortex-a72 ≈ 8 min incl. the 614 MB loader. (The earlier "one-byte v divergence" was a
  red herring: the loop body had been half-rewritten; the printed actual/golden pair
  compared a truncated h1 against the full-layer golden. Full body + honest table =
  first-try match on all 28 layers.)
- **Offset discipline:** every tensor offset in the kernel is a decimal literal derived
  from shared/arm64/tools/memmap.mjs (`layout` derives the intra-layer table from the
  .asmbin header and proves off_layers + 28·stride == off_final; `elf` checks symbol
  overlaps and NEON alignment; `audit` re-checks the literals). Hand-computed hex was the
  source of three separate bugs; it is now banned.
- **MMU bring-up is self-checked:** the boot code runs `AT S1E1R` on a 4 GiB and a low VA
  right after enabling translation and hard-hangs unless both translate — because a broken
  table can look alive for a while (TLB-cached) and die only at the first cold address.
- **Known gaps (vs the x86 Phase 2):** PSCI/SMP unavailable at EL1 under qemu virt (SMC traps
  to the vector table — no EL2/EL3 firmware in this test config); no framebuffer, chat loop,
  or the multi-token chat loop — layer 0 for token 0 now runs END TO END through the shared
  kernels (stages 3-6: Q/K/V, RoPE, attention, o_proj, gate/up, SiLU·up, down, both residuals);
  what remains is wiring it into a g_ctx loop over all 28 layers, the KV cache for pos>=1
  (attention stops degenerating), logits head + argmax, and sampling; the transformer orchestration (`shared/arm64/transformer.S`) still needs
  a runtime-struct port (mmap arena → fixed RAM carve-out) before a forward pass can run;
  the REPL polls RDR in a plain loop (the UART IRQ only wakes WFI — an RX ring in the handler
  is the next step); `Ctrl-A X` needs a real UART terminal (piped stdin shows the hard-cap
  exit instead).

## stage 8 (two-token prefill) — GREEN

Generic GQA attention (scores via dot_f32 + fmul 1/sqrt(128), softmax over t+1, per-position
FMADD into k_att2) replaces the pos-0 gather; KV caches (28x2) in bss; rope via
compute_rope_cs+rope_apply at t>0; token bounce reloads embed row 872. At t=0 the body is
provably bit-equal to the gather (softmax of one element is exactly 1.0). Boot now prints
56 per-layer dots (tok0 x28, tok1 x28 — goldens re-baked from the FIXED reference, see
below), then final-norm and the tok1 hf check ([ok]); logits + argmax remain tok0-only.

Post-mortem — it took 38 boots because there were TWO bugs and the second hid behind the
first, in the reference, not the kernel:

1. **compute_rope_cs never replicated the cos/sin table's back half** (fixed in bac6c2d):
   rope_apply reads a full head_dim block, so the contract is front-half frequencies +
   back-half replication. The x86 engine got pre-replicated tables from the host-side .bin
   builder; the ARM runtime builder wrote only the first half. Invisible at pos 0 (rope
   skipped) — everything pos>0 touched was poisoned: the hi half of every roped q/k head
   computed hi'*0 + lo*0 = 0.
2. **The Python reference rounded the rope angle to f32 before the f64 sincos** (fixed in
   74e9fe7): the kernel multiplies the f64 pos by the f64 inv_freq row and calls
   fast_sincos_f64 on the exact product; the replica did float32(inv*pos) first, moving
   ~35% of the 128 pos-1 table entries by 1 ulp. That is 34 q-words and 12 k-words of
   layer-0 bit flips, and every tok1 golden baked from it was stale — the kernel's
   "wrong-looking" h2 (0xD31806AF) had been RIGHT since v19.

Probe discipline earned the hard way (all four are traps in kernel.S comments):
- anchors in text patches must span the COMPLETE instruction group they move — twice a
  probe insert swallowed the k-mm "mov x0, x25 / ldr x6, =2237440" pair and the dangling
  "add x0, x0, x6" read a matmul-clobbered x6 (external abort at layer 0, FAR just past
  the model window).
- write_cstr_raw clobbers x0-x4; print_u64_raw also clobbers x8 and x20; the per-head walk
  must not live in x21/x22 (off_layers/layer_stride) — a dump block in them corrupts every
  LATER layer silently and looks like a data bug.
- any probe register save/restore must execute on EVERY path through its guard: the v20
  panic was a tok0 fall-through hitting "ldr x20, [g_dbg1+48]" before any tok1 store had
  initialized the slot (rotchk scratch from stage 2 made x13 blow the 40-bit VA).
- rotsum dumps must zero the full 64-bit accumulator ("mov x6, xzr", not "mov w6, wzr")
  and re-establish their base registers AFTER write_cstr_raw, not before.

The tok1 per-layer table and hf golden now come from tests/prefill2.py after both fixes:
layer 0 h=0xd31806af ... layer 27 h=0x7b9a6ce0, hf=0x1c1919b9.
### Query an idle guest from the host

Start the kernel with a dedicated COM1 socket on the loopback interface. QEMU
waits for the first client before booting. This example uses software emulation.

```sh
make os
qemu-system-x86_64 -accel tcg -cpu max -m 2G -smp 2 \
  -kernel build/asm-llm-os.elf -initrd models/qwen3-0.6b-q8_0.asmbin \
  -display none -monitor none -nic none \
  -serial tcp:127.0.0.1:4444,server=on,wait=on
```

In a second terminal, run `python3 scripts/os_status.py --wait-boot` for the
first connection. Run `python3 scripts/os_status.py` for subsequent checks.
Use `--timeout 60` for a slow boot. A successful probe writes one JSON object
to stdout and exits 0. Connection, timeout, and protocol failures exit 1.

The command runs on the same input loop as chat. Give the probe exclusive use
of an idle console with an empty input line. During generation the guest polls
for reboot keys and can discard serial input. A timeout therefore cannot
distinguish a busy guest from an unresponsive one. The loopback socket exposes
the full guest console to local clients.

The guest prefixes the JSON line with `LLM_STATUS `. Version 1 reports
`ready` after model initialization, `cores` from SMP initialization,
`context_used` from the live chat position, and `context_capacity` from the
active model context. The probe strips the prefix. To run the integration
test with synthetic weights, use `python3 scripts/test_os_status.py`.
