# Bare-metal GPU OS and R610 firmware builders

The RTX 3090 path boots from UEFI, starts the signed GA10x GSP-RM firmware, creates Ampere compute and DMA channels, and submits SM86 kernels for Qwen3.5 and Qwen4 inference. `make qwen35-efi` builds `build/BOOTX64_QWEN35.EFI`. The root README records the hardware configurations, GGUF media commands and measured decode rates. [Hardware results and media instructions](../../README.md)

## LAN console and API

Connect to the IPv4 address and port printed by `/net`. Use the boot token in the built-in chat page at `/` or pass it in an `Authorization: Bearer <token>` header to `/v1/models`, `/v1/chat/completions`, `/screenshot`, `/apps/<name>` and `/preview` (`POST /v1/chat/completions` requires `Content-Type: application/json`; pass `NASMFLAGS=-DCORS_ALLOW_ANY` at build time if cross-origin browser access is needed). The HTTP Host must be `<appliance-ip>:8080`. `GET /health` returns `{"status":"ok"}`. `GET /screenshot` returns the screen as a BMP image (`curl -H "Authorization: Bearer <token>" http://<appliance-ip>:8080/screenshot -o screen.bmp`). Writable HTML, including the `patch_web_ui` preview, is sandboxed. The credential-entry page comes from the EFI image.

Only the local keyboard or serial console can enable remote tools with `/httptools on`. The local `/tools` permission must also be on. `/httptools off` or `/reset` disables remote tools again. The listener uses plaintext HTTP. [Security and disclosure policy](../../SECURITY.md)

### SM86 Qwen4 GSQ-RCO

For the full IQ3_S first split (including block 40) and its BF16 PLE companion,
build with `make qwen35-efi TARGET=nvidia-ga10x GGML_COMMON=/absolute/path/to/ggml-common.h SASS_DEFINES="-DGSQ_MMQ -DMTP_K=3"`.
Use the same flags for `iso` or `usb-img` with `GGUF` and `PLE_GGUF`. The bridge
has no command-line parser: explicitly setting K (1, 2 or 3) requests MTP
and starts the UI at temperature zero. A nonzero temperature uses regular
sampling. Omit `-DMTP_K=3` for trunk-only GSQ. This profile caps FP16 KV at
8192 tokens for QSA and rollback headroom. A successful build does not
validate token parity or throughput on hardware.

## The USB boot drive

On the Qwen image the OS can read and write the USB drive it was booted from, after ExitBootServices, with its own driver: USB mass storage (Bulk-Only Transport, SCSI) on the xHCI controller that also runs the keyboard. On top of that it reads and writes files on the drive's `LLM_ASM_DATA` partition (FAT16 or FAT32), leaving the EFI boot partition untouched; on older images or `--data-mib 0` images with no `LLM_ASM_DATA` partition it falls back to the boot partition.

| | |
|---|---|
| Which drive | The one the firmware loaded `BOOTX64.EFI` from. The loader reads the partition's GPT GUID (or MBR signature) and first block from the EFI device path before ExitBootServices; a drive is kept only if its partition table has that partition. Booted from a CD or the network, the first drive with an EFI System Partition (or, on an MBR disk, a FAT partition) is taken. Once the boot drive is verified, a valid `LLM_ASM_DATA` partition on that same GPT disk is used for files instead of the EFI boot partition. |
| Boot line | `USB: xHCI 7a60 spad 31 ports 26 p2:S p5:K`: `S` is the boot drive, `s` a drive that was refused. Then `DISK: <name>, <size> MiB, data partition at block <n> (<size> MiB, FAT32)` (or `boot partition at block <n>` when the image has no `LLM_ASM_DATA` partition, or `no files: <reason>` in place of the file system). The shell command `disk` prints the same, or why there is no drive. |
| Where it can be | On a root port (USB 2 or USB 3) or behind one USB 2 hub, on the **same xHCI controller as the USB keyboard or mouse**. A controller with no keyboard or mouse is shut down as before, and its drive with it: `disk` says so. Drives behind a USB 3 hub are not seen. |
| Drives | 512-byte blocks, LUN 0, Bulk-Only Transport. UAS-only devices and 4 KiB-block drives are refused. |
| Errors | A stalled transfer is cleared and the command sent again, up to 4 times. Data the drive's status says it left out does not count as moved: a short read or write is sent again, then fails. A drive that does not answer gets reset recovery; after two timeouts in a row, or a reset that fails, it is given up until the next boot. |
| Boot time | When the machine was booted from a USB partition and the drive is not found (other controller), the port scan waits up to 1.25 s longer for it. |

Tests: `make build/test_usb_msc && build/test_usb_msc` runs the driver against a simulated drive that stalls, fails, times out and answers wrongly, and the partition finder against GPT, MBR and unpartitioned disks. `make usb-msc-test USB_IMG=<image from make usb-img>` boots a copy of the image in QEMU (no GPU) seven ways: the stick on a SuperSpeed port, behind a hub with the keyboard, after an unrelated stick, on another controller, on a controller with no USB keyboard, with a refused stick on another controller, and plugged in after boot. Each case runs the test-only shell command `disktest` (write and read back 20 blocks in the gap before the first partition, make the drive stall, recover) and checks the blocks in the image file.
### The layout of the USB image

`qwen35/pack_usb.sh` (`make usb-img`, and `buildusb-writeusb.sh` at the top of the repository) makes a GPT disk with up to three partitions, found by their names:

| Name | Where | What |
|---|---|---|
| `LLM_ASM_ESP` | 1 MiB, 100 MiB long | FAT32 EFI system partition: the loader and `GSP.DAT`. |
| `LLM_ASM_DATA` | 104 MiB, `--data-mib` MiB long (`DATA_MIB=` for make; 256 unless given) | An empty FAT volume (FAT32 from 64 MiB, FAT16 under that) for what the OS saves. Type "basic data", so other systems mount it. `--data-mib 0` leaves it out; the smallest is 16. |
| `LLM_ASM_GGUF` | after it, to the end | The model table and the models, raw. |

The loader reads the partition table of each disk and takes the partition named `LLM_ASM_GGUF`, so the data partition can have any size without a loader built for it. Where no partition has that name (the DVD image, which has no GPT) it looks at 104 MiB as before. An image made with `--data-mib 0` is laid out as images were before the data partition existed.

Tests: `make pack-usb-test` builds images from stand-in files and verifies them with `sgdisk`, `fsck.fat`, `mtools`, and direct GPT/BPB checks. `make data-part-ci` builds a stand-in `BOOTX64_USBMSC.EFI` (no NVIDIA firmware required) and boots packed images in QEMU/OVMF across default (`256`), `16`, `1024`, and `0` MiB data partitions (running `fattest` on `LLM_ASM_DATA` and verifying `LLM_ASM_ESP` is untouched byte-for-byte) plus renamed and misnamed `LLM_ASM_GGUF` fallbacks. `make data-part-test GGUF=...` runs the same QEMU suite against a real `BOOTX64_QWEN35.EFI` and model GGUF.

### Files on the USB drive

`drivers/usb_storage/fat.inc` reads, writes, replaces, deletes and lists whole files with 8.3 names, in the root directory or one directory below it, on the `LLM_ASM_DATA` partition (or the boot partition if no `LLM_ASM_DATA` partition exists). Saved apps (below) sit on it.

| | |
|---|---|
| Volumes | FAT16 and FAT32 with 512-byte sectors, any cluster size, one or two FATs. FAT12, and FAT32 with only one active FAT, are refused. |
| Stays inside | The volume must lie inside its partition or it is not used, and no call reads or writes a sector outside the volume, whatever the FAT and the directories say: the model partition next to it cannot be reached. Chains that loop or point outside the volume end the call; none runs forever. |
| If the power goes | A file is written in full, and its clusters are in the FAT, before a directory entry names it. A replaced file keeps its old clusters until the entry names the new ones. So each file is whole, as before the call or as after it. What can be left over is clusters that belong to no file, a free count that is behind, a second FAT one sector behind the first, and, when a deleted file had a long name that spans two directory sectors, entries of that name with no file; `fsck.fat` puts those right without touching a file, and the OS works on such a volume as it is. A call reports success only after the drive has confirmed it wrote out what it held (drives without that command hold nothing back). |
| Needs room | Replacing a file needs free space for the new copy while the old one is still there. |
| Not done | Long file names (their entries are skipped, and deleted with their file), deeper directories, removing a directory, the volume's "dirty" flag. Files get the date 2026-01-01 unless the caller sets one. |

Tests: `make fat-test` (needs `mkfs.fat`, `fsck.fat` and mtools) runs the driver in a Linux process over volumes that `mkfs.fat` made. `fsck.fat` and mtools judge what it wrote, and it reads what they wrote. It covers every file size around the sector and cluster edges, fragmented files and free space, full disk and full directory, a power cut after every possible number of blocks written (new file, replace, delete, new directory, directory growth), every single read or write error, damaged boot sectors, FATs and directories, 400 randomly damaged volumes per FAT type, and it checks throughout that no transfer left the partition. In QEMU, `make usb-msc-test` also runs the test-only command `fattest`, then checks the image's boot partition with `fsck.fat` and mtools and boots the stick again.
### Saved apps

Apps live in RAM (`os/app_fs.inc`). `os/app_store.inc` keeps them on the `LLM_ASM_DATA` partition (or the boot partition on images without one), in the directory `/LLMASM`, so that what the model wrote yesterday is there today without modifying the EFI boot partition. Qwen EFI image only.

| | |
|---|---|
| Saving | Local console commands only: `/save` saves every non-default app, and `/save <name>` saves one app. Nothing is saved by itself, and the model has no disk-persistence tools (so API turns under `/httptools on` and prompt injections cannot write to the drive). The built-in `sysmon` is left out of `/save` while it is unchanged, so a copy on the drive cannot hide a newer release's version. |
| Loading | Every start of the agent screen, and `/reset`, loads all saved apps after the built-in one; a saved app replaces a built-in one of the same name. The local console command `/load <name>` brings the saved version of one app back over what RAM holds. |
| What a file is | The app's source, under one line with its name: `// llm.asm app: <name>` in `NAME.C`, `<!-- llm.asm app: <name> -->` in `NAME.HTM`. No compiled code is stored: C apps are compiled again when loaded, so every saved app can be read and changed, here or on another computer. A `.C` or `.HTM` file without that line is an app too, named as the file is, so an app can be written on a PC and copied to `/LLMASM`. One that does not compile is loaded with its error, for the model to read and repair. |
| File names | The app's name in upper case when it is 1 to 8 of `a-z 0-9 _ -`; otherwise four characters of it and four hex digits of a hash of it (`Self Test` is `SELF0416.C`). A file that names another app is never overwritten: the save is refused and says to pick another name. |
| Limits | Names of 1 to 31 printable ASCII characters without `<` and `>`. C and web apps. At most 16 apps, as in RAM. The same drive limits as above: the stick must be on the keyboard's USB controller, and writing a new image to the stick erases the saved apps with the rest of the EFI partition. |

Tests: `make app-store-test` runs it in a Linux process over the real FAT driver and volumes from `mkfs.fat`, with a stand-in for the app registry; mtools and `fsck.fat` read what it saved, and it loads files they put there. `make app-save-test USB_IMG=...` (and `make app-save-ci`, using the stand-in image in CI) boots a USB image three times in QEMU and runs the shell command `apptest` (test builds only), which starts the registry as the agent screen does, verifies `app_save`/`app_load` are rejected as model tools, and exercises local console `/save <name>`, `/save`, startup reload, `/load <name>`, and host edits.

## Historical M0 firmware tests

M0 boots a hand-built AMD64 PE32+ EFI application, loads the Qwen3 ASML v2 model and the GA10x R610 ELF from the boot volume, exits firmware boot services and accepts commands over COM1. Both the El Torito DVD and GPT USB images passed on Q35/KVM with OVMF, 4 GiB of guest RAM and standard VGA. The guest and native test executable run the same NASM firmware-data and page-table code.

| Verified item | Result |
| --- | --- |
| EFI executable | 32,256 bytes, subsystem 10, three sections, DIR64 relocation, empty import directory |
| `MODEL.DAT` | 643,469,504 bytes, ASML v2, CRC32 `2e1495b4` |
| `GSP.DAT` | 84,277,400 bytes, RISC-V ELF64, release `610.43.02`, CRC32 `0def2d78` |
| CPU mappings | 32 GiB synthetic UC aperture, USB controller BAR at `0x800000000`, high virtual alias of the live GOP framebuffer |
| Guest firmware rehearsal | 20,563 allocated frames, 41 leaf tables, one middle and one root. The guest compared all 84,226,048 firmware image bytes after walking the tables. |
| Shutdown and restart | ACPI S5 on both media. Keyboard-controller reset followed by a second complete USB boot. |
| Rejection case | A one-byte model change produced CRC32 `5e65dfb5`. The loader halted before handoff. |

These M0 transcripts cover Q35/OVMF and the native firmware-data tests. The VBIOS fixture uses a synthetic chained ROM and the R610 driver’s FRTS declarations.

## Build and reproduce

Run these commands in this directory on x86-64 Linux. The EFI build uses NASM's flat binary output. Host tools are Python 3.10+, GNU binutils, dosfstools, mtools, gdisk, xorriso, QEMU/KVM, OVMF and Clang. The media build requires about 4 GiB of temporary disk space, plus space for the NVIDIA reference checkout. QEMU uses one vCPU and a private copy of the 4 MiB VARS file for each boot.

```sh
make boot
make verify NVIDIA=/path/to/open-gpu-kernel-modules-610.43.02
```

Set `MODEL=/path/to/qwen3-0.6b-q8_0-fp16s.asmbin` and `FIRMWARE=/path/to/gsp_ga10x.bin` on the make command line if needed. The Makefile defaults match the verification machine. The manifest generator checks pinned SHA-256 digests before calculating CRC32. The FAT alias names in the table identify the original files on both media. The large El Torito FAT image contains the EFI executable and both payloads.

For the ABI oracle, use the official source release below. The repository's generated headers are part of the reference input. `make verify` builds a native NASM executable, a shared library from the same objects, and host-only Clang references. The test programs read local files and operate on ordinary memory. [NVIDIA open GPU kernel modules 610.43.02](https://github.com/NVIDIA/open-gpu-kernel-modules/tree/610.43.02)

```sh
mkdir -p build
curl -fsSL https://codeload.github.com/NVIDIA/open-gpu-kernel-modules/tar.gz/refs/tags/610.43.02 |
  tar -xz -C build
make verify
```

Build products are `build/BOOTX64.EFI`, `build/baremetal-m0.iso` and `build/baremetal-m0.img`. The image files contain the model and firmware. Git ignores all three.

## Shell and evidence

`help` lists commands. `memmap` prints the retained EFI descriptor stride, version, type, physical start and page count. `pci` prints packed segment/BDF, device/vendor, BARs and reported memory lengths. `acpi`, `pat` and `payload` show discovery results, cache registers and recomputed CRC32 values. `selftest` tests a high GPU-sized CPU mapping, a high GOP alias, the allocator, a recoverable CPU breakpoint, firmware Radix3 and small/large GPU page translations. `reboot` resets the guest. `shutdown` uses its ACPI S5 controls.

| Evidence | Contents |
| --- | --- |
| [EFI image and media](evidence/image.txt) | PE header dump, section table, media catalog, partition table, sizes and digests |
| [Optical serial transcript](evidence/boot-iso.txt) | OVMF DVD selection, shell commands, complete EFI map and ACPI shutdown |
| [USB serial transcript](evidence/boot-img.txt) | OVMF USB selection, actual high BAR mapping, shell commands and shutdown |
| [Restart transcript](evidence/boot-reboot.txt) | Two USB boots in one QEMU process |
| [Damaged payload](evidence/boot-corrupt.txt) | Expected and observed CRC32 after a controlled one-byte change |
| [Native verification](evidence/offline.txt) | Clang offsets, vendor wire helpers, full-record comparisons, real firmware reconstruction and UVM entry comparisons |

The serial capture removes OVMF screen-control escapes and carriage returns. [Architecture and assembly interfaces](ARCHITECTURE.md)

## Read-only GPU probe

`make nvprobe` builds `build/nvprobe/BOOTX64.EFI` from `tests/nvprobe.asm`, audits it with `tests/test_nvprobe_ro.py`, and packages `build/nvprobe/nvprobe.iso` (El Torito) and `build/nvprobe/nvprobe.img` (GPT USB disk). It stays in firmware boot services, reads PCI display controllers via `EFI_PCI_IO_PROTOCOL`, and for vendor `10de` reads 11 read-only GB20x BAR0 status/pointer registers (zero PCI config writes, zero MMIO writes, zero port I/O, zero storage protocols). [Probe transcripts and binary audit](evidence/nvprobe.txt).

## GB202 GSP boot and M1 RM objects (BM-B)

`make bmb TARGET=nvidia-gb20x BMB_STEP=<2|3|4|6|7|8> [BMB_FW=610]` builds `build/bmb-<fw>-s<step>/BOOTX64.EFI` from `drivers/nvidia_gb20x/bmb.asm`, reusing `drivers/nvidia_ga10x/r610_rpc.asm`, `radix3.asm`, and `r610_structs.inc`. Each step image carries a hard MMIO write allow-list audited by `make bmb-audit-all` (`tests/bmb_audit.py`). S7 boots GSP-RM via FSP chain of trust, keeps a 64 KiB RAM log while BAR1 is virtual, and runs B10 GSP unload + B11 halt + B12 bus-master disable on every exit path. S8 (M1) allocates RM client, device, subdevice, and VAS objects over GSP RPC. `tests/bmb_sim_suite.py` exercises every boot, timeout, and failure-unload path in QEMU against a simulated GPU behind QEMU's `edu` device.

### M2 (S9: compute/copy channels, hello kernel, DMA copy)

`make bmb BMB_STEP=9` adds `drivers/nvidia_gb20x/bmb_m2.inc`: golden-context promotion, external VAS user GPFIFO channels (`0xCEC0` compute and `0xCAB5` copy), VRAM page tables, SM120 hello kernel dispatch (sharing `00-engine/kernels/sm86/dense/hello_kernel.inc`), and CE DMA copy roundtrip with full channel teardown and clean GSP unload. Proven end-to-end on a physical RTX 5090 (GB202, GSP firmware `610.43.02`, boot S9x: compute token `0x40000002`, copy token `0x40000003`, SM120 hello `256/256`, CE copy `256/256`, clean unload code `360`, 0 Xids; earlier `S9c`-`S9r` comments in `bmb_m2.inc` document prior bring-up milestones). `make bmb-audit-all` audits S9 alongside S2-S8, and `make bmb-sim-m2` runs the blob-free QEMU/OVMF M2 simulation cases.

Run `make m3hw-audit` in this directory to build and audit the S9 M3 EFI with a synthetic GGUF manifest. The target writes `build/bmb-610-s9-m3hw-audit/BOOTX64.EFI` and needs no GPU, firmware blobs, model download, or boot media.
