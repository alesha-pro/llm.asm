# arm64-os — 裸金属 Qwen3 内核（Phase 2, arm64 移植）

裸机（Bare-Metal）OS 部分：加载 Qwen3-0.6B 的 .asmbin 并校验其头。已开启 MMU（4-level 1GB 大页 identity map）、系统时钟（ARM architected timer）与 UART REPL（回显 + Ctrl-A X 退出 + 256 字节 hard cap）。

## 运行

```bash
make -C arm64-os            # 构建 arm64-os/kernel.elf
make -C arm64-os qemu-run    # qemu-system-aarch64 启动
```

也可手动运行：

```bash
timeout 15 qemu-system-aarch64 -M virt -cpu cortex-a72 -m 1024M -nographic \
  -kernel arm64-os/kernel.elf \
  -device loader,file=/path/to/qwen3-0.6b-q8_0.asmbin,addr=0x48000000
```

注意：`models/qwen3-0.6b-q8_0.asmbin` 是 symlink — qemu-system-aarch64 的 `-device loader` 在
某些 Linux 下读不到 symlink 目标的内容（header 校验失败）；用实际路径（如
`/home/sui/llm-a64/qwen3-0.6b-q8_0.asmbin`）可正确加载。

预期输出：

```
ARM64 bare-metal Qwen3 OS (Phase 2)
boot ok, MMU on, timer on, no SMP yet\n(bare-metal REPL — echoing back; Ctrl-A then X to quit)\n> 
[ok] model header parsed
[info] dim= 1024
[info] uptime= 1 ms
```

模型不存在 / 无 loader 时输出 `[ERR] model header invalid/missing` 并停住。

## 机器现状

- 目标：`qemu-system-aarch64 -M virt`，CPU Cortex-A72，RAM 1 GiB
- 入口 `_start` @ 0x40080000（flat ELF，带 MMU identity map）
- UART0 @ 0x09000000，通过裸 `str` 写（无 libc）
- 栈末端 0x400a0000（64 KiB）、bss 清零
- 模型从 RAM（0x48000000）读取；qemu `-device loader` 在启动前把模型搬进来
- 校验：magic / version(1..2) / 8 个 dim 非零 / dim ≤ 16384 且 dim%32==0 / tied-emb + QK-norm 旗标 / HT_MASK == 0x7FFFF

## REPL 行为（qemu-system-aarch64 限制）

`-nographic` 下，控制台是 qemu 的虚拟 UART — 不通过 stdin 管道把键盘输入送给 guest UART 使用。
- echo 工作（guest 写到 UART，控制台回显）
- Ctrl-A X 退出：在 qemu-system-aarch64 下**不生效**（输入不会送到 guest），但在真实硬件（Pi 4 UART→终端）
  上应能正常触发 — 代码路径已就位，只是需要真实的 UART 输入
- 256 字节硬截止退出：**在 qemu 上也能工作**（guest 读到 0 后，已不读时也会退出）

## 已知限制（Phase 2 仍需补齐）

- PSCI（SMC）在 qemu virt EL1 下不工作（Undefined Instruction trap；需要 EL2/EL3 固件或 Multiboot 式 bootloader 才可用）。SMP 暂缓。
- 已开启 MMU（4-level 1GB 大页 identity map, SCTLR=0x1000）/ 已开启系统时钟（ARM architected timer, CNTPCT_EL0）/ 无 SMP（PSCI via SMC 不可用 — EL1 bare-metal 无 EL2/EL3 固件）/ 无 GIC
- 无 VGA 控制台（仅 UART REPL）；无 SMP（PSCI via SMC 不可用）；无 GIC
- 未实现 .asmbin 零拷贝绑定与 Chat 循环
- 未在真实 Pi 4 上启动验证（仅 qemu virt）

## 文件

- `boot.S` — _start：栈、bss 清零、MMU 初始化（1GB 大页 identity map）、VBAR_EL1 + exception vector table、kernel 入口
- `boot.S` 附 panic handler：异常时打印 ESR + FAR 一次再 idle
- `kernel.S` — _start：栈、bss 清零、MMU 初始化（1GB 大页 identity map）、kernel 入口
- `kernel.S` — banner、时钟（timer_ns/timer_ms）、模型头校验、dim 打印、uptime 打印、UART REPL（echo + Ctrl-A X quit + hard cap）
- 已验证：MMU 开启、panic（vector table + ESR/FAR 打印）、error path（dim % 32 / flags / HT_MASK）、uptime 1ms
- `linker.ld` — flat ELF @ 0x40080000
- `Makefile` — 构建与 qemu-run
