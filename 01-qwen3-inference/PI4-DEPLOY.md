# Raspberry Pi 4 部署（llm.asm arm64 纯汇编引擎）

引擎是**单文件静态 ELF**：零 libc、零运行时、零依赖。部署=传文件。

## 1. 前置
- Raspberry Pi OS 64-bit（Bookworm；32-bit 跑不了 aarch64）。Pi 4 全型号（1-8GB，
  Cortex-A72×4，ARMv8.0）指令集兼容本端口基线（ARMv8.0+NEON，无 LSE/DotProd/SVE）。
- 内存：权重 614 MB（MAP_PRIVATE 只读 mmap）+ KV/激活 arena ≈ 120 MB → 1GB 板可跑。

## 2. 构建（开发机，一次）
```sh
make -C 01-qwen3-inference/arm64 all        # WSL2: aarch64-linux-gnu-as/ld
```

## 3. 传输（两个文件，共 ~615 MB；模型只需传一次）
```sh
ssh pi@<IP> 'mkdir -p ~/llm-a64'
scp 01-qwen3-inference/pi_run.sh                    pi@<IP>:~/llm-a64/   # 4 KB
scp 01-qwen3-inference/arm64/asm-llm-a64                  pi@<IP>:~/llm-a64/   # 54 KB，引擎
scp llm.asm/models/qwen3-0.6b-q8_0.asmbin pi@<IP>:~/llm-a64/ # 614 MB，模型(校验 md5)
```
个人同步脚本：`01-qwen3-inference/arm64/sync_pi.sh`（本地文件，不入库——含硬编码 IP/密钥路径；增量只推引擎+脚本）。

## 4. 运行
```sh
cd ~/llm-a64 && ./pi_run.sh 4     # 交互式聊天（-t 4 线程池）；参数=线程数
./asm-llm-a64 -m qwen3-0.6b-q8_0.asmbin -p 'The capital of France is' -n 16 -t 1  # 单发
```
桌面快捷方式：`~/Desktop/LLM-ARM64.desktop`（右键 Allow Launch），lxterminal 中打开聊天。

## 5. 实测吞吐（Pi 4B Rev1.2 3GB @1500MHz，本机记录，均为 ISA=v80 默认构建）
| 配置 | prefill | decode | 说明 |
|---|---|---|---|
| -t 1 | 2.29 tok/s | 1.55 tok/s | 单线程基线路径 |
| -t 1（PRFM 调参后） | 2.37 tok/s | 1.62 tok/s | 块循环 w 预取 64B→128B、xq 64B→32B；token 序列不变（全部单元/e2e parity 通过） |
| -t 2 | 3.46 tok/s | 2.44 tok/s | 双线程 |
| -t 4 | 4.62 tok/s | 3.25 tok/s | 线程池（3 次中位数：4.57/4.62/4.71 + 3.05/3.25/3.29；token 序列与 -t 1 及 x86 参考逐位一致，2026-12-03 复测） |
| -t 8 | 4.32 tok/s | 3.10 tok/s | 八线程（饱和点，比 -t 4 略慢） |

decode 带宽核算：-t 4 时 3.25 tok/s × 614 MB 权重全流 ≈ **2.0 GB/s**，已达 Pi 4（LPDDR4-3200 单通道）
实测可用带宽上限——decode 路径是 DRAM-bound，循环级 SIMD 微调收益有限；提升空间主要在
权重驻留/更省字节的量化，而不是内核指令数。

负结果备案（2026-12-03，同一台板）：把 fp16→fp32 权重 scale 转换从块循环**整体前移到行首**
（内联转换 + 栈 scratch，热循环去掉 bl/flag 分支）后，decode 反降约 30%（1.54 对 1.62，t4 尤甚）——
A72 上转换指令原本藏在权重流式载入的延迟影子里（乱序窗口内免费），串行前移反而堵住了行首的
load 发射。预取距离（PLD 系列）不改变语义、实测小幅正收益，予以保留；前移方案回滚。
教训对应速查表 05-perf-tuning.md §3.6/§3.15：A72 带宽主导循环中，"减少循环体指令数"
不如"保持循环体对 load 延迟的遮蔽"。

（qemu cortex-a72 开发机对照：-t 1 = 0.44、-t 4 = 1.22 tok/s decode。引擎 md5 见 pi_run.sh 启动横幅。）

## 6. 疑难
- 挂死/无输出：`./asm-llm-a64 ... -t 1` 先验证；`dmesg | tail` 看 OOM（1GB 板关其它进程）。
- 引擎打印 `qemu:` 字样 = 误在模拟环境跑；板上应直接跑。
