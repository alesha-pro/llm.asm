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

## 5. 实测吞吐（Pi 4B 4GB，本机记录，均为 ISA=v80 默认构建）
| 配置 | prefill | decode | 说明 |
|---|---|---|---|
| -t 1 | 2.31 tok/s | 1.55 tok/s | 单线程基线路径 |
| -t 2 | 3.40 tok/s | 2.45 tok/s | 双线程 |
| -t 4 | 4.85 tok/s | 3.54 tok/s | 线程池（约 2.3×；2026-12-02 实测，token 序列与 -t 1 及 x86 参考逐位一致） |
| -t 8 | 4.35 tok/s | 3.18 tok/s | 八线程（饱和点，比 -t 4 略慢） |

新机上重新实测后再写数字（不要沿用旧数）。

（qemu cortex-a72 开发机对照：-t 1 = 0.44、-t 4 = 1.22 tok/s decode。引擎 md5 见 pi_run.sh 启动横幅。）

## 6. 疑难
- 挂死/无输出：`./asm-llm-a64 ... -t 1` 先验证；`dmesg | tail` 看 OOM（1GB 板关其它进程）。
- 引擎打印 `qemu:` 字样 = 误在模拟环境跑；板上应直接跑。
