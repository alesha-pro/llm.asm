"""Check one GPU sequentially, or compare resident local and split Qwen4 workers."""
import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import ctypes
import mmap
import os
from pathlib import Path
import re
import signal
import statistics
import struct
import subprocess
import tempfile
import time


def device(proc):
    cards = set()
    for fd in Path(f"/proc/{proc.pid}/fd").iterdir():
        try:
            name = os.readlink(fd)
        except FileNotFoundError:
            continue
        if re.fullmatch("/dev/nvidia[0-9]+", name):
            cards.add(name)
    if len(cards) != 1:
        raise RuntimeError(f"expected one open GPU per worker, got {cards}")
    return cards.pop()


def written(proc):
    fields = dict(line.split(": ") for line in Path(f"/proc/{proc.pid}/io").read_text().splitlines())
    return int(fields["wchar"])


def request(tag, prompt, limit=3, stop=0xffffffff):
    return struct.pack("<Q4I", tag, len(prompt), limit, stop, 0) + struct.pack(
        f"<{len(prompt)}I", *prompt)


def exchange(source, sink, tag, data):
    start = time.perf_counter_ns()
    source.write(data)
    source.flush()
    first = sink.read(16)
    ms = (time.perf_counter_ns() - start) / 1e6
    rows = list(struct.iter_unpack("<QII", first + sink.read(32)))
    if [(r, i) for r, i, _ in rows] != [(tag, i) for i in range(3)]:
        raise ValueError(f"bad reply for {tag}: {rows}")
    return [t for _, _, t in rows], ms


def burst(source, sink, jobs, tokens):
    """Queue a second request during decode, without blocking the reply reader."""
    messages = [request(i, prompt, tokens) for i, prompt in enumerate(jobs)]
    result, first = [], []
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool, ExitStack() as abort:
        # On failure close the far end of a full pipe before joining the writer.
        abort.callback(source.kill)
        if sink is not source:
            abort.callback(sink.kill)

        def submit(i):
            source.stdin.write(messages[i])
            source.stdin.flush()

        pending = pool.submit(submit, 0)
        for i in range(len(jobs)):
            ids = []
            for j in range(tokens):
                data = sink.stdout.read(16)
                if len(data) != 16:
                    raise EOFError((i, j))
                tag, pos, token = struct.unpack("<QII", data)
                if (tag, pos) != (i, j):
                    raise ValueError((tag, pos, i, j))
                if not j:
                    first.append(time.perf_counter() - start)
                    pending.result()
                    if i + 1 < len(jobs):
                        pending = pool.submit(submit, i + 1)
                ids.append(token)
            result.append(ids)
        abort.pop_all()
    return result, time.perf_counter() - start, first


def pipeline(decoder, producer, jobs, repeat, timeout):
    def measure(src, dst, reference=None):
        signal.alarm(timeout)
        # Do not warm the same prefix as the first timed request.
        burst(src, dst, [jobs[-1][:256]], 2)
        rows = []
        for index in range(repeat):
            signal.alarm(timeout)
            ids, seconds, first = burst(src, dst, jobs, 160)
            if reference is not None and ids != reference[index]:
                raise ValueError(f"split output differs in burst {index}")
            rows.append(ids)
            print("split" if reference else "local", "burst", index,
                  f"seconds={seconds:.4f}", "first_s", [round(t, 4) for t in first],
                  "ids", ids, flush=True)
        return rows

    with ExitStack() as stack:
        stack.callback(signal.alarm, 0)

        def launch(cmd, source=subprocess.PIPE):
            proc = stack.enter_context(subprocess.Popen(cmd, stdin=source, stdout=subprocess.PIPE))
            stack.callback(proc.kill)
            return proc

        local = launch(decoder + ["--local-worker"])
        reference = measure(local, local)
        gpu = device(local)
        signal.alarm(timeout)
        local.stdin.close()
        if local.stdout.read(1) or local.wait(timeout=timeout):
            raise RuntimeError("local worker did not drain")
        signal.alarm(0)
        start = launch(producer)
        end = launch(decoder + ["--decode-worker"], start.stdout)
        start.stdout.close()
        measure(start, end, reference)
        if device(end) != gpu or device(start) == gpu:
            raise RuntimeError("expected the same decode GPU and a distinct prefill GPU")
        signal.alarm(timeout)
        start.stdin.close()
        if end.stdout.read(1) or start.wait(timeout=timeout) or end.wait(timeout=timeout):
            raise RuntimeError("split workers did not drain")
        print("PASS pipeline", gpu, repeat, "bursts", len(jobs) * 160, "IDs each")


def resident(decoder, producer, prompts, repeat, timeout, reference=None):
    with ExitStack() as stack:
        def launch(cmd, source=subprocess.PIPE):
            proc = stack.enter_context(subprocess.Popen(cmd, stdin=source, stdout=subprocess.PIPE))
            stack.callback(proc.kill)
            return proc

        if producer:
            first = launch(producer)
            last = launch(decoder + ["--decode-worker"], first.stdout)
            first.stdout.close()
        else:
            first = last = launch(decoder + ["--local-worker"])
        # Warm every prefill shape and both ends of the transfer. The last
        # prompt is longer than the first, so the first trial starts fresh.
        for prompt in prompts:
            signal.alarm(timeout)
            exchange(first.stdin, last.stdout, 0, request(0, prompt))
        gpu = device(last)
        if producer and (device(first) == gpu or gpu != reference[0]):
            raise RuntimeError("need a separate producer and the same GPU as the local control")
        route = f"{producer[-1]} {device(first)} to {gpu}" if producer else f"local {gpu}"
        print(route, flush=True)
        replies = []
        samples = {len(prompt): [] for prompt in prompts}
        for tag, prompt in enumerate(prompts * repeat, 1):
            signal.alarm(timeout)
            data = request(tag, prompt)
            before = written(first)
            tokens, ms = exchange(first.stdin, last.stdout, tag, data)
            size = written(first) - before if producer else 0
            if producer and (size <= 288 or tokens != reference[1][tag - 1]):
                raise ValueError(f"request {tag}: {tokens}, expected {reference[1][tag - 1]}, bytes={size}")
            replies.append(tokens)
            samples[len(prompt)].append(ms)
            print(f"request={tag} prompt={len(prompt)} frame_bytes={size} "
                  f"ttft_ms={ms:.3f} ids={tokens}", flush=True)
        first.stdin.close()
        if last.stdout.read(1) or first.wait() or last.wait():
            raise RuntimeError("extra output or worker failure")
        signal.alarm(0)
        for count, times in samples.items():
            print(f"{route} prompt={count} trials={len(times)} "
                  f"median_ms={statistics.median(times):.3f} "
                  f"range_ms={min(times):.3f}..{max(times):.3f}", flush=True)
        return gpu, replies


def timed_out(*_):
    raise TimeoutError("worker timeout")


def prepare_cache(path, warm):
    with open(path, "rb", buffering=0) as f:
        if warm:
            buf = bytearray(4 << 20)
            while f.readinto(buf):
                pass
        else:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def resident_pages(path):
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        addr = ctypes.addressof(ctypes.c_char.from_buffer(data))
        pages = (ctypes.c_ubyte * ((len(data) + mmap.PAGESIZE - 1) // mmap.PAGESIZE))()
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(len(data)), pages):
            raise OSError(ctypes.get_errno(), "mincore")
        return sum(p & 1 for p in bytes(pages)), len(pages)


def cache_state(model, ple):
    resident = model[0] + ple[0]
    if resident == 0:
        return "cold"
    if resident == model[1] + ple[1]:
        return "warm"
    return "mixed"


def startup(cmd, size, timeout):
    signal.alarm(timeout)
    start = time.perf_counter_ns()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            syscall = Path(f"/proc/{proc.pid}/syscall")
            while proc.poll() is None:
                fields = syscall.read_text().split()
                # /proc shows the host read syscall (x86-64 or arm64 under translation).
                if (len(fields) >= 4 and fields[0] in ("0", "63") and
                        fields[1] == "0x0" and int(fields[3], 16) == size):
                    ms = (time.perf_counter_ns() - start) / 1e6
                    proc.stdin.close()
                    if proc.stdout.read(1) or proc.wait():
                        break
                    return ms
                time.sleep(.001)
            raise RuntimeError(f"worker failed to start or exit: {cmd[-1]}")
        finally:
            signal.alarm(0)
            proc.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model")
    parser.add_argument("ple")
    parser.add_argument("--append", action="store_true", help="chain KV suffixes on a single pipe")
    parser.add_argument("--gpu", type=int, default=0, help="decode GPU in PCI order")
    parser.add_argument("--pipeline", action="store_true", help="measure four queued requests with prefix reuse")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prefill-gpu", type=int, help="run the live two-GPU comparison")
    modes.add_argument("--startup", type=Path, metavar="PLAIN", help="compare with a plain qwen35 build")
    parser.add_argument("--repeat", type=int, default=5, help="trials per resident worker")
    parser.add_argument("--timeout", type=int, default=120, help="seconds per request or process")
    args = parser.parse_args()
    if args.repeat < 1 or args.timeout < 1 or args.gpu == args.prefill_gpu:
        parser.error("use positive counts and distinct GPU indices")
    if (args.append or args.pipeline) and args.prefill_gpu is None:
        parser.error("--append and --pipeline require --prefill-gpu")
    base = [args.engine.resolve(), "-m", args.model, "--ple-gguf", args.ple,
            "--kv-fp16", "--max-seq", "4096",
            "--prefill-chunk", "256", "--no-mtp", "--raw"]
    decoder = base + ["--gpu", str(args.gpu)]

    def run(*flags, data=None, source=None, out=subprocess.PIPE):
        return subprocess.run(decoder + list(flags), input=data, stdin=source, stdout=out,
                              timeout=args.timeout, check=True).stdout

    signal.signal(signal.SIGALRM, timed_out)
    if args.startup:
        complete = True
        for mode, size in (("--serve-abi", 16), ("--prefill-worker", 24), ("--decode-worker", 256)):
            cmd = decoder + [mode]
            if mode == "--serve-abi":
                cmd[0] = args.startup.resolve()
            for target in ("cold", "warm"):
                for path in (args.model, args.ple):
                    prepare_cache(path, target == "warm")
                model, ple = resident_pages(args.model), resident_pages(args.ple)
                observed = cache_state(model, ple)
                row = (f"{mode} requested={target} cache={observed} "
                       f"model_pages={model[0]}/{model[1]} ple_pages={ple[0]}/{ple[1]}")
                if observed != target:
                    print(f"{row} skipped", flush=True)
                    complete = False
                    continue
                print(f"{row} startup_ms={startup(cmd, size, args.timeout):.3f}", flush=True)
        if not complete:
            raise SystemExit("Incomplete startup comparison: page cache did not reach the requested state")
        return
    if args.prefill_gpu is not None:
        subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id,uuid,name,driver_version",
                        "--format=csv"], check=True, timeout=10)
        text = "".join(f"Station {i} reported {i % 37} mm of rain on day {i % 31 + 1}.\n"
                       for i in range(1024 if args.pipeline else 320))
        ids = list(map(int, run("--tokenize", "-p", text).split()))
        prompts = [ids[:256], ids[256:3328], ids[256:3360]]
        if len(prompts[-1]) != 3104 or prompts[0] == prompts[1][:256]:
            raise ValueError("expected separate short and long prompts and a 32-token append")
        producer = base + ["--gpu", str(args.prefill_gpu), "--prefill-worker"]
        if args.pipeline:
            if len(ids) < 9216:
                raise ValueError("short workload")
            if args.append:
                producer[-1] = "--prefill-append"
            jobs = [ids[:3072], ids[:3104], ids[3072:6144], ids[6144:9216]]
            pipeline(decoder, producer, jobs, args.repeat, args.timeout)
            return
        control = resident(decoder, None, prompts, args.repeat, args.timeout)
        resident(decoder, producer, prompts, args.repeat, args.timeout, control)
        if args.append:
            producer[-1] = "--prefill-append"
            resident(decoder, producer, prompts, args.repeat, args.timeout, control)
        print("PASS: all local and split token IDs match")
        return

    text = " red blue green yellow" * 64 + " red blue green"
    ids = list(map(int, run("--tokenize", "-p", text).split()))
    if not 256 < len(ids) <= 512:
        raise ValueError(f"expected two prefill chunks, got {len(ids)} IDs")
    requests = bytearray()
    expected = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prompt.u32"
        for tag, prompt in enumerate((ids[:256], ids), 2**40):
            raw = struct.pack(f"<{len(prompt)}I", *prompt)
            path.write_bytes(raw)
            tokens = list(map(int, run("--input-ids", path, "--tokens", "-n", "3").split()))
            if len(tokens) != 3:
                raise ValueError(f"short standalone run: {tokens}")
            print(f"reference {len(prompt)}: {tokens}", flush=True)
            expected.extend((tag, i, token) for i, token in enumerate(tokens))
            requests += request(tag, prompt)

        with tempfile.TemporaryFile(dir=tmp) as wire:
            run("--prefill-worker", data=requests, out=wire)
            print(f"handoff: {wire.tell()} bytes", flush=True)
            wire.seek(0)
            actual = list(struct.iter_unpack("<QII", run("--decode-worker", source=wire)))
    if actual != expected:
        raise ValueError(f"got {actual}, expected {expected}")
    print("PASS: all six request IDs, indices and tokens match")


if __name__ == "__main__":
    main()
