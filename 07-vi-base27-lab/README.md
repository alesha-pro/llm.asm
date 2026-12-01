# VI.LLM.ASM / Terminal Research Lab v0.2

Giao diện trắng đen monospace. Phase 07 độc lập; giữ nguyên phase 01–06. Bigram 27 ký hiệu, 729 trọng số INT8, kernel GNU Assembly x86-64 System V; browser là JS reference. Không phải LLM Transformer, không phải firmware ESP32.

## Reproduce (Linux x86-64 / WSL2)
```sh
make test
node reproduce.cjs /path/to/authorized-converter.js
python3 verify_repro.py
python3 -m http.server 8000
```
Open http://localhost:8000. Browser accepts the exact licensed converter through a local file picker, SHA-256 verified before execution. Requires a secure context (HTTPS or localhost). No upload. No redistribution of converter.

Expected fixture: 23 converter tests, 27 Base27 mappings, 1002 native dot cases, 729 logits parity, 16/39 held-out character predictions. Four synthetic training sentences and two synthetic test sentences; not independent quality benchmark. No transitions across documents. Case/punctuation discarded; canonical conversion ambiguous. Keep original text separately.

Local reference report from 2026-12-01: Linux x86-64, GCC 14.2, Node 22.16. New lab code follows MIT; converter is separately licensed. No claim of Stable. Independent corpus, browser integration testing, device measurements, and actual NanoLLM training are pending.
