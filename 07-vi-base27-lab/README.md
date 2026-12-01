# VI.LLM.ASM — Phase 07 / Research preview v0.1

A separate Vietnamese experiment; phases 01–06 remain unchanged. The upstream project's benchmark figures are NOT results of this phase.

Pipeline: licensed local CVNSS4.0 5.0 Audit-Safe converter → lowercase CVSS character stream → Base27 (a-z + space) → bigram baseline → INT8 × ternary activation dot kernel in GNU x86-64 assembly (Linux System V ABI). This is not a transformer, not full assembly training, not ternary weights, not an ESP32 firmware. No privileged execution or generated machine code.

## Reproduce
On Linux x86-64 (Windows: WSL2), install gcc, make, Python 3; Node.js only for preprocessing.

    cd 07-vi-base27-lab
    make test
    python3 lab.py --prompt "toiy " --steps 40
    node prepare.cjs /path/to/authorized-converter.js input.txt corpus.txt
    python3 lab.py --corpus corpus.txt --prompt "toiy " --steps 40
    python3 -m http.server 8000

Open http://localhost:8000/ for the browser lab; JS reference only, no WASM. The converter is deliberately excluded: separately supplied, proprietary, SHA-256 pinned. Punctuation, case and digits are discarded by preprocessing, and canonical decoding can be ambiguous. No claim of lossless reconstruction; retain original text separately. Corpus must be authorized for training.

## Acceptance gates
- Exact INT32 kernel parity for 1002 deterministic cases; 27 trit round trips; reject unsupported alphabet.
- Browser reference tests; compare browser and native predictions on same corpus and prompt.
- Independent Vietnamese corpus split by document, report accuracy and perplexity with a probabilistic baseline before claims of language-model quality.
- Benchmark native kernel separately from Python overhead, report CPU, compiler, memory and latency; compare against C scalar.
- Future: ternary weight packing, WASM parity, trained Nano-317K integration, separate MCU port and hardware measurements. No Stable claim.

The new lab code follows the repository MIT license. The converter is not covered by that license.
