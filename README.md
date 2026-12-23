# SthenLM

**SthenLM** is the native LLM training, architecture, and reasoning framework built on top of **Sthen** (`libsthen`) and **Noqeri**.

## Ecosystem Separation

```text
Noqeri   ──► Language, compiler, NQONL/NQSV/NQNX, REV (.nqrev)
Sthen    ──► Low-level ternary T5 compute/runtime (libsthen)
SthenLM  ──► LLM architecture, native training, RLVR, reasoning (RNE/ACT/MCTS)
Sophia   ──► Trained model family (Sophia-50M, Sophia-1B, Sophia-24B, Sophia-32B)
```

SthenLM does **not** duplicate Sthen's kernels or format codecs; it links against `libsthen` and emits Noqeri-compatible `.nqrev` journals for deterministic training/reasoning provenance.

## Build & Test

Requires **Noqeri** (`../Noqeri/build/noqeri`) and **Sthen** (`../Sthen/build/libsthen.a`):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```
