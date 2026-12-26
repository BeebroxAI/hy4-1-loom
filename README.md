# HY4-1-loom: Hy4-flash on one AMD Strix Halo

![Hy4-flash Maya-L on Strix Halo](docs/assets/hy4-1-loom-release.png)

A native inference engine for [Tencent's Hy4-flash](https://huggingface.co/tencent/Hy4-flash) (220B parameters, about 12B
active per token) on a single Strix Halo machine with 128 GB of memory. The GPU kernels are written in
[AMD Loom](https://github.com/ROCm/hrx-system) for the Radeon 8060S (`gfx1151`).

It runs [Peasant Smith's Maya-L weights](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF): 8-bit attention, shared
experts and output head, 4-bit routed experts (5-bit on five layers). Other quantizations do not load.

## Measured speed

Ryzen AI Max+ 395, 128 GB, Fedora, one request at a time, 2026-12-25.

| Decode | tok/s |
|---|---:|
| Plain, short chat prompts | 21.6 |
| With the DFly2 drafter, average of 10 prompts | 32.4 |
| With the DFly2 drafter, slowest to fastest prompt | 24.4 to 45.9 |

| Prompt length | Reading speed |
|---|---:|
| 1K | 502 tok/s |
| 2K | 428 tok/s |
| 8K (average of two) | 437 tok/s |
| 32K | 426 tok/s |

- Drafting speed depends on the text: code was fastest, the two Slovenian prompts slowest.
- In our tests on the baseline prefill kernels, greedy text was the same with drafting on and off.

| Prompt length | Baseline prefill | With prefill optimizations (default) | Speed-up |
|---|---:|---:|---:|
| 1K tokens | 502 tok/s | **542 tok/s** | +8% |
| 2K tokens | 430 tok/s | **476 tok/s** | +11% |
| 8K tokens (average of two documents) | 440 tok/s | **514 tok/s** | +17% |
| 32K tokens | 426 tok/s | **500 tok/s** | +17% |

- Reading a 32K prompt now takes about **66 seconds** instead of 77. Later turns reuse the part already read.
- Measured on 2026-12-26 on the same Ryzen AI Max+ 395: two baseline (`flags=0`) and two optimized (`flags=1`) runs interleaved on the same binary and prompts. Numbers are the mean prefill rate from the engine's prefill clock (excluding HTTP and tokenization); raw data is in [docs/prefill-benchmark-2026-12-26.json](docs/prefill-benchmark-2026-12-26.json).
- On live production HTTP cold prefills (including the server), 10,243 tokens read in 18.9 s (541 tok/s) and 41,204 tokens in 83.2 s (496 tok/s, down from 97.4 s = 423 tok/s).
- Decode is unchanged by the prefill optimizations: they only run on prompt tiles of 32 or more tokens.

## Prefill optimizations and output exactness

`serve.sh` turns on two prefill attention optimizations by default:

- `HY4_NATIVE_SWA_WMMA=1`: WMMA matrix attention for the 64-wide sliding-window layers (about 1.7× faster kernel time there).
- `HY4_NATIVE_SPARSE_FUSED=1`: one fused sparse MLA kernel per layer per tile (`batched_fs2_g4_d4_32`) instead of separate partial and combine passes, keeping partials out of main memory.

Both change floating-point summation order slightly. They are **100% repeatable** for a given binary and settings, but greedy (`temperature=0`) text is **not bit-identical to baseline on every prompt**:

| Prefill setting | Text identical to baseline | Reasoning identical to baseline |
|---|---|---|
| Fused sparse MLA only (`HY4_NATIVE_SPARSE_FUSED=1`) | 7 of 11 prompts | 7 of 11 prompts |
| Both enabled (default in `serve.sh`) | 5 of 11 prompts | 7 of 11 prompts |

Tested on 11 prompts from 40 to 41,204 tokens. Where text differed, it was a synonym on a near-tie (such as `statements` vs `sentences`): code and maths answers matched token for token (128/128 tokens each) and nothing looped.

To restore exact baseline rounding and baseline prefill speeds, set both variables to `0` before starting (for example `HY4_NATIVE_SWA_WMMA=0 HY4_NATIVE_SPARSE_FUSED=0 ./serve.sh`, or `Environment=` in a systemd drop-in). Both flags only touch prompt tiles (`width >= 32`); the decode and drafting kernels are unchanged.

## Quality

Measured against Tencent's BF16 original on 10,888 tokens that Hy4-flash wrote itself: mean KL 0.0087, and the same first
choice at 96.6% of positions. This was measured on the Maya-L weights in our own test harness, not through this engine's
kernels. Peasant Smith reports 0.012 and 96.6% on a larger set.

## Install

Needs Linux, ROCm with HIP under `/opt/rocm`, `hrx-loom` 0.3.0 in `~/loom/.venv`, a C++20 compiler, Python 3 and about
160 GB free on an SSD. The 63 GB n-gram table is read from the SSD while the model runs.

```bash
./setup.sh                 # downloads and checks the weights, fetches Project Maya v1.1.81
make -C native -j3         # LOOM_COMPILE=/path/to/loom-compile if it is elsewhere
./serve.sh                 # OpenAI-compatible API on http://127.0.0.1:8733
```

The engine keeps 16 GB of memory free and refuses to start if the model would not fit.

## Limits

- Tested on `gfx1151` only. One request runs at a time; others wait.
- The setup here is text only, with a 131,072-token context.

## Credits

- **[Tencent Hy team](https://huggingface.co/tencent/Hy4-flash)**: the Hy4-flash model.
- **[Peasant Smith](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF) and [Project Maya](https://github.com/mw00/project-maya)**:
  the Maya-L weights and the HTTP server.
- **[AngelSlim](https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6)**: the DFly2-B6 drafter.
- **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)**: the GGUF format and quantization types.
- **[AMD ROCm / Loom](https://github.com/ROCm/hrx-system)**: the compiler and GPU runtime.

Our code is under the [MIT License](LICENSE). The weights are not in this repository and keep their own licenses, including
the [Tencent Hy License](licenses/Tencent-Hy-License-1.0.txt); see [NOTICE](NOTICE). This is an independent project, not
affiliated with or endorsed by any of the above.
