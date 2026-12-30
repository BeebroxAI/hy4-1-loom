# HY4-1-loom: Hy4.1-flash on one AMD Strix Halo

A native inference engine for [Tencent's Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) (220B parameters, about 12B
active per token) on a single Strix Halo machine with 128 GB of memory. The GPU kernels are written in
[AMD Loom](https://github.com/ROCm/hrx-system) for the Radeon 8060S (`gfx1151`).

It runs [Peasant Smith's Maya-L weights](https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF): 8-bit attention, shared
experts and output head, 4-bit routed experts (5-bit on five layers). Other quantizations do not load. The
[DFly2-B6 drafter](https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6), trained for Hy4-flash, proposes up to five tokens at
a time. The model's own DFly2.1 drafter also works, but was slower on prose.

![Hy4.1-flash on one Strix Halo: prompt reading 759 tok/s at 32K and 706 at 512K, decode 34.9 tok/s on average, a pagoda scene coded by the model, and credits](docs/assets/hy4.1-flash-speed.png)

The pagoda is a frame from a live three.js scene that Hy4.1-flash wrote on this engine from one prompt. It worked as a coding
agent and fixed its own errors along the way.

## Gains over the first Hy4-flash builds

| | Hy4-flash, 25 to 27 December | Hy4.1-flash, 30 December | Change |
|---|---:|---:|---:|
| Decode without drafting | 21.6 tok/s | 21.6 tok/s | 0% |
| Decode with drafting, average of 10 prompts | 32.4 tok/s | **33.8 tok/s** | +4% |
| Decode with drafting, code prompt | 43.0 tok/s | **47.6 tok/s** | +11% |
| Decode with drafting, prose prompt | 32.7 tok/s | **33.4 tok/s** | +2% |
| Reading 1K tokens | 502 tok/s | **666 tok/s** | +33% |
| Reading 2K tokens | 430 tok/s | **591 tok/s** | +38% |
| Reading 8K tokens (average of two documents) | 440 tok/s | **732 tok/s** | +66% |
| Reading 32K tokens | 426 tok/s | **759 tok/s** | +78% |
| Reading 523K tokens | 446 tok/s | **706 tok/s** | +58% |

- Same prompts, greedy sampling, up to 256 new tokens, two passes; the 523K prompt was read once per build.
- The prompt-reading gain comes from the engine: on the same build both models read equally fast.
- The two models write different texts, so the decode rows do not compare equal work. On a larger set of prompts with the
  same engine, Hy4.1-flash decodes slightly slower than Hy4-flash; see [below](#compared-with-hy4-flash).

## Measured speed

Ryzen AI Max+ 395, 128 GB, Fedora, one request at a time, 2026-12-29.

| Decode, 52 prompts of up to 200 new tokens | First run | Second run |
|---|---:|---:|
| DFly2-B6, up to 5 drafts (default) | **34.8 tok/s** | **34.9 tok/s** |
| DFly2.1, up to 7 drafts | 33.6 tok/s | 33.6 tok/s |

| By type of text, tok/s | Prompts | DFly2-B6 | DFly2.1 |
|---|---:|---:|---:|
| Prose | 6 | **28.6** | 24.3 |
| Prose with thinking, temperature 0.9 | 6 | **27.0** | 24.9 |
| Short chat | 15 | 47.8 | **48.5** |
| Short chat with thinking, temperature 0.9 | 15 | 34.1 | **35.1** |
| Slovene | 3 | **31.7** | 28.2 |
| Writing code | 3 | **33.7** | 32.4 |
| Editing code in a 16K-token context | 1, run twice | **31.9** | 31.4 |
| Editing code in a 60K-token context | 1, run twice | 35.4 | 35.4 |

- Prose decides it. On the 40 prompts that are not prose, both drafters average 37.8 tok/s.
- All 52 texts were the same with either drafter, at temperature 0 and with seeded sampling at 0.9.
- On the same 40 prompts, DFly2.1 with 5 drafts reached 37.3 tok/s, and no drafting 21.4.
- To use DFly2.1, put the last shard of [Tencent's release](https://huggingface.co/tencent/Hy4.1-flash) in a folder as
  `model.safetensors` and pass `--dfly21 DIR --draft 7 --draft-floor 0.8 --prefix-floor 0.8` in `build/config.json`.

| Reading a prompt from an empty cache | Time |
|---|---:|
| 131K tokens | 175.3 s |
| 262K tokens | 357.3 s |
| 523K tokens | 741.2 s |

- At 523K tokens it found 12 of 12 facts hidden in the prompt and decoded at 19.3 tok/s without drafting. One pass, 2026-12-30.

## Pictures

Picture input is on by default. The server takes OpenAI `image_url` parts and Anthropic `image` blocks, as base64 data,
http(s) links or paths on the server.

| Picture | Tokens | Time to read the prompt |
|---|---:|---:|
| 1280x416 | 533 | 1.2 s |
| 960x672 | 651 | 1.4 s |
| 2048x2048 (the largest size used) | 4,160 | 8.2 s |

- The picture encoder matches Project Maya's on six pictures: mean cosine similarity of the output rows 0.9999 or higher.
- Eight picture prompts gave the same text with and without drafting.
- On four pages of small print it answered 32 of 32 questions correctly.
- Small print can be misread: on a full 2048x2048 page, this engine and Maya's both read `TURQ-5182` as `TURQO-5182`.
- Text answers and drafted decode speed did not change with pictures on.
- Video is refused. Tencent lists text and images as the model's inputs.
- To turn pictures off, remove `--vision` from `build/config.json`.

### Compared with Hy4-flash

With the same DFly2-B6 drafter, Hy4-flash averaged 38.4 tok/s on the 40 prompts that are not prose, against 37.8 for
Hy4.1-flash. On the 12 prose prompts it reached 30.4 (one run) against 27.8. The models write different texts, so this is not
equal work. Prompt reading takes the same time.

## Earlier measurements with Hy4-flash

This engine ran Hy4-flash until 2026-12-28. The kernel measurements below were made with it and the DFly2-B6 drafter.
The two models have the same tensor layout and use the same prompt-reading kernels.

### First release (2026-12-25)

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

### Current kernels, 512K context (2026-12-27)

| Prompt depth | Previous build | Current build | Speed-up |
|---|---:|---:|---:|
| First 64K tokens | 118.9 s | 115.3 s | +3.1% |
| 256K to 384K | 328.1 s | 315.1 s | +4.1% |
| Whole 523,281-token prompt | 1,218.4 s | **1,171.6 s** | **+4.0%** |

- One full pass per build; the previous build repeated its first 64K within 0.7%.
- The two builds gave bit-identical logits at 64 positions after the prompt, and both found 12 of 12 facts hidden in it.
- The tables above were measured on older kernels and have not been repeated on this build.

### Short vocabulary head for drafting (2026-12-28)

The drafter reads 49,152 vocabulary rows instead of all 120,832: frequent tokens (`native/draft_vocab.txt`) plus recent
tokens of the conversation. Checking still uses the full head, so a missing token can only cost speed.

| Decode, 37 prompts of 192 tokens each | tok/s |
|---|---:|
| Full head, before and after | 37.00 and 36.95 |
| Short head | **38.46 (+4.0%)** |

- All 37 outputs were identical, at temperature 0 and with seeded sampling at 0.9.
- The gain ranged from +2.9% (60K-token code context) to +4.8% (short chat).
- Set `HY4_NATIVE_DRAFT_VOCAB=0` to use the full head.

### Faster expert kernels for prompt reading (2026-12-28)

| Reading a 131K-token prompt | Time | Tokens/s |
|---|---:|---:|
| Previous kernels, before and after | 233.0 s and 233.8 s | 562.6 and 560.7 |
| New kernels | **229.8 s (+1.4%)** | **570.4** |

- Logits were bit-identical at every compared position, and generated text was the same.
- In kernel tests on 4,096 tokens, the 5-bit expert layers took about 11% less time and the 4-bit layers about 5% less.
- `hy4` and `experts.hsaco` must come from the same build: the 5-bit output kernel now uses 256 threads instead of 512.

### Faster sparse-index scoring (2026-12-28)

| Reading a 131K-token prompt | Time | Tokens/s |
|---|---:|---:|
| Previous kernels, before and after | 229.2 s and 230.1 s | 571.9 and 569.8 |
| New kernels | **224.4 s (+2.1%)** | **584.1** |

- The gain grows with depth: about zero in the first 20K tokens, +4.5% in the last 4,096.
- Logits were bit-identical at every compared position, and generated text was the same.
- `hy4` and `indexer.hsaco` must come from the same build.

### Faster attention (2026-12-28)

| At 131K tokens | Previous build, before and after | New build |
|---|---:|---:|
| Reading the prompt | 224.4 s and 224.5 s | **220.9 s (+1.6%)** |
| Decode with drafting, tok/s | 31.71 and 31.75 | **32.33 (+1.8%)** |
| Decode without drafting, tok/s | 19.90 and 19.89 | 19.92 |

- With drafting, a 16K-token prompt gained 1.9% and short prompts 0.2%.
- Logits were bit-identical at every compared position, and all generated text was the same.
- `hy4` and `mla.hsaco` must come from the same build.

### Padded rows for matrix attention (2026-12-28)

| Reading a 131K-token prompt | Time | Tokens/s |
|---|---:|---:|
| Previous kernels, before and after | 220.8 s and 220.9 s | 593.8 and 593.5 |
| New kernels | **202.5 s (+9.0%)** | **647.4** |

- The gain is similar at every depth up to 131K, and on short tails from 383 tokens.
- Logits were bit-identical at every compared position, and all generated text was the same.

### Full 512K context with the 2026-12-28 kernels

| At 523K tokens | Kernels of 2026-12-27 | Kernels of 2026-12-28 |
|---|---:|---:|
| Reading the whole prompt | 1,172.3 s | **964.1 s (+21.6%)** |
| Decode without drafting, tok/s | 17.84 | 17.93 |
| Decode with drafting, list prompt, tok/s | 35.63 | 37.71 |
| Decode with drafting, thinking prompt, tok/s | 25.49 | 26.76 |

- One pass per build. From an empty cache, the new kernels read 131K tokens in 202.0 s and 262K in 431.5 s.
- Logits were bit-identical at 64 positions after the full prompt, and all 20 generated texts were the same.
- Both builds found 12 of 12 facts hidden in the prompt.

### 4-bit expert gate in fewer registers (2026-12-28)

| Reading a 131K-token prompt | Time | Tokens/s |
|---|---:|---:|
| Previous kernels, before and after | 202.5 s and 202.7 s | 647.4 and 646.6 |
| New kernels | **198.4 s (+2.1%)** | **660.8** |

- The gate kernel now fits in 192 vector registers, so two of its workgroups can run where one did.
- Includes attention kernels that load data further ahead, worth +0.7% when tested alone.
- Logits were bit-identical at every compared position, and all generated text was the same.

Full 512K context, repeated with these kernels (one pass per build):

| From an empty cache | Before | With this change |
|---|---:|---:|
| Reading 131K tokens | 202.0 s | 197.6 s |
| Reading 262K tokens | 431.5 s | 422.2 s |
| Reading 523K tokens | 964.1 s | **944.1 s (+2.1%)** |
| Decode at 523K without drafting, tok/s | 17.93 | 17.94 |
| Decode at 523K with drafting, list prompt, tok/s | 37.71 | 37.74 |

- All 26 generated texts were the same, and 12 of 12 facts hidden in the prompt were found.
- A prompt that exactly fills the context is accepted; one token more is rejected.

### Screened sparse index (2026-12-28)

| Reading a 262K-token prompt | Time | Tokens/s |
|---|---:|---:|
| Previous kernels, before and after | 420.9 s and 421.8 s | 622.9 and 621.6 |
| New kernels | **402.6 s (+4.5%)** | **651.1** |

- Matrix units score every index entry approximately; entries that could still reach the top 511 are then scored exactly. The selected entries are bit-identical.
- It starts at position 65,536, because it is slower at shallow depth. The gain grows from there, to +7.6% in the last 22K tokens of this prompt.
- Logits were bit-identical at every compared position, and all generated text was the same.
- It uses about 1.1 GiB more memory at 512K. `hy4` and `indexer.hsaco` must come from the same build.

Full 512K context, repeated with these kernels (one pass per build):

| From an empty cache | Before | With this change |
|---|---:|---:|
| Reading 131K tokens | 197.6 s | **193.7 s (+2.0%)** |
| Reading 262K tokens | 422.2 s | **402.1 s (+5.0%)** |
| Reading 523K tokens | 944.1 s | **832.7 s (+13.4%)** |
| Decode at 523K without drafting, tok/s | 17.94 | 17.93 |
| Decode at 523K with drafting, list prompt, tok/s | 37.74 | 37.72 |
| Decode at 523K with drafting, thinking prompt, tok/s | 26.78 | 26.76 |

- Logits were bit-identical at 64 positions after each of the three depths, all 26 generated texts were the same, and 12 of 12 facts hidden in the prompt were found.

### Screened sparse index in decode (2026-12-29)

Hy4.1-flash with a 262K-token context, previous build before and after the new one:

| | Before | New build | After | Gain |
|---|---:|---:|---:|---:|
| Decode without drafting, ms per token | 52.08 | **50.12** | 52.06 | +3.9% |
| Decode with drafting, ms per token | 34.83 | **33.99** | 34.91 | +2.5% |
| Reading the 262K-token prompt | 394.6 s | **388.3 s** | 395.0 s | +1.6% |

- Decode and draft checks now screen the index too, from position 98,304. At 65,536 it was slower in kernel tests with one to six tokens.
- Logits were bit-identical at every compared position, and all generated text was the same.
- `hy4` and `indexer.hsaco` must come from the same build.

Full 512K context, repeated with this build (one pass per build):

| From an empty cache | Before | With this change |
|---|---:|---:|
| Reading 131K tokens | 191.1 s | 191.0 s |
| Reading 262K tokens | 395.2 s | **389.5 s (+1.5%)** |
| Reading 523K tokens | 819.0 s | **807.8 s (+1.4%)** |
| Decode at 131K without drafting, tok/s | 19.89 | **20.18 (+1.5%)** |
| Decode at 262K without drafting, tok/s | 19.16 | **19.90 (+3.9%)** |
| Decode at 523K without drafting, tok/s | 17.92 | **19.30 (+7.7%)** |

- Logits were bit-identical at 64 positions after each of the three depths, all 36 generated texts were the same, and 12 of 12 facts hidden in the prompt were found.
- The earlier run had no drafter loaded, so drafted decode is not compared here.

### Fused prompt-reading kernels (2026-12-30)

Hy4.1-flash, the build of 2026-12-29 against the new one, full 512K context, one pass per build:

| From an empty cache | Before | With this change | Speed now |
|---|---:|---:|---:|
| Reading 131K tokens | 191.0 s | **175.3 s (+9.0%)** | 748 tok/s |
| Reading 262K tokens | 389.5 s | **357.3 s (+9.0%)** | 734 tok/s |
| Reading 523K tokens | 807.8 s | **741.2 s (+9.0%)** | 706 tok/s |
| Decode at 523K without drafting, tok/s | 19.30 | 19.25 | |
| Decode at 523K with drafting, list prompt, tok/s | 48.14 | 48.06 | |
| Decode at 523K with drafting, thinking prompt, tok/s | 29.24 | 29.21 | |

- The query and value projections now do the rotary split and the output gate themselves, and write packed input for the next projection.
- Prompt steps that predict nothing stop after the last layer's cache and index writes.
- The 5-bit expert gate, router, index query, mixing and sliding-window attention are faster too.
- Two repeated tests at 131K, each with the previous build before and after, gave +5.4% and a further +3.1%.
- Logits were bit-identical at 64 positions after each of the three depths, all 36 generated texts were the same, and 12 of 12 facts hidden in the prompt were found.
- Image input was tested afterwards, see [Pictures](#pictures).
- `hy4`, `batch.hsaco`, `dense.hsaco`, `experts.hsaco` and `prefill_v2.hsaco` must come from the same build.

### Faster 8-bit projections (2026-12-29)

| Reading a 131K-token prompt | Time | Tokens/s |
|---|---:|---:|
| Previous kernels, before and after | 193.8 s and 194.4 s | 676.5 and 674.3 |
| New kernels | **190.7 s (+1.6%)** | **687.5** |

- The weights stay 8-bit. Only the order of independent instructions, the loads and the split of work between waves changed.
- Logits were bit-identical at every compared position, and all generated text was the same. Decode is unchanged.
- `hy4` and `batch.hsaco` must come from the same build.

Full 512K context, repeated with these kernels (one pass per build):

| From an empty cache | Before | With this change |
|---|---:|---:|
| Reading 131K tokens | 193.7 s | **190.4 s (+1.7%)** |
| Reading 262K tokens | 402.1 s | **395.6 s (+1.6%)** |
| Reading 523K tokens | 832.7 s | **819.4 s (+1.6%)** |
| Decode at 523K without drafting, tok/s | 17.93 | 17.94 |
| Decode at 523K with drafting, list prompt, tok/s | 37.72 | 37.73 |
| Decode at 523K with drafting, thinking prompt, tok/s | 26.76 | 26.77 |

- Logits were bit-identical at all three depths, all 26 generated texts were the same, and 12 of 12 facts hidden in the prompt were found.

## Prefill optimizations and output exactness

`serve.sh` turns on every prefill optimization by default. Two of them were compared with the baseline text:

- `HY4_NATIVE_SWA_WMMA=1`: WMMA matrix attention for the 64-wide sliding-window layers (about 1.7× faster kernel time there).
- `HY4_NATIVE_SPARSE_FUSED=1`: one fused sparse MLA kernel per layer per tile (`batched_fs2_g4_d4_32`) instead of separate partial and combine passes, keeping partials out of main memory.

Both change floating-point summation order slightly. They are **100% repeatable** for a given binary and settings, but greedy (`temperature=0`) text is **not bit-identical to baseline on every prompt**:

| Prefill setting | Text identical to baseline | Reasoning identical to baseline |
|---|---|---|
| Fused sparse MLA only (`HY4_NATIVE_SPARSE_FUSED=1`) | 7 of 11 prompts | 7 of 11 prompts |
| Both enabled | 5 of 11 prompts | 7 of 11 prompts |

Tested on 11 prompts from 40 to 41,204 tokens. Where text differed, it was a synonym on a near-tie (such as `statements` vs `sentences`): code and maths answers matched token for token (128/128 tokens each) and nothing looped.

Added since then:

| Variable | What it does |
|---|---|
| `HY4_NATIVE_EXPERT_JOB=512`, `HY4_NATIVE_Q5_SUMS=1` | Larger expert jobs, and reused activation sums for the 5-bit experts |
| `HY4_NATIVE_Q8_U18=1` | Faster large 8-bit projections |
| `HY4_NATIVE_IX_T2=1` | Sparse-attention index scoring that shares each query read |
| `HY4_NATIVE_SPARSE_WMMA=1`, `HY4_NATIVE_SWA_SP=1` | Matrix-unit sparse attention, and sliding-window attention with prepared queries |
| `HY4_NATIVE_PREFILL_V2=1` | Three more kernels, bit-identical to the ones they replace |
| `HY4_NATIVE_IX_SCREEN=65536` | Screens the sparse index from this prompt position, and in decode from 98,304 or this position if higher; `0` turns it off, needs `HY4_NATIVE_IX_T2=1` |

Any variable can be set to `0` before starting (for example `HY4_NATIVE_PREFILL_V2=0 ./serve.sh`, or `Environment=` in a systemd drop-in). Only `HY4_NATIVE_IX_SCREEN` also affects decode; the others only touch prompt tiles.

## Quality

- **Known weak spot:** on long, repetitive synthetic machine logs, Hy4.1-flash predicts clearly worse than Hy4-flash (loss 2.62
  against 1.94 on one passage). It failed the limit we had set for that test. Project Maya's engine shows a similar drop, so
  the model or its quantization is the likely cause, but this is not proven.
- On code samples it predicted better than Hy4-flash (loss 1.16 against 1.43, 6 passages, most of the gain from one file). On
  book text the difference was within the noise (3.43 against 3.61, 10 passages).
- These weights have not been compared with Tencent's BF16 original here. For Hy4-flash Maya-L we measured a mean KL of 0.0087
  and the same first choice at 96.6% of 10,888 positions, in our own test harness.

## Install

Needs Linux, ROCm with HIP under `/opt/rocm`, `hrx-loom` 0.3.0 in `~/loom/.venv`, a C++20 compiler, Python 3 and about
160 GB free on an SSD. The 63 GB n-gram table is read from the SSD while the model runs.

```bash
./setup.sh                 # downloads and checks the weights, fetches Project Maya v1.1.81
make -C native -j3         # LOOM_COMPILE=/path/to/loom-compile if it is elsewhere
./serve.sh                 # OpenAI-compatible API on http://127.0.0.1:8733
```

`serve.sh` asks the engine to keep 10 GiB of memory free (`HY4_SYS_RESERVE_GIB`); it refuses to start if the model would not fit.

## Limits

- Tested on `gfx1151` only. One request runs at a time; others wait.
- Thinking is on or off. The levels low, medium, high and max gave the same output.
- The setup here has a 524,288-token context.

## Credits

- **[Tencent Hy team](https://huggingface.co/tencent/Hy4.1-flash)**: the Hy4.1-flash and Hy4-flash models, and the DFly2.1 drafter, which the engine can also load.
- **[Peasant Smith](https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF)**: the Maya-L weights.
- **[Project Maya](https://github.com/mw00/project-maya)** by Peasant Smith and contributors, with Niko1221 and the Strata contributors:
  the HTTP server and pack tools, and the reference engine we checked our output against. Several kernels follow its order of arithmetic.
- **[AngelSlim](https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6)** (Tencent): the DFly2-B6 drafter used by default.
- **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)**: the GGUF format and the quantization types.
- **[AMD ROCm / Loom](https://github.com/ROCm/hrx-system)**: the GPU runtime and the kernel compiler.

Our code is under the [MIT License](LICENSE). The weights are not in this repository and keep their own licenses, including
the [Tencent Hy License](licenses/Tencent-Hy-License-1.0.txt); see [NOTICE](NOTICE). This is an independent project, not
affiliated with or endorsed by any of the above.
