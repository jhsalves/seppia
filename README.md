<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/seppia-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/seppia-banner-light.png">
    <img alt="sfumato seppia: bare-metal C++20 and CUDA LLM inference engine" src="docs/assets/seppia-banner-dark.png" width="100%">
  </picture>
</p>

<h3 align="center">
Bare-metal C++20 and CUDA LLM inference for Qwen4-35B-A3B and Inkling-2-Mini with 1M context on one 24 GiB GPU
</h3>

<p align="center">
| <a href="#about"><b>Why seppia</b></a> | <a href="#run-1m-context-in-60-seconds"><b>1M Context Quickstart</b></a> | <a href="#how-1m-context-fits-in-24-gib"><b>How 1M Fits in 24 GiB</b></a> | <a href="#benchmarks"><b>Benchmarks</b></a> | <a href="#build"><b>Build</b></a> | <a href="#references--credits"><b>References</b></a> |
</p>

---

> [!WARNING]
> **Super early beta.** `seppia` is under active development. Expect rough edges and breaking CLI changes.

<p align="center">
  <b>Anthropic has banned us for developing this, so we are now using Gemini Neon.</b>
</p>

<p align="center">
  <img alt="Anthropic account ban email" src="docs/assets/anthropic-ban.jpeg" width="320">
</p>

## About

**You should not need a $30,000 datacenter GPU or a Python stack to run frontier MoEs at hardware speed.**

`seppia` is a single-binary C++20 and CUDA inference engine for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). It holds 1,048,576 native context tokens on one 24 GiB GPU with [SealKV](https://arxiv.org/abs/2612.02036) trellis-coded KV compression and streams Qwen4's 20.5B n-gram table from host RAM at `0.00 GiB` VRAM. Native [DFlash2](https://github.com/z-lab/dflash) and [DSpark](https://arxiv.org/abs/2607.05147) drafters accelerate decoding behind an OpenAI-compatible HTTP server and built-in chat UI.

Native Linux and Windows builds target RTX 3090 `sm_86`, RTX 4090 `sm_89`, and Blackwell `sm_120a`. Sibling project: [sfumato-ai/tela](https://github.com/sfumato-ai/tela).

<p align="center">
  <img alt="seppia streaming Qwen4-35B-A3B with 1M context, DFlash2, and live telemetry HUD in 1x real-time on one 24 GiB RTX 4090" src="docs/assets/seppia-demo-qwen4-1m-470tps.gif" width="100%">
</p>

<p align="center">
  <sub>1x real-time capture on one 24 GiB RTX 4090: Qwen4-35B-A3B + DFlash2 + 1M native context + CUDA W4A8 Vision all loaded in 23.0 GiB VRAM (1,596 tokens in 3.47 s, 470.0 tok/s live interactive chat; up to 854.3 tok/s HumanEval on RTX 4090, 598.3 tok/s on RTX 3090, and 476.7 tok/s at 512K depth). <a href="docs/assets/seppia-demo-qwen4-1m-470tps.mp4">Full 60 FPS MP4</a>.</sub>
</p>

---

## Run 1M Context in 60 Seconds

### 1. Build or grab a [Release binary](https://github.com/sfumato-ai/seppia/releases)

Requires CMake 3.28+, Ninja, a C++20 compiler, and CUDA Toolkit 12.4+. Blackwell `sm_120a` requires CUDA 12.8+.

```bash
git clone https://github.com/sfumato-ai/seppia.git && cd seppia
cmake --preset sm89 && cmake --build --preset sm89 -j   # presets: sm86 (3090), sm89 (4090), sm120 (5090/PRO 6000)
```

### 2. Download Qwen4-35B-A3B and optional `DFlash2` drafter

Pull `UD-IQ4_XS` from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and the optional 754 MB drafter from [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). The checkpoint takes 31 GB on disk: 20 GB of weights in shard 1 and 11 GB for the n-gram table in shard 2.

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*" --local-dir ./Qwen4-35B-A3B/UD-IQ4_XS
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./Qwen4-35B-A3B/DFlash2
```

### 3. Serve 1M (`1,048,576`) context on one 24 GiB GPU

Swap `sm89` for `sm86` on RTX 3090 or `sm120` on Blackwell. Both commands enable 2-bit [SealKV](https://arxiv.org/abs/2612.02036) via `--quant kv=seal2` so the full 1M context fits in 24 GiB VRAM.

```bash
# 1M context + DFlash2 speculative decoding (23.0 GiB VRAM)
./build/sm89/seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=seal2 --embed-host --ctx 1048576 --port 8003

# 1M context, plain decode (22.0 GiB VRAM)
./build/sm89/seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter none --quant kv=seal2 --embed-host --ctx 1048576 --port 8003
```

Open `http://127.0.0.1:8003` for the built-in chat UI or point any OpenAI-compatible client at `http://127.0.0.1:8003/v1`.

### Run Inkling-2-Mini

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./Inkling-2-Mini

# 1M context + Hybrid DSpark (22.4 GiB VRAM)
./build/sm89/seppia serve ./Inkling-2-Mini \
  --drafter hybrid --quant kv=seal2,dense=int8,vision=int8 --ctx 1048576 --port 8003

# 512K context, plain decode (19.5 GiB VRAM)
./build/sm89/seppia serve ./Inkling-2-Mini \
  --drafter none --quant kv=seal2,dense=int8 --ctx 524288 --port 8003
```

---

## How 1M Context Fits in 24 GiB

### 0.00 GiB VRAM N-Gram Table (PLE)

Qwen4-35B-A3B stores a 20.5B-parameter per-layer n-gram embedding table in shard 2. `seppia` maps that 11 GB file into host RAM via read-only hugepage `mmap` with zero startup copy and `0.00 GiB` GPU VRAM. Active rows stream over PCIe overlapped behind layer 0 at `0.005 ms` GPU cost. Keep `00001-of-00002.gguf` and `00002-of-00002.gguf` in the same folder and pass shard 1 to `seppia`; if shard 2 sits elsewhere, pass `--ple-path /path/to/ple.gguf`.

### KV Cache Formats

Uncompressed KV caches overflow a 24 GiB card well before 1M tokens. `seppia` implements [TurboQuant](https://arxiv.org/abs/2504.19874) and trellis-coded [SealKV](https://arxiv.org/abs/2612.02036) in zero-spill CUDA kernels; `seal2` packs 1M full-attention KV tokens on Inkling-2-Mini into `4.82 GiB` with zero speculative verification violations. Full scaling curves and algorithm details live in [docs/sealkv.md](docs/sealkv.md).

| Format | Bits / Val | KV VRAM @ 1M | 4K Mean KL ↓ | Top-1 Match ↑ | Spec Violations |
|---|---:|---:|---:|---:|---:|
| `k8v4` | 6.06 | 12.13 GiB | 0.003474 | 94.12% | — |
| `tq4` | 4.06 | 8.13 GiB | 0.002057 | 97.06% | 1 |
| `tq3` | 3.06 | 6.13 GiB | 0.011500 | 97.06% | 2 |
| `seal4` | 4.41 | 8.82 GiB | 0.001062 | 100.00% | 0 |
| `seal3` | 3.41 | 6.82 GiB | 0.002047 | 97.06% | 0 |
| **`seal2`** | **2.41** | **4.82 GiB** | **0.004645** | **97.06%** | **0** |

*Measured on Inkling-2-Mini against unquantized BF16 with `dense=int8`. Lower Mean KL stays closer to BF16 logits; higher Top-1 Match agrees more often on the greedy token; Spec Violations counts speculative verify mismatches against BF16, where `0` is exact.*

---

## Benchmarks

All prompts come from [`Francesco/llm-serving-bench`](https://huggingface.co/datasets/Francesco/llm-serving-bench) `v3.3`. Direct engine numbers below run in-process via `seppia bench` ([`src/cli/bench.cpp`](src/cli/bench.cpp), [`src/cli/bench_suite.cpp`](src/cli/bench_suite.cpp)), while the multi-engine comparison section measures every server over OpenAI HTTP SSE via [`benchmark/bench.py`](benchmark/bench.py). Reproduce direct runs with `./build/sm89/seppia bench MODEL --suite short` or `--suite code`.

<p align="center">
  <img src="docs/assets/fig_seppia_vs_sglang.png" alt="seppia on 1x RTX 4090 vs SGLang on 1x H200 and Qwen4 1M Native Context" width="100%">
</p>

Runs below were measured on idle local RTX 4090 `sm_89` and RTX 3090 `sm_86` 300 W GPUs with `tokens=256`, `temperature=0.0`, `kv=seal2`, and CUDA Graphs enabled. Throughput is decode speed in **tok/s** where higher is better; values in parentheses show accepted tokens per verify step (**tok/verify**, higher is better).

### Qwen4-35B-A3B (`UD-IQ4_XS`, `--embed-host`, `0.00 GiB` N-Gram VRAM, `ctx=32,768`)

#### RTX 4090 (24 GiB)

| Mode | KV Cache | VRAM | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | `bf16` | 19.3 GiB | — | — | 232.0 tok/s | — |
| Native MTP (`--drafter mtp`, zero download) | `bf16` | 20.1 GiB | — | — | 394.6 tok/s (2.54) | — |
| `DFlash2` (`--drafter dflash2`) | `seal2` (2-bit, 1M-ready) | 19.4 GiB | **375.1 tok/s** (2.67) | **554.2 tok/s** (4.07) | 798.0 tok/s (6.17) | **820.3 tok/s** (6.23) |
| `DFlash2` (`--drafter dflash2`) | `bf16` (16-bit lossless) | 19.8 GiB | 366.5 tok/s (2.70) | 526.7 tok/s (4.01) | 807.9 tok/s (5.95) | 805.7 tok/s (6.10) |
| **Hybrid `DFlash2` (`--drafter hybrid`)** | **`bf16` (16-bit lossless)** | 20.0 GiB | — | — | **854.3 tok/s** (6.18) | — |

Warm boot takes `2.9 s` on RTX 4090 with median HumanEval TTFT at `30.0 ms` and short-prompt TTFT at `17.9–23.5 ms`. At `--ctx 524288` with `kv=seal2`, RTX 4090 decodes up to `476.7 tok/s` at 512K context depth (`B ok`). At `--ctx 1048576` with `kv=seal2`, RTX 4090 fits `DFlash2` in `23.0 GiB` VRAM and passes `2/2` needle recall at 1,009,499 tokens (25% depth) and 1,009,494 tokens (75% depth).

#### RTX 3090 (24 GiB, 300 W)

| Mode | KV Cache | VRAM | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | `bf16` | 18.8 GiB | — | — | 159.8 tok/s | — |
| Native MTP (`--drafter mtp`, zero download) | `seal2` | 21.1 GiB | — | — | 229.0 tok/s (2.51) | — |
| Hybrid `DFlash2` (`--drafter hybrid`) | `bf16` | 19.5 GiB | — | — | 580.5 tok/s (5.94) | — |
| `DFlash2` (`--drafter dflash2`) | `seal2` (2-bit, 1M-ready) | 19.3 GiB | 229.1 tok/s (2.61) | 342.0 tok/s (4.06) | 593.2 tok/s (6.22) | **516.0 tok/s** (6.11) |
| **`DFlash2` (`--drafter dflash2`)** | **`bf16` (16-bit lossless)** | 19.4 GiB | **239.6 tok/s** (2.69) | **360.5 tok/s** (4.18) | **598.3 tok/s** (6.19) | 499.7 tok/s (5.82) |

Warm boot takes `4.8 s` on RTX 3090 with median HumanEval TTFT at `42.7 ms`. At `--ctx 524288` with `kv=seal2`, RTX 3090 decodes up to `326.2 tok/s` at 512K context depth (`B ok`). At `--ctx 1048576`, RTX 3090 holds 1M context in `22.4 GiB` VRAM.

#### Cold Prefill Across KV Cache Modes (`0%` prefix cache, LongBench-v2)

Every run starts from an empty KV cache (`reuse=none`). Lossless `bf16` and `fp8` deliver peak short-window prefill, while `seal2` extends the same 24 GiB GPU to 512K–1M tokens with Tensor-Core sparse attention and fused 2-kernel QSA top-K selection.

| GPU | KV Cache | 4K (`2,043 tok`) | 8K (`6,155 tok`) | 16K (`13,507 tok`) | 224K (`242,510 tok`) | 512K (`516K–521K tok`) |
|---|---|---:|---:|---:|---:|---:|
| RTX 4090 | `fp8` (8-bit) | **18,891 tok/s** | 17,342 tok/s | 17,379 tok/s | **16,090 tok/s** (`549.7` dec, `202.8` plain) | — |
| RTX 4090 | `bf16` (16-bit lossless) | 18,642 tok/s | **17,417 tok/s** | **17,448 tok/s** | — | — |
| RTX 4090 | `seal2` (2-bit, `ctx=512K`) | 15,881 tok/s | 14,625 tok/s | 14,616 tok/s | **14,505 tok/s** (`359.2` dec) | **12,733 tok/s** (`394.6–476.7` dec, `21.7 GiB`, `B ok`) |
| RTX 3090 | `bf16` (16-bit lossless) | **8,845 tok/s** | **7,667 tok/s** | **7,557 tok/s** | — | — |
| RTX 3090 | `fp8` (8-bit, `ctx=256K`) | — | 7,440 tok/s | — | **6,546 tok/s** (`300.2` dec, `137.9` plain, `B ok`) | — |
| RTX 3090 | `seal2` (2-bit, `ctx=512K`) | 6,748 tok/s | 6,219 tok/s | 6,188 tok/s | **5,954 tok/s** (`253.7` dec, `B ok`) | **5,304 tok/s** (`270.7–326.2` dec, `21.6 GiB`, `B ok`) |

#### Single-GPU Engine Comparison (`Qwen4-35B-A3B UD-IQ4_XS`, Same `benchmark/bench.py`, `vision=off`)

All engines below were measured locally with [`benchmark/bench.py`](benchmark/bench.py) (`Francesco/llm-serving-bench` `v3.3`, `temperature=0.0`, identical untimed warmup, `0%` prefix-cache reuse on cold prefill, **vision tower OFF** on every engine) on the exact same `UD-IQ4_XS` GGUF shards. Full raw numbers, hardware logs, and exact versions live in [`benchmark/metrics.json`](benchmark/metrics.json); regenerate all figures with `python3 scripts/plot_qwen4_competitors.py`.

- **Exact versions tested:** `seppia v0.5.0`, [Strata](https://github.com/Niko1221/Strata) `0.2.27` (`build 0.1.74.4`), [llama.cpp](https://github.com/ggml-org/llama.cpp) `1.1.1-dev` (`build 12977`, `commit 1579b0254`, `server-cuda`), [vLLM](https://github.com/vllm-project/vllm) `0.34.0`, and [SGLang](https://github.com/sgl-project/sglang) `1.0.0`.
- **KV cache parity:** `llama.cpp` (`q8_0`, `-fit on`), `Strata` (`int8`), and `seppia` (`kv=int8`) are matched at **8-bit KV, `262K` context**; `seppia` is also shown with `kv=seal2` (`512K`, scaling to `1,048,576` tokens on 24 GiB).
- **`vLLM 0.34.0` & `SGLang 1.0.0` on 24 GiB `Qwen4-35B-A3B`:** `N/A` — `vLLM` rejects the 2-shard Qwen4 GGUF (`ValueError`) and both require ≥32 GB VRAM for Safetensors (no 0-GiB host-RAM PLE n-gram offload).

<p align="center">
  <img src="docs/assets/fig_qwen4_3090_competitors.png" alt="Qwen4-35B-A3B RTX 3090 apples-to-apples decode and cold prefill comparison across seppia v0.5.0, Strata 0.2.27, and llama.cpp b12977" width="100%">
</p>

<p align="center">
  <img src="docs/assets/fig_qwen4_3090_drafters.png" alt="Qwen4-35B-A3B RTX 3090 drafter-tier comparison: Plain, Native MTP, and DFlash2" width="100%">
</p>

| Engine (RTX 3090 24 GiB, `vision=off`) | Mode | KV / Max Ctx | All Short+Code | `code` (HE) | `math` | `4K` Prefill | `224K` Prefill / Dec |
|---|---|---|---:|---:|---:|---:|---:|
| **`llama.cpp`** | Plain (`-fit on`) | `q8_0` / `262K` | 101.8 | 88.2 | 114.7 | 2,525 | 2,716 / 36.4 |
| **`seppia`** | Plain | `int8` / `262K` | **154.8** | **154.3** | **154.3** | **7,844** | **6,507 / 134.3** |
| **`seppia`** | Native MTP | `int8` / `262K` | 210.2 | 248.1 | 237.2 | 7,135 | 6,417 / 165.9 |
| **`Strata`** | Native MTP | `int8` / `262K` | 251.5 | 333.8 | 259.4 | 2,846 | 3,540 / 193.7 |
| **`seppia`** | **`DFlash2`** | **`int8` / `262K`** | **336.0** | **575.3** | **533.1** | **7,755** | **6,448 / 262.6** |
| **`seppia`** | **`DFlash2`** | **`seal2` / `1M`** | **345.5** | **584.7** | **536.3** | 7,262 | 5,886 / **271.1** |
| **`vLLM` / `SGLang`** | — | OOM on 24 GiB | N/A | N/A | N/A | N/A | N/A |

*`Strata --mtp off` retained suffix/n-gram speculation (`199.0` all / `268.4` code, above RTX 3090's ~160 tok/s single-token HBM floor), so true no-drafter Plain is marked `N/A` for Strata.*

<p align="center">
  <img src="docs/assets/fig_qwen4_4090_competitors.png" alt="Qwen4-35B-A3B RTX 4090 decode and cold prefill benchmark via benchmark/bench.py" width="100%">
</p>

*On RTX 4090 over HTTP (`vision=off`, `benchmark/bench.py`), `seppia` reaches **884.8 tok/s** `code` (`seal2`), **504.4 tok/s** all short+code (`int8`), **461.3 tok/s** decode at 224K depth, and **17,564 → 15,870 tok/s** cold prefill (`4K → 224K`).*

#### 12 GiB & 16 GiB Low-VRAM Support (`--vram-budget`)

<p align="center">
  <img src="docs/assets/fig_vram_lru_scaling.png" alt="seppia GPU Per-Expert LRU Cache scaling across 12 GiB, 16 GiB, and 24 GiB VRAM" width="100%">
</p>

`seppia` runs `Qwen4-35B-A3B UD-IQ4_XS` with **128K context** on 12 GiB and 16 GiB GPUs via an **on-device per-expert GPU LRU slot cache** (`src/kernels/moe/cache.cu`). All 256 experts per layer live in 2 MiB hugepage-backed pinned RAM (`5.4 s` load), while hot experts stay resident in a per-layer VRAM slot pool. LRU admission, eviction, slot remapping, and miss fills run 100% on the GPU inside the captured CUDA graph with zero CPU syncs, zero overhead on 24 GiB cards, and bit-exact logits (`18/18` top-1, `KL = 0.000e+00`, `cos = 1.000000`). Verified on RTX 3090 under real hardware VRAM caps via [`tools/vram_balloon.cu`](tools/vram_balloon.cu) (`ctx=131,072`, `kv=seal2`, `code`):

| Simulated VRAM (`vram_balloon`, RTX 3090) | Cached Slots / Layer | Cache Hit Rate | Peak VRAM | Plain Decode | Native MTP | `DFlash2` Decode |
|---|---:|---:|---:|---:|---:|---:|
| **16 GiB** (`--leave-mib 16384`) | 183–192 / 256 | 95.3%–97.6% | 15.2 GiB | 149.0 tok/s | — | **470.9 tok/s** |
| **12 GiB** (`--leave-mib 12288`) | 120–129 / 256 | 83.4%–90.5% | 11.2 GiB | 125.3 tok/s | **162.1 tok/s** | **280.9 tok/s** |

At 12 GiB with a 32K-token prompt (`ctx=131,072`), RTX 3090 sustains **3,355 tok/s** cold prefill and **224.2 tok/s** `DFlash2` decode in `11.3 GiB` VRAM. Because `seal2` uses only ~1.95 GiB for 1M tokens on Qwen4-35B-A3B, `--ctx` scales above 128K up to 512K–1M on 12–16 GiB GPUs (trading ~15 cached MoE slots/layer per extra GiB of KV).

```bash
# Auto-fits 12 GiB or 16 GiB GPUs with 128K context (or pass an explicit cap like --vram-budget 12gb)
./build/sm89/seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=seal2 --embed-host --vram-budget auto --ctx 131072 --port 8003
```

#### Higher-Precision Quant: `UD-Q4_K_XL` on One 24 GiB GPU

For coding and long-horizon reasoning where extra quant precision matters, [`Qwen4-35B-A3B UD-Q4_K_XL`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) takes 34 GiB across two shards (`Q4_K`/`Q5_K`/`Q6_K` experts and `Q8_0` attention/shared weights) and auto-fits on a single 24 GiB GPU with no `--vram-budget` flag. The on-device GPU LRU cache keeps 235–250 of 256 experts per layer in VRAM at a **99.9%** hit rate.

Apples-to-apples on RTX 4090 (`ctx=16,384`, `kv=int8`, `--embed-host`, `bench-v3`):

| Metric | `UD-IQ4_XS` Plain | `UD-Q4_K_XL` Plain | `UD-IQ4_XS` + `DFlash2` | `UD-Q4_K_XL` + `DFlash2` |
|---|---:|---:|---:|---:|
| Disk size (2 shards) | 29.8 GiB | 33.8 GiB | 29.8 GiB | 33.8 GiB |
| VRAM experts / layer | 256 / 256 (resident) | 250 / 256 (**99.9%** hit) | 256 / 256 (resident) | 243 / 256 (**99.9%** hit) |
| All short+code decode (21 prompts) | 229.7 tok/s | 165.6 tok/s (-28%) | 490.2 tok/s | 292.4 tok/s (-40%) |
| Code (`HumanEval`) decode | 230.2 tok/s | 175.8 tok/s (-24%) | 865.8 tok/s | **531.9 tok/s** (-39%) |
| 4K cold prefill (2,056 tok) | 19,231 tok/s | 9,205 tok/s (-52%) | 19,179 tok/s | 8,589 tok/s (-55%) |
| 4K decode@depth | 207.8 tok/s | 161.9 tok/s (-22%) | 624.5 tok/s | 245.2 tok/s (-61%) |
| TTFT median | 26.2 ms | 82.7 ms | 26.4 ms | 62.6 ms |

```bash
# Download UD-Q4_K_XL (34 GiB, 2 shards)
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-Q4_K_XL*" --local-dir ./Qwen4-35B-A3B/UD-Q4_K_XL

# Serve 262K context + DFlash2 + Vision on one 24 GiB GPU (235/256 cached slots/layer, 14 s ready)
./build/sm89/seppia serve ./Qwen4-35B-A3B/UD-Q4_K_XL/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --vision ./Qwen4-35B-A3B/mmproj-BF16.gguf \
  --quant kv=seal2,vision=int8 --embed-host --ctx 262144 --port 8003
```

#### Structured Outputs (`response_format`: `json_object` & `json_schema`)

`seppia serve` enforces OpenAI `response_format` (`json_object` and `json_schema`, including `enum`, `minItems`, `maxItems`, `additionalProperties`, `$ref`, `anyOf`, and `pattern`) **by default** via vendored [XGrammar](https://github.com/mlc-ai/xgrammar) and a zero-spill GPU logit bitmask kernel. Reasoning inside `<think>...</think>` stays unconstrained, grammar enforcement activates right after `</think>` (or immediately when thinking is disabled), and `DFlash2` / `Hybrid DSpark` speculative verification stays active (`553.9 tok/s` constrained vs `565.5 tok/s` unconstrained on RTX 4090). Pass `--structured-outputs off` (or `--no-structured-outputs`) to disable enforcement and fail loudly with HTTP `400`.

```bash
curl -s http://127.0.0.1:8003/v1/chat/completions   -H "Content-Type: application/json"   -d '{
    "model": "qwen4-35b-a3b",
    "temperature": 0.7,
    "messages": [{"role": "user", "content": "Classify this scene: astronaut on the moon."}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "facets",
        "strict": true,
        "schema": {
          "type": "object",
          "additionalProperties": false,
          "required": ["occasion"],
          "properties": {
            "occasion": {
              "type": "array",
              "minItems": 1,
              "maxItems": 3,
              "items": {"type": "string", "enum": ["party", "festival", "wedding", "birthday"]}
            }
          }
        }
      }
    }
  }'
```

#### Agent CLI: `warmup`, `suffix-build`, and `doctor`

```bash
# Inspect GPU, sidecars (DFlash2 / vision), KV disk cache, and local agent histories
./build/sm89/seppia doctor ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# Pre-warm and park the default OpenCode system+tools prefix on NVMe (0.97 s prefill -> 0.40 s Turn-1 TTFT)
./build/sm89/seppia warmup ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --preset opencode --kv-disk auto

# Build a scrubbed Tier-2 suffix drafting corpus from local OpenCode or Claude Code history
./build/sm89/seppia suffix-build ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --from opencode --from claude --since 90d -o ~/.cache/seppia/agent.suffix.bin --stats
```

### Inkling-2-Mini (`NVFP4 + MXFP8`, `kv=seal2,dense=int8`, `ctx=262,144`)

#### RTX 4090 (24 GiB)

| Mode | VRAM | Boot | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---:|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | 18.3 GiB | 6.3 s | 210.7 tok/s | 210.7 tok/s | 206.3 tok/s | 211.0 tok/s |
| `DSpark` (`--drafter hybrid`) | 18.7 GiB | 4.7 s | **252.2 tok/s** (1.87) | 304.7 tok/s (2.52) | 310.6 tok/s (2.47) | 352.9 tok/s (2.96) |
| `DFlash2` (`--drafter dflash2`) | 19.0 GiB | 4.5 s | 247.5 tok/s (3.12) | **361.8 tok/s** (4.69) | **328.5 tok/s** (4.12) | **430.5 tok/s** (5.37) |

#### RTX 3090 (24 GiB, 300 W)

| Mode | VRAM | Boot | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---:|---:|---:|---:|---:|---:|
| Plain (`--drafter none`) | 18.6 GiB | 17.1 s | 162.7 tok/s | 161.1 tok/s | 159.2 tok/s | 159.5 tok/s |
| `DSpark` (`--drafter hybrid`) | 18.7 GiB | 8.5 s | **201.3 tok/s** (1.90) | **239.0 tok/s** (2.48) | **241.0 tok/s** (2.50) | **274.0 tok/s** (3.01) |

On RTX 4090, `seal2` with Hybrid `DSpark` and `int8` vision holds 1,048,576 tokens in `22.4 GiB` VRAM and decodes at `108.5 tok/s` at 802K depth. Plain `seal2` reaches 1,400,000 tokens in `23.4 GiB` VRAM; see [docs/sealkv.md](docs/sealkv.md) for full depth curves.

---

## Build

```bash
cmake --preset dev && cmake --build --preset dev -j    # multi-arch sm_86 + sm_89 + sm_120 -> ./build/dev/seppia
cmake --workflow --preset cpu-tests                    # CPU unit tests, no GPU needed
```

Every `sm_86` and `sm_89` kernel is verified at zero register spills (`STACK:0 LOCAL:0`) via `cuobjdump`.

CLI subcommands: `seppia serve`, `seppia bench`, `seppia validate`, `seppia warmup`, `seppia suffix-build`, and `seppia doctor`. Run `seppia <cmd> --help` for quantization, KV parking, NVMe spill, and vision streaming flags.

Docs: [Architecture Design](DESIGN.md) · [Module Map](docs/MODULES.md) · [SealKV Benchmarks](docs/sealkv.md) · [Roofline Ceilings](docs/ceilings.md) · [Perf Engineering](docs/PERF_ENGINEERING.md) · [Coding Style](docs/CODING_STYLE.md)

---

## References & Credits

### Models & Checkpoints

| Work | Link | Role in `seppia` |
|---|---|---|
| Qwen4-35B-A3B | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Target hybrid MoE + PLE + QSA architecture |
| Unsloth GGUF | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | Quantized `UD-IQ4_XS` weights and host-mapped PLE shard |
| RadixArk DFlash2 | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Pretrained block-diffusion speculative drafter for Qwen4 |
| Inkling-2-Mini | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Target looped MoE + multimodal ViT architecture |
| Inkling-2-Mini DFlash2 | [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) | Block-diffusion drafter and published 1x H200 SGLang reference |
| Qwen4 Uncensored Quants | [dealignai GGUF](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) · [NVFP4](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4) | Community calibrated uncensored Qwen4-35B-A3B checkpoints |
| tela | [sfumato-ai/tela](https://github.com/sfumato-ai/tela) | Sibling bare-metal C++20/CUDA engine for MiniMax-H3 |

### Attention & KV Compression

| Work | Link | Role in `seppia` |
|---|---|---|
| SealKV | [arXiv:2612.02036](https://arxiv.org/abs/2612.02036) | CPTC `L=10` trellis-coded 2–4 bit KV compression enabling 1M context |
| TurboQuant | [arXiv:2504.19874](https://arxiv.org/abs/2504.19874) | Hadamard-rotated 3-bit and 4-bit KV cache formats |
| FlashAttention-2 | [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) | Online-softmax tiled attention for prefill and verification |
| FlashAttention-3 | [arXiv:2407.08608](https://arxiv.org/abs/2407.08608) | Asynchronous warp-specialized FP8/Hopper+ attention design |
| FlashDecoding | [Stanford CRFM](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) | Split-K long-context decode parallelization across SMs |
| Gated DeltaNet | [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) | Linear-attention recurrence design in hybrid attention layers |
| Hyper-Connections | [arXiv:2409.19606](https://arxiv.org/abs/2409.19606) | Multi-stream residual routing in modern transformer blocks |
| Native Sparse Attention | [arXiv:2502.11089](https://arxiv.org/abs/2502.11089) | Hardware-aligned block-sparse long-context attention design |

### Speculative Decoding

| Work | Link | Role in `seppia` |
|---|---|---|
| DFlash & DFlash2 | [arXiv:2602.06036](https://arxiv.org/abs/2602.06036) · [z-lab/dflash](https://github.com/z-lab/dflash) | Parallel block-diffusion speculative drafter |
| DSpark | [arXiv:2607.05147](https://arxiv.org/abs/2607.05147) | Native lightweight drafter for Inkling-2-Mini |
| SuffixDecoding | [arXiv:2411.04975](https://arxiv.org/abs/2411.04975) | Model-free suffix-tree drafting and hybrid speculation |
| Speculative Decoding | [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) | Exact rejection-sampling verification (Leviathan et al.) |
| EAGLE-3 | [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) | Multi-layer feature fusion for speculative draft heads |
| SpecForge | [sgl-project/SpecForge](https://github.com/sgl-project/SpecForge) · [PR #983](https://github.com/sgl-project/SpecForge/pull/983) | Open drafter training ecosystem and Qwen4 DFlash2 `next_attn_mix` tap spec |
| Multi-Token Prediction | [arXiv:2404.19737](https://arxiv.org/abs/2404.19737) | Multi-token prediction foundation behind Qwen4 native `blk.40` MTP |

### MoE, Quantization & GPU Systems

| Work | Link | Role in `seppia` |
|---|---|---|
| SGLang | [sgl-project/sglang](https://github.com/sgl-project/sglang) · [arXiv:2312.07104](https://arxiv.org/abs/2312.07104) | Serving baseline and RadixAttention prefix-caching reference |
| llama.cpp | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF v3 container spec, K/IQ quantization layouts, Jinja runtime |
| ik_llama.cpp | [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | Low-bit GGUF quantization formats and consumer-GPU MoE ideas |
| Strata | [Niko1221/Strata](https://github.com/Niko1221/Strata) · [PR #7774](https://github.com/Niko1221/Strata/pull/7774) | Consumer-GPU Qwen4 kernel optimizations and host-RAM streaming inspiration |
| NVIDIA HyperFlare | [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) | Adaptive speculation width (`PrefixEstimate`), Tensor-Core QSA/GDN prefill, and Blackwell kernel patterns |
| DeepSeek-V3 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | Fine-grained MoE routing and native MTP architecture reference |
| GPTQ | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | 4-bit weight quantization format supported natively in `seppia` |
| CUTLASS | [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) | Tensor Core MMA layouts, swizzling, and warp-specialized patterns |
| FlashInfer | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) · [arXiv:2501.01005](https://arxiv.org/abs/2501.01005) | Split-K attention scheduling and writethrough merge patterns |
| Marlin | [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) · [arXiv:2408.11743](https://arxiv.org/abs/2408.11743) | Register-level INT4/FP4 weight unpacking into Tensor Core fragments |
| Stream-K | [arXiv:2301.03598](https://arxiv.org/abs/2301.03598) | Work-centric persistent GEMM scheduling across SMs |
| OCP Microscaling (MX) | [OCP MX v1.0 Spec](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | Block-scaled MXFP8 and FP4 tensor formats |
| vLLM | [vllm-project/vllm](https://github.com/vllm-project/vllm) · [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | Paged KV management and serving systems reference |

### Benchmarks & Libraries

| Work | Link | Role in `seppia` |
|---|---|---|
| llm-serving-bench | [Francesco/llm-serving-bench](https://huggingface.co/datasets/Francesco/llm-serving-bench) | Reproducible `v3.3` multi-domain throughput benchmark suite |
| HumanEval | [arXiv:2107.03374](https://arxiv.org/abs/2107.03374) | Code generation prompts in the `code` suite |
| MATH & MATH-500 | [arXiv:2103.03874](https://arxiv.org/abs/2103.03874) · [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | Math reasoning benchmark suite |
| MT-Bench | [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) | Multi-turn chat prompts in the `mt_bench` suite |
| Vendored C/C++ | [stb_image](https://github.com/nothings/stb) · [cpp-httplib](https://github.com/yhirose/cpp-httplib) · [nlohmann/json](https://github.com/nlohmann/json) · [spdlog](https://github.com/gabime/spdlog) · [utf8proc](https://github.com/JuliaStrings/utf8proc) · [libwebp](https://github.com/webmproject/libwebp) · [XGrammar](https://github.com/mlc-ai/xgrammar) | Zero-external-dependency HTTP, JSON, logging, UTF-8, image decoding, and structured outputs |

Built by Sfumato AI at [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia).

## Qwen4 parallel profile

The default `serve` profile remains single-stream and supports the existing long-context/speculative configuration. On one GPU, select either the agentic profile or the parallel text-only profile. Model weights and PLE mappings are shared across slots; each slot owns its SealKV, QSA, GDN and PLE history.

```bash
seppia serve /path/to/Qwen4-GGUF --serve-mode parallel --parallel-slots 8 \
  --ctx 32768 --quant kv=seal2 --drafter none --embed-host on \
  --no-vision --moe-host-mb off --temperature 0 --no-thinking
```

`--parallel-slots` accepts 1–8. The runtime reports the admitted capacity in `/health` and `/props`, and may reduce capacity to retain VRAM headroom rather than offload experts. `/v1/stats` exposes cumulative batch decode rows, decode time, prefill tokens and peak batch width. Each slot's context includes both prompt and output. Parallel mode currently does not support speculative drafters or vision. The agentic profile is unchanged: `--serve-mode agentic --ctx 524288 --quant kv=seal2 --drafter hybrid`.

Measure scaling and slot isolation on an idle parallel server with `python3 scripts/benchmark_parallel.py --url http://127.0.0.1:8003 --out /tmp/parallel.json`.
