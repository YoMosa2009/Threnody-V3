<div align="center">
  <img src="docs/threnody_banner.svg" alt="Threnody 3.0 — Axiom Inference" width="100%">
</div>

<br>

<div align="center">

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-ffb000?style=for-the-badge)](https://huggingface.co/MalxTech/Threnody-9B-V3-GGUF)
[![License](https://img.shields.io/badge/license-Apache--2.0-4c78ff?style=for-the-badge)](LICENSE)
[![Base](https://img.shields.io/badge/base-Qwen3.5--9B-ef7d4d?style=for-the-badge)](https://huggingface.co/Qwen/Qwen3.5-9B)
[![GGUF](https://img.shields.io/badge/format-GGUF-5e6ad2?style=for-the-badge)](https://huggingface.co/MalxTech/Threnody-9B-V3-GGUF)

</div>

> *threnody* — a song of lamentation for the dead. An elegy for every bug it meets.

**Threnody 3.0** (`Threnody-9B V3`) is an **experimental agentic-coding fine-tune of `Qwen/Qwen3.5-9B`** by **Axiom Inference**. It is trained for multi-turn coding and tool calling across 8 harness schemas (6 used in training, 2 held out), plus biology/chemistry reasoning. It was trained with supervised fine-tuning using LoRA; the adapter was merged at strength 0.75.

- **Developer / Creator**: **Axiom Inference**
- **Base Architecture**: `Qwen/Qwen3.5-9B`
- **License**: Apache-2.0
- **Hugging Face**: [MalxTech/Threnody-9B-V3-GGUF](https://huggingface.co/MalxTech/Threnody-9B-V3-GGUF)
- **Abliteration**: Layers 12–28 directional refusal orthogonalization (Arditi et al., 2024)

> [!WARNING]
> **All benchmarks are author-reported and have not been independently reproduced.** Published records also contain unresolved discrepancies; see [the detailed evaluation limitations and discrepancy notes](docs/KNOWN_DISCREPANCIES.md).

---

## Benchmark Scorecard

### V3 vs. V2 vs. Base

![Threnody 3.0 vs V2 vs Base](docs/benchmark_scorecard.svg)

*Q8_0 GGUF builds · pinned chat template · temperature 0 · non-thinking mode only*

Conditions per `pipeline/run_v3.sh`: differences are in **percentage points (pp)**, computed from pass counts.

| Benchmark Suite | Qwen3.5-9B Base | Threnody-9B V2 (`s0.3`) | **Threnody 3.0 (`s0.75`)** | V3 vs. Base |
|---|---|---|---|---|
| **AgentLoop Held-Out (`opencode`, 14)** ¹ | 12/14 (85.7%) | 10/14 (71.4%) | **13/14 (92.9%)** | **+7.1 pp** (+1 task); V3 `max_repeat = 1` |
| **MMLU-Pro biology + chemistry, 400-question subset** ² | 76.0% | 76.5% | **78.5%** | **+2.5 pp** |
| ↳ Biology | 86.5% | not in current record ³ | **86.5%** | 0.0 pp |
| ↳ Chemistry | 69.4% | not in current record ³ | **73.5%** | **+4.1 pp** |
| **OmniAgent-Bench (weighted, 16)** | 92.7% (15/16) | 92.7% (15/16) | **84.6% (13/16)** | **−8.1 pp** |
| **AgentLoop In-Harness (14)** | 11/14 (78.6%) | 11/14 (78.6%) | **10/14 (71.4%)** | **−7.1 pp** (−1 task); V3 `max_repeat = 1` ⁴ |
| **AgentLoop-Hard (30 held-out)** | 19/30 (63.3%) | N/A | **17/30 (56.7%)** | **−6.7 pp** (−2 tasks); V3 `max_repeat = 2` |

¹ The `opencode` suite also feeds the score used to choose the checkpoint and the release candidate, so it is not a clean held-out estimate.

² A fixed random sample of MMLU-Pro biology + chemistry test questions. This is **not** an overall MMLU-Pro score.

³ The current record gives V2 subset scores only for a different test (BioChem-Hard: biology 44.5%, chemistry 14.1%). Comparing those with V3's MMLU-Pro subsets would mix two tests.

Summary metrics: [`results/v3_final.json`](results/v3_final.json). The published gate-passing records do not match the criteria in current `pipeline/gates.py`; details are in the [discrepancy notes](docs/KNOWN_DISCREPANCIES.md#4-gate-records-vs-gate-code).

<details>
<summary><strong>Additional benchmark visualizations</strong></summary>

![V3 benchmark chart](docs/bench_v3.svg)

![V2 benchmark chart](docs/bench_v2.svg)

</details>

---

## The 6 Pillars of V3

1. **Reasoning traces kept in training data**: interleaved `<think>` scratchpads are kept in about 75% of trajectories. No thinking-mode V3 benchmark results are published.
2. **Anti-loop training-data filter**: `build_v3.py` drops any training trajectory with `max_repeat >= 2` (an identical action repeated back-to-back). Measured on the released model, as the longest run of identical consecutive actions across all tasks in a suite: **1** on `opencode` held-out, **1** on AgentLoop In-Harness (GitHub record; the HF card says 27), **2** on AgentLoop-Hard.
3. **Multi-curriculum mix: 35M-token target, 2.9M tokens reported**: `run_v3.sh` sets a **35M-token target** (`--total_tokens 35e6`). The run reported **2,895,493 tokens across 662 trajectories** (`results/v3_training_report.json`). Planned shares:
   - 35% multi-schema agent traces (8 tool schemas)
   - 20% verified algorithmic coding (`code_verified.jsonl`)
   - 20% Open-SWE-Traces
   - 15% BioChem reasoning (`sci_v2.jsonl`)
   - 10% cybersecurity & tool schema (`regen.jsonl` + identity)

   The training report labels these shares differently (35% Open-SWE-Traces, 20% `swe_traces`). See [discrepancies §3.2](docs/KNOWN_DISCREPANCIES.md#32-data-mix-percentages-disagree).
4. **Supervised fine-tuning using LoRA**: `pipeline/train_sft.py` trains LoRA adapters (rank 64, alpha 32 by default) on the decoder linear layers. It uses chunked cross-entropy and assistant-only loss on an A100-80GB. The adapter was merged at strength 0.75 (`merge.py`), so the merged weights carry 75% of the trained update. The training report's batch size and other settings disagree with the trainer code; the settings that actually ran are **unverified** ([§3.3](docs/KNOWN_DISCREPANCIES.md#33-hyperparameters-report-vs-trainer-code-vs-launch-script)).
5. **Directional refusal orthogonalization**: Arditi et al. abliteration on layers 12–28 after merging, aimed at removing false refusals on legitimate CLI and security tooling. No quantitative refusal or safety evaluation is published.
6. **Separate vision projector**: the multimodal projector (`mmproj-F16`) ships at F16 next to the text GGUF ladder. No vision evaluation is published.

---

## Download & Quant Ladder

**Hugging Face:** [MalxTech/Threnody-9B-V3-GGUF](https://huggingface.co/MalxTech/Threnody-9B-V3-GGUF)

Each quant was compared with the BF16 GGUF of the same model over 40 × 4096-token chunks of `val.jsonl`, the same text used for imatrix calibration (`results/v3_quant_report.json`). "Same top token" is the percentage of positions where the quant's most likely token matches BF16's. **These metrics measure token-distribution agreement only. No coding or agent benchmark was run per quant, so they do not show equal task performance.**

| Binary File | Disk Size | Same Top Token vs. BF16 | Median KLD | Notes |
|---|---|---|---|---|
| `Threnody-9B-V3-Q8_0.gguf` | 8.87 GB | 97.756% | 0.000088 | Build used for the published benchmarks |
| `Threnody-9B-V3-Q6_K.gguf` | 6.85 GB | 96.664% | 0.000246 | |
| `Threnody-9B-V3-Q5_K_M.gguf` | 6.02 GB | 96.127% | 0.000426 | |
| `Threnody-9B-V3-Q4_K_M.gguf` | 5.24 GB | 94.058% | 0.001219 | |
| `Threnody-9B-V3-IQ4_XS.gguf` | 4.84 GB | 93.161% | 0.001749 | |
| `Threnody-9B-V3-IQ3_M.gguf` | 4.20 GB | 89.615% | 0.007465 | Top token differs from BF16 at ~10.4% of positions |
| `mmproj-Threnody-9B-V3-F16.gguf` | 0.92 GB | N/A (F16) | N/A | Vision projector |

---

## Ollama Usage

### Text-Only Agentic Model

Save as `Modelfile`:

```dockerfile
FROM ./Threnody-9B-V3-Q4_K_M.gguf

TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ range .Messages }}{{ if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ .Content }}<|im_end|>
{{ end }}{{ end }}<|im_start|>assistant
"""

PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0.6
PARAMETER top_p 0.95
```

Build and launch:

```bash
ollama create threnody-v3 -f Modelfile
ollama run threnody-v3
```

### Multimodal Vision Model

Save as `Modelfile.vision`:

```dockerfile
FROM ./Threnody-9B-V3-Q4_K_M.gguf
ADAPTER ./mmproj-Threnody-9B-V3-F16.gguf

TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ range .Messages }}{{ if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ .Content }}<|im_end|>
{{ end }}{{ end }}<|im_start|>assistant
"""

PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0.6
PARAMETER top_p 0.95
```

---

## llama.cpp

### Local Server

```bash
llama-server -m Threnody-9B-V3-Q4_K_M.gguf -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0 --jinja
```

### With Multimodal Vision Projector

```bash
llama-server -m Threnody-9B-V3-Q4_K_M.gguf --mmproj mmproj-Threnody-9B-V3-F16.gguf -ngl 99 -c 32768 -fa on --jinja
```

---

## Repository Map

| Path | Purpose |
|---|---|
| [`docs/`](docs/) | Plans, postmortems, model card, benchmark visuals, progress, status, and [evaluation discrepancy notes](docs/KNOWN_DISCREPANCIES.md) |
| [`eval/`](eval/) | AgentLoop harness, biochemistry evaluation and red-team harness |
| [`notebooks/`](notebooks/) | Colab execution runbook |
| [`pipeline/`](pipeline/) | Data generation, training, merging, abliteration, gating and export |
| [`reports/`](reports/) | Research and implementation reports |
| [`results/`](results/) | Benchmark, gate, training, quant and red-team result records |

## License

Apache-2.0
