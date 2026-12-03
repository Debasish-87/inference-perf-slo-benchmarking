# Inference Performance & SLO Benchmarking (vLLM, 2× Tesla T4)

[![vLLM](https://img.shields.io/badge/vLLM-0.30.0-blue)](https://github.com/vllm-project/vllm)
[![Model](https://img.shields.io/badge/model-Qwen2.5--1.5B--Instruct-orange)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![GPU](https://img.shields.io/badge/GPU-2x%20Tesla%20T4-76B900)](#hardware)
[![Status](https://img.shields.io/badge/status-benchmark%20complete-brightgreen)](#3-results)

An SRE-oriented study of LLM serving with **vLLM**: how parallelism strategy, concurrency limit and request rate affect **latency SLOs, goodput, capacity and cost**.

**Questions this project answers**

* Which configuration meets the latency SLO, and up to what tested load?
* What causes TTFT to degrade, and which setting fixes it?
* What does a second GPU buy in goodput and cost per token?

**Key results** (tested up to 3 req/s, 50 prompts per run; see [Limitations](#10-limitations))

* Tensor parallelism delivered **~1.9× SLO-compliant goodput** vs. 1 GPU (~1091 vs. ~566 tok/s), at ~4% higher cost per output token.
* At identical settings (`max-num-seqs=64`, 3 req/s), tensor parallelism gave **1.5× output throughput** and **42% lower p99 TPOT** than 1 GPU.
* A low concurrency limit (`max-num-seqs=16`) pushed p99 TTFT to **37–68 s** at 3 req/s. At 64 it stayed under **150 ms**.

---

## Table of Contents

1. [Overview](#1-overview)
2. [SLIs and SLOs](#2-slis-and-slos)
3. [Results](#3-results)
4. [Bottleneck Analysis](#4-bottleneck-analysis)
5. [Capacity Planning and Cost](#5-capacity-planning-and-cost)
6. [Operating Guidance](#6-operating-guidance)
7. [Experiment Setup](#7-experiment-setup)
8. [Reproducing the Benchmark](#8-reproducing-the-benchmark)
9. [Project Structure](#9-project-structure)
10. [Limitations](#10-limitations)
11. [Roadmap](#11-roadmap)

---

## 1. Overview

Three serving configurations are compared while sweeping `max-num-seqs` and request rate.

| Config name | Tensor parallel size | Pipeline parallel size | GPUs used |
|---|---|---|---|
| `baseline_1gpu` | 1 | 1 | `[0]` |
| `tensor_parallel_2gpu` | 2 | 1 | `[0, 1]` |
| `pipeline_parallel_2gpu` | 1 | 2 | `[0, 1]` |

* **Tensor parallelism** splits each layer's weights across GPUs, so both GPUs compute every request. It can reduce per-token latency but adds inter-GPU communication.
* **Pipeline parallelism** splits the model's layers across GPUs, so different batches can occupy different stages. It can raise throughput but may leave pipeline bubbles.
* **Single-GPU baseline** has no parallelism overhead but is limited to one GPU's compute and memory.

---

## 2. SLIs and SLOs

| SLI | Meaning | SLO |
|---|---|---|
| TTFT (Time To First Token) | How long a user waits before output starts | < 2000 ms |
| TPOT (Time Per Output Token) | How fast output streams after it starts | < 50 ms |
| Failed requests | Reliability under load | Tracked (0 observed) |
| Goodput | SLO-compliant output tokens/s (computation in the analysis notebook) | Maximize |

Supporting signals: request and output token throughput, mean queue time, cold-start time, and per-GPU utilization and memory.

---

## 3. Results

### Same settings, three configurations (`max-num-seqs=64`, 3 req/s)

| Config | Output tok/s | p99 TTFT (ms) | p99 TPOT (ms) | TPOT SLO |
|---|---|---|---|---|
| `baseline_1gpu` | 727 | 146 | 53.6 | Fail |
| `pipeline_parallel_2gpu` | 906 | 96 | 39.9 | Pass |
| `tensor_parallel_2gpu` | 1091 | 113 | 30.9 | Pass |

Tensor parallelism has the highest throughput and lowest p99 TPOT. Pipeline parallelism has the lowest p99 TTFT in this comparison.

### Full summary at 3 req/s (averaged over timed repetitions, warm-up excluded)

| Config | max-num-seqs | Output tok/s | p99 TTFT (ms) | p99 TPOT (ms) |
|---|---|---|---|---|
| baseline_1gpu | 16 | 478 | 67,916 | 29.3 |
| baseline_1gpu | 64 | 727 | 146 | 53.6 |
| baseline_1gpu | 160 | 727 | 147 | 53.6 |
| pipeline_parallel_2gpu | 16 | 507 | 59,389 | 26.0 |
| pipeline_parallel_2gpu | 64 | 906 | 96 | 39.9 |
| pipeline_parallel_2gpu | 160 | 906 | 94 | 39.8 |
| tensor_parallel_2gpu | 16 | 749 | 37,077 | 18.7 |
| tensor_parallel_2gpu | 64 | 1091 | 113 | 30.9 |
| tensor_parallel_2gpu | 160 | 1091 | 111 | 30.9 |

No requests failed (`failed = 0` across all 81 timed and warm-up runs).

### Throughput vs. request rate

| Baseline (1 GPU) | Tensor Parallel (2 GPU) | Pipeline Parallel (2 GPU) |
|---|---|---|
| ![Throughput baseline](benchmark-results/plots/throughput-vs-request-rate-baseline_1gpu.png) | ![Throughput tensor parallel](benchmark-results/plots/throughput-vs-request-rate-tensor_parallel_2gpu.png) | ![Throughput pipeline parallel](benchmark-results/plots/throughput-vs-request-rate-pipeline_parallel_2gpu.png) |

### p99 TTFT vs. request rate

| Baseline (1 GPU) | Tensor Parallel (2 GPU) | Pipeline Parallel (2 GPU) |
|---|---|---|
| ![p99 TTFT baseline](benchmark-results/plots/p99-ttft-vs-request-rate-baseline_1gpu.png) | ![p99 TTFT tensor parallel](benchmark-results/plots/p99-ttft-vs-request-rate-tensor_parallel_2gpu.png) | ![p99 TTFT pipeline parallel](benchmark-results/plots/p99-ttft-vs-request-rate-pipeline_parallel_2gpu.png) |

### p99 TPOT vs. request rate

| Baseline (1 GPU) | Tensor Parallel (2 GPU) | Pipeline Parallel (2 GPU) |
|---|---|---|
| ![p99 TPOT baseline](benchmark-results/plots/p99-tpot-vs-request-rate-baseline_1gpu.png) | ![p99 TPOT tensor parallel](benchmark-results/plots/p99-tpot-vs-request-rate-tensor_parallel_2gpu.png) | ![p99 TPOT pipeline parallel](benchmark-results/plots/p99-tpot-vs-request-rate-pipeline_parallel_2gpu.png) |

Raw results are in [`benchmark-results/results/raw/`](benchmark-results/results/raw/), aggregated into [`benchmark-summary.csv`](benchmark-results/results/raw/benchmark-summary.csv), with per-run metadata in [`run-metadata.jsonl`](benchmark-results/results/raw/run-metadata.jsonl). Server logs and GPU-utilization CSVs are in [`benchmark-results/logs/`](benchmark-results/logs/).

---

## 4. Bottleneck Analysis

**TTFT degradation from a low concurrency limit**

| | |
|---|---|
| **Symptom** | p99 TTFT of 37–68 s at 3 req/s with `max-num-seqs=16`; TTFT SLO failed |
| **Diagnosis** | Requests wait for a free sequence slot (admission queueing) |
| **Change** | Raise `max-num-seqs` to 64 |
| **Outcome** | p99 TTFT under 150 ms in all three configurations |
| **Trade-off** | p99 TPOT rises because more sequences share each step. On 1 GPU it reaches 53.6 ms and breaches the 50 ms SLO |

Going from 64 to 160 changed little. Each run sends only 50 prompts, so neither limit can be reached.

---

## 5. Capacity Planning and Cost

| Config | Highest tested rate meeting SLO | Goodput (tok/s) | Cost per 1M output tokens |
|---|---|---|---|
| `baseline_1gpu` | 1 req/s | ~566 | ~$0.258 |
| `pipeline_parallel_2gpu` | 3 req/s (test maximum) | ~906 | See cost chart |
| `tensor_parallel_2gpu` | 3 req/s (test maximum) | ~1091 | ~$0.268 |

These figures apply to `max-num-seqs ≥ 64`. At 16, every configuration failed the SLO at every request rate (goodput = 0). GPU cost inputs are in `configs/baseline.yaml`.

| SLO pass and goodput per run | Max sustainable QPS per config | Cost per 1M output tokens |
|---|---|---|
| ![SLO pass and goodput table](benchmark-results/slo-goodput-table.png) | ![Max sustainable QPS](benchmark-results/max-sustainable-qps.png) | ![Cost analysis](benchmark-results/cost-analysis.png) |

---

## 6. Operating Guidance

Derived from this benchmark and valid only for this model, hardware and workload shape.

| If you see | Likely cause | Action |
|---|---|---|
| TTFT in seconds while TPOT stays low | Concurrency limit too low | Raise `max-num-seqs` (16 → 64) |
| TPOT above 50 ms on 1 GPU | Load beyond single-GPU capacity | Keep to about 1 req/s, or move to 2-GPU tensor parallelism |
| Need more throughput headroom | 1-GPU capacity limit | Prefer tensor parallelism (best goodput of the three) |

---

## 7. Experiment Setup

### Model

`Qwen/Qwen2.5-1.5B-Instruct`

### Hardware

2× Tesla T4 (Kaggle GPU environment)

### vLLM

```text
Version:                0.30.0
Max Model Length:       2000
GPU Memory Utilization: 0.85
```

### Sweep

```text
max-num-seqs:  16, 64, 160
request-rate:  1, 2, 3   (requests/second)
```

### Fixed workload

```text
Dataset:            random
Input length:       430 tokens
Output length:      1000 tokens
Number of prompts:  50
Repetitions:        2
Warm-up:            enabled
```

`benchmark_prompt.txt` is kept for token-count inspection only. It is **not** the request dataset used by `vllm bench serve`.

### Method

For each configuration × `max-num-seqs` × request rate:

1. Start a fresh vLLM server
2. Wait for initialization (cold start)
3. Run a warm-up pass at the target rate
4. Run two timed repetitions
5. Save raw results and the GPU-utilization log
6. Stop the server

Only parallelism configuration, `max-num-seqs` and request rate vary between runs.

---

## 8. Reproducing the Benchmark

Start a server with a configuration and `max-num-seqs` value:

```bash
./scripts/start_server.sh tensor_parallel_2gpu 64
```

Run the workload against it at a given request rate:

```bash
./scripts/run_benchmark.sh tensor_parallel_2gpu 64 2
```

Inspect the reference prompt's token count:

```bash
python scripts/count_prompt_tokens.py
```

The end-to-end workflow (GPU check, server startup, health check, benchmark, metric extraction, plots, analysis) is in `notebooks/llm-inference-benchmark.ipynb`.

| File | Purpose |
|---|---|
| `configs/baseline.yaml` | Model, hardware, vLLM version, parallelism configs, sweep values, repetitions, SLO thresholds and GPU cost inputs |
| `workloads/workload.yaml` | Workload definition: request count, rates, token lengths, repetitions, warm-up |

---

## 9. Project Structure

```text
inference-performance/
├── benchmark-results/
│   ├── checkpoint.json
│   ├── slo-goodput-table.png
│   ├── max-sustainable-qps.png
│   ├── cost-analysis.png
│   ├── logs/
│   │   ├── vllm-<config>-seqs<N>.log
│   │   └── gpu-util-<config>-seqs<N>.csv
│   ├── plots/
│   └── results/raw/
│       ├── benchmark-summary.csv
│       ├── run-metadata.jsonl
│       └── <config>-max-num-seqs-<N>-rate-<R>-run-{warmup,1,2}.json
├── configs/baseline.yaml
├── notebooks/llm-inference-benchmark.ipynb
├── scripts/
│   ├── count_prompt_tokens.py
│   ├── run_benchmark.sh
│   └── start_server.sh
├── workloads/
│   ├── prompts/benchmark_prompt.txt
│   └── workload.yaml
├── .gitattributes
├── .gitignore
└── README.md
```

---

## 10. Limitations

* **Small sample:** 50 prompts per run, so p99 is close to the slowest single request.
* **Short runs:** throughput includes ramp-up and drain, and does not show long-duration steady-state behavior.
* **Load ceiling not found:** the maximum rate tested was 3 req/s, which both 2-GPU configurations still passed.
* **Concurrency range:** limits of 64 and 160 cannot be told apart with 50 prompts.
* **Synthetic workload:** random dataset with fixed input and output lengths.
* **Scope:** single-node load testing. Live monitoring, alerting and failure testing are not implemented yet.
