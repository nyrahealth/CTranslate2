# CrisperWhisper HIP optimizations: RX 5700 XT

**Only tested on an AMD Radeon RX 5700 XT (8 GB, `gfx1010`).** Neither speed nor
output compatibility is qualified on other AMD GPUs, NVIDIA GPUs, other models,
compute precisions or concurrent/multi-replica workloads. These are opt-in local
optimizations, not a general ROCm performance promise or an official release.

## What changed from the upstream fork

- **Cold pageable uploads:** use `hipMemcpyWithStream` for HIP host-to-device
  copies. This fixes the observed first-use data corruption instead of hiding it
  with warmup, relaxed numerical tolerances, or a global synchronization.
- **Layer-owned dense layouts:** optionally retain FP16 transposed weights and
  use the public FP32-accumulating rocBLAS GEMV API for eligible single-token
  projections. Ownership, stream and device follow the native CT2 worker/layer.
- **Query/key attention GEMV:** an independent opt-in for measured Medium
  single-query self/cross-attention layouts. Value GEMM remains the default.
- **Experimental value GEMV:** a separate opt-in restores the faster cross-value
  product for users who accept changes to token choices and alignment.
- **Experimental softmax row policy:** a separate opt-in changes launch geometry,
  not the formula or stored dtype. Floating-point reduction order still changes.
- **Copy-only Concat:** eligible HIP FP16 two-input appends use one copy dispatch
  instead of two, with generic fallbacks. Automatic; no flag or persistent buffer.

There is no speculative decoding, draft model, new quantization, altered Top-1
rule, timestamp offset correction, or private rocBLAS solution-index dependency.
The upstream Python ABI and distribution version are unchanged: identify builds
by Git revision and shared-library SHA256, not package version alone.

## Flags and profiles

Set these **before importing CTranslate2 / starting the process**. They are not
hot toggles. All four default to **off**; CUDA and non-gfx1010 HIP devices ignore
them. The three GEMV flags require FP32 accumulation; softmax always uses its
existing FP32 reduction. Preserve the model's FP16 storage:

```sh
export CT2_CUDA_TRUE_FP16_GEMM=0
```

| Flag | Eligible operation | Tradeoff |
| --- | --- | --- |
| `CT2_HIP_CACHE_DENSE_WEIGHTS` | Single-token FP16 dense projection | About **773 MiB extra layouts per Medium replica**, plus first-use work; kernel selection can affect numerical results |
| `CT2_HIP_ATTENTION_GEMV` | Self QK lengths 1–448 and cross QK length 1500; 16 heads × 64 | Conservative candidate: exact dense-only production-reference outputs on six bounded recordings, not a universal guarantee |
| `CT2_HIP_ATTENTION_VALUE_GEMV` | Single-query cross value, length 1500; 16 heads × 64 | **Experimental: can change wording and word timestamps**, independently of QK flag |
| `CT2_HIP_SOFTMAX_ROW_POLICY` | Ordinary FP16 softmax, widths 1024–2048 | **Experimental: can change wording and word timestamps**; 64 threads for >=1024 rows, 256 for >=64, otherwise 512 |

Shape/stride/scalar guards retain GEMM for unsupported attention calls; true FP16
GEMM accumulation also bypasses GEMV. Softmax preserves log-softmax, other dtypes
and other widths. These flags do not add model copies beyond the dense cache.
The automatic Concat path is HIP-only but is not restricted to gfx1010; its
performance has likewise **only been tested on the RX 5700 XT**.

**Conservative comparison profile:**

```sh
export CT2_HIP_CACHE_DENSE_WEIGHTS=1
export CT2_HIP_ATTENTION_GEMV=1
export CT2_HIP_ATTENTION_VALUE_GEMV=0
export CT2_HIP_SOFTMAX_ROW_POLICY=0
```

**Personal text-only production profile (explicit experimental opt-in):**

```sh
export CT2_HIP_CACHE_DENSE_WEIGHTS=1
export CT2_HIP_ATTENTION_GEMV=1
export CT2_HIP_ATTENTION_VALUE_GEMV=1
export CT2_HIP_SOFTMAX_ROW_POLICY=1
```

This is a workload-specific choice, **not a recommended upstream default**.
Text-only output does not eliminate the risk of changed words. All benchmarks
below retained word-timestamp computation for comparison; these flags do not
turn it off. No extra persistent allocation comes from the two experimental
flags. Do not install stock `ctranslate2` over the CrisperWhisper fork.

## Individual and combined measurements

Native code revision: `cf4873a8e2870d2635d923da10557f8f6a28726f`.
Measured shared-library SHA256:
`b0459e1cc10d418d93ce46a40e02317d21d2b88d909e2208d49ce904f369de44`.

Measured on 2026-09-15: RX 5700 XT, ROCm SDK 10.0.0 / HIP 7.15.26333 /
rocBLAS 5.6.0.8d1ae90e, CrisperWhisper 2.0.1, pinned Medium revision
`f011e4a7869860de1ce596391d53c18bf8853e77`, intended English mode, FP16 storage,
FP32 accumulation. The isolated runtime had 4 CPU cores and a 7 GiB host-memory
limit. No diagnostic preloads in the timing comparison.

| Profile | 139.86 s clip: warm time | Reduction vs all off | 184.20 s clip: warm time | Reduction vs all off |
| --- | ---: | ---: | ---: | ---: |
| All four flags off | 23.847 s | — | 26.337 s | — |
| Dense cache only | 9.863 s | 58.64% | 11.037 s | 58.10% |
| Query/key GEMV only | 23.147 s | 2.94% | 25.568 s | 2.92% |
| Value GEMV only (experimental) | 21.849 s | 8.38% | 24.041 s | 8.72% |
| Softmax only (experimental) | 23.534 s | 1.32% | 25.816 s | 1.98% |
| Conservative: dense + QK | 9.187 s | 61.48% | 10.266 s | 61.02% |
| Dense + QK + value | 7.266 s | 69.53% | 8.128 s | 69.14% |
| Personal profile: all four | 6.918 s | 70.99% | 7.766 s | 70.51% |

Against the **previous dense-only production profile**, all four reduce warm
request time by **29.86% / 29.64%**. Softmax adds a measured
**4.79% / 4.45%** reduction relative to dense + full attention.

Each individual row enables **only that flag**, relative to this build with all
four off. Concat and the cold-upload fix are present in every arm. Combined rows
are measured, **not sums of individual percentages**. Reduction means less elapsed
time, not the inverse throughput ratio. The previous dense-only production is
represented by the dense-only row, not the flags-off baseline.

The two private regression recordings are 139.86 s and 184.20 s. Each profile
runs in a fresh process, first pass plus two warm observations per clip. Baseline
runs bracket the sequence; baseline medians pool four warm observations and
candidate medians use two. Timing includes decode/preprocessing and timestamp
extraction but excludes model load, network/upload and service queueing. Native
profiling synchronization is not enabled. Sequential ordering, few observations,
GPU/host variation and first-use cache costs limit generalization. Audio is not
published, so this is **not a publicly reproducible ASR benchmark** or a latency
SLA. Separate four-clip holdouts (77.58–232.44 s) check output behavior, not speed.

**Personal profile vs the conservative/dense-only production text reference:**

| Clip | Normalized word edits | Exact text equal | Largest matched-word boundary shift |
| --- | ---: | --- | ---: |
| clip-0005 | 0 | Yes | 180 ms |
| clip-0101 | 0 | Yes | 20 ms |
| clip-0027 | 0 | Yes | 40 ms |
| clip-0033 | 2 | No | 1520 ms |
| clip-0068 | 1 | No | 1540 ms |
| clip-0127 | 0 | No | 20 ms |

Zero normalized edits can still hide punctuation/case or word-grouping changes.
The conservative profile reproduces the known dense-only production hashes on
these six recordings. That does **not** mean equality to the all-flags-off
baseline: on the regression recordings, dense-only already differs from all-off
in some timestamps. Standalone softmax also changed two normalized words on
0033 with the dense cache off, despite matching its text with the cache on;
output behavior depends on the full configuration. All repeated arms were
deterministic in this sample, and no structural alignment anomalies were found.
The native all-four profile exactly reproduced the earlier full-attention +
softmax diagnostic outputs on both regression recordings.

Baseline agreement is not human transcription accuracy. Earlier fixed-prefix
and same-input FP64 investigation isolated two close-score divergences to the
cross-value product. GEMV was actually closer to FP64 in 137 of 151 differing
value-output comparisons; numerical closeness does not guarantee the same
rounded FP16 score ordering. A universal lowest-token tie rule helped one clip
and hurt another, so it is **not included**. Reduction differences can change
tokens, continuation context and alignment; they are not a constant timestamp
offset that can be subtracted.

The earlier diagnostic Concat estimate was ~1–2%, but its native validation was
neutral on one clip and ~0.4% on the other. Treat it as a small copy/dispatch
optimization, not a reliable multi-percent request improvement.

## Build and validation scope

Use the fork's existing HIP CMake build with recursive submodules and matching
ROCm runtime libraries. The tested build used Python 3.12, CMake 3.31.6, compiler
OpenMP and OpenBLAS, `CMAKE_HIP_ARCHITECTURES=gfx1010`, `WITH_HIP=ON`,
`WITH_CUDA=OFF`, `WITH_FLASH_ATTN=OFF`, `WITH_MKL=OFF`, `WITH_DNNL=OFF`,
`WITH_OPENBLAS=ON`, `OPENMP_RUNTIME=COMP`, `WITH_TENSOR_PARALLEL=OFF`, and
`BUILD_TESTS=ON`. Flash attention was **not enabled or qualified** by this work.
This repository does not publish a runtime image or standalone HIP wheel for
these changes; the Python extension needs the matching native library and SDK.

Reuse the existing native test executable; run flags in **fresh processes**.
With the built library and ROCm dependencies on `LD_LIBRARY_PATH`:

```sh
for q in 0 1; do
  for v in 0 1; do
    CT2_CUDA_TRUE_FP16_GEMM=0 CT2_HIP_ATTENTION_GEMV=$q \
      CT2_HIP_ATTENTION_VALUE_GEMV=$v \
      build-rocm/tests/ctranslate2_test tests/data \
      --gtest_filter='HipAttentionTest.*'
  done
done
for s in 0 1; do
  CT2_HIP_SOFTMAX_ROW_POLICY=$s \
    build-rocm/tests/ctranslate2_test tests/data --gtest_filter='*SoftMax*'
done
for run in 1 2 3; do
  build-rocm/tests/ctranslate2_test tests/data --gtest_filter='*PageableHostCopy*'
done
build-rocm/tests/ctranslate2_test tests/data --gtest_filter='*Concat*:*Split*'
```

HIP tests use the existing `CUDA/` suite names; that does not imply NVIDIA was
tested. Require normal process exit as well as passing numerical assertions.
Focused tests cover bitwise Concat copies/fallbacks, attention FP64-reference
shapes/scalars/strides, and masked/unmasked softmax reference grids. Additional
local diagnostics checked dispatch selection and 5,388 attention reference cases.
Do not substitute these numerical gates for workload-specific text checks.

## Deliberately not included

- SDK-specific matrix solution IDs: measured gains, but nonportable and changed
  outputs; better addressed with rocBLAS heuristic/tuning work.
- LayerNorm geometry: sub-1% native-request candidate benefit did not justify
  output differences; parked.
- Per-token suppression/scratch caching: fewer transfers did not improve total
  request time enough to retain it.
- A larger KV-capacity redesign, flash attention port, or additional fusion:
  not qualified here and not needed to use these measured increments.

For conservative rollback, clear the two experimental flags and restart. For
the older dense-only behavior, also clear `CT2_HIP_ATTENTION_GEMV`; clear the
cache flag as well when VRAM is constrained. Retain the prior runtime artifact
for an operational rollback rather than replacing library files in a running
process. See [environment variable details](environment_variables.md).
