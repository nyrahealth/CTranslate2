# Environment variables

Some environment variables can be configured to customize the execution. When using Python, these variables should be set before importing the `ctranslate2` module, e.g.:

```python
import os
os.environ["CT2_VERBOSE"] = "1"

import ctranslate2
```

```{note}
Boolean environment variables can be enabled with `"1"` or `"true"`.
```

## `CT2_CUDA_ALLOCATOR`

Allocating memory on the GPU with `cudaMalloc` is costly and is best avoided in high-performance code. For this reason CTranslate2 integrates caching allocators which enable a fast reuse of previously allocated buffers. The following allocators are integrated:

* `cuda_malloc_async` (default for CUDA >= 11.2)<br/>Uses the [asynchronous allocator with memory pools](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html) introduced in CUDA 11.2.
* `cub_caching` (default for CUDA < 11.2)<br/>Uses the caching allocator from the [CUB project](https://github.com/NVIDIA/cub).

## `CT2_HIP_CACHE_DENSE_WEIGHTS`

Opt in to replica-local FP16 dense-weight layouts for single-token inference on
AMD gfx1010 (RX 5700 XT). Disabled by default; ignored on CPU, CUDA and other HIP
architectures. Requires FP32 accumulation (`CT2_CUDA_TRUE_FP16_GEMM=0`, or a model
that selects this automatically). Uses existing rocBLAS GEMV operations.

The first eligible call transposes and retains a second copy of the layer's full
weights. Multi-token and selected-weight calls keep their original path; weight
selection invalidates the cache. Layouts are released with the owning layer.
This increases both first-use latency and memory usage (about 773 MiB additional
layouts for CrisperWhisper Medium in the tested workload, per replica). Enable
only with sufficient GPU memory; normal allocation-error handling still applies.
Model weights must remain immutable for the layer lifetime. Set before import.

## `CT2_HIP_ATTENTION_GEMV`

Use FP32-accumulating rocBLAS GEMV for measured single-query FP16 attention
layouts on HIP gfx1010 (RX 5700 XT). Disabled by default; set to `1` before
import. Independent of `CT2_HIP_CACHE_DENSE_WEIGHTS`, with no persistent weight
copy. Requires FP32 GEMM accumulation (`CT2_CUDA_TRUE_FP16_GEMM=0`, or the model's
precision setting). CUDA and other HIP architectures are unaffected.

The qualified shapes are Medium's 16 heads of width 64: query/key products at
self-attention lengths 1–448 and cross-attention length 1500. Value products
retain the original GEMM: although both paths accumulate in FP32, changing the
reduction order can move FP16 results across rounding boundaries and alter
close decoder token choices. Other shapes, strides, scaling factors,
multi-query operations, and true FP16 accumulation also retain the original GEMM.


### Performance and output-compatibility tradeoff

Local CrisperWhisper Medium tests on an RX 5700 XT (`gfx1010`, ROCm SDK 10.0.0,
FP16 storage with FP32 accumulation, dense-weight cache enabled) found:

| Attention implementation | Observed request-time reduction | Output agreement |
| --- | --- | --- |
| Query/key GEMV, value GEMM (current flag) | About 7% | Exact baseline text and word timestamps on six tested recordings |
| Query/key and value GEMV (earlier experiment) | About 26% on the two regression recordings | Some token choices and word timestamps changed |

These are bounded local measurements, not portable performance guarantees or
proof of general output equivalence. Recordings ranged from approximately
78 to 232 seconds. The query/key-only regression comparison used three passes
per recording per arm, with two warm observations contributing to each median;
additional recordings were checked once per arm. The recordings are private
and are not distributed as a reproducible public benchmark. Both experiments
used the same pinned model; neither establishes transcription accuracy against
human ground truth or equivalence to CUDA.

An eight-combination ablation isolated the two observed close-score divergences
to the cross-attention value product. Small numerical differences created exact
FP16 score ties, which changed greedy token selection, subsequent continuation
context, and alignment. This was **not evidence that value GEMV was less
numerically accurate**: on identical inputs at those decisions, GEMV was closer
to an independent FP64 reference in 137 of the 151 differing value-output
comparisons (98,304 output elements compared). A lowest-token-index tie rule
restored one recording's baseline behavior but moved another further away;
it is not part of this implementation.

For that reason, the current flag retains value GEMM and the original Top-1
behavior. It remains **disabled by default**. Full-attention GEMV is a research
option for workloads that accept output variation, not a qualified default or
a currently selectable mode of this flag. Its implementation is preserved in
commit `edf455ad`; commit `f367829d` narrows dispatch to query/key products.
Re-enabling value GEMV requires a separate implementation change and renewed
workload-specific text, timestamp, and numerical validation. The observed 7%
is not a performance ceiling; further value-path optimization remains open.

## `CT2_CUDA_ALLOW_BF16`

Allow using BF16 computation on GPU even if the device does not have efficient BF16 support.

## `CT2_CUDA_ALLOW_FP16`

Allow using FP16 computation on GPU even if the device does not have efficient FP16 support.

## `CT2_CUDA_TRUE_FP16_GEMM`

Allow using true FP16 computation in GEMM operations. When disabled, the computation or accumulation may use FP32 instead.

This flag is enabled by default, but some models may automatically disable it when they are known to work better with the increased precision.

## `CT2_CUDA_CACHING_ALLOCATOR_CONFIG`

The `cub_caching` allocator can be configured to tradeoff memory usage and speed. By default, CTranslate2 uses the following values which have been selected experimentally:

* `bin_growth = 4`
* `min_bin = 3`
* `max_bin = 12`
* `max_cached_bytes = 209715200` (200MB)

You can override these parameters with comma-separated values in the same order as the list above:

```bash
export CT2_CUDA_CACHING_ALLOCATOR_CONFIG=8,3,7,6291455
```

See the description of each parameter in the [allocator implementation](https://github.com/NVIDIA/cub/blob/main/cub/util_allocator.cuh).

## `CT2_FORCE_CPU_ISA`

Force CTranslate2 to select a specific instruction set architecture (ISA). Possible values are:

* `GENERIC`
* `AVX`
* `AVX2`
* `AVX512`

```{attention}
This does not impact backend libraries (such as Intel MKL) which usually have their own environment variables to configure ISA dispatching.
```

## `CT2_USE_EXPERIMENTAL_PACKED_GEMM`

Enable the packed GEMM API for Intel MKL which can improve performance for single-core decoding. See [Intel's article](https://software.intel.com/content/www/us/en/develop/articles/introducing-the-new-packed-apis-for-gemm.html) to learn more about packed GEMM.

## `CT2_USE_MKL`

Force CTranslate2 to use (or not) Intel MKL. By default, the runtime automatically decides whether to use Intel MKL or not based on the CPU vendor.

## `CT2_VERBOSE`

Configure the default logs verbosity:

* -3 = off
* -2 = critical
* -1 = error
* 0 = warning (default)
* 1 = info
* 2 = debug
* 3 = trace

```{tip}
The log level can also be controlled by API. See for example the Python function [`ctranslate2.set_log_level`](python/ctranslate2.set_log_level.rst).
```
