# fastest-qwen3-tts

Experimental fixed-model inference acceleration for Qwen3-TTS-12Hz-1.7B-Base on a single RTX 3080 Ti (12GB, SM86). Reproducible patches for vLLM-Omni rather than Hugging Face native generation.

The engine preserves BF16 model weights. It uses continuous batching, specialized CUDA graphs, fused Triton codebook gather, packed QKV and gate/up projections, incremental causal KV reuse across the 15 residual codebooks, optimized codec chunking, and selected causal suffix decoding CUDA graphs. No cached generated audio or silence trimming. The residual predictor's sampling uses equivalent categorical exponential-race draws; random streams need not be bit-identical to upstream. No model weights or reference clips are shipped.

## Measured results

RTX 3080 Ti, CUDA 13.0, vLLM/Omni 0.24.0. Same 100 short synthetic Mandarin texts (4/8/12 Han characters), warmed enrolled voices; raw 24kHz PCM, loopback HTTP.

| Engine / profile | Concurrent clients | Successful requests | RPM | First non-silent PCM P50/P95/P99 (ms) |
|---|---:|---:|---:|---:|
| faster-qwen3-tts 0.5.4 | 4 | 100/100 | 62.44 | 3268/3552/3709 |
| official vLLM-Omni 0.24.0, 12GB | 4 | 100/100 | 218.00 | 1061/1330/1347 |
| custom low-latency | 1 | 100/100 | 114.45 | 206/220/252 |
| custom balanced | 4 | 100/100 | 325.54 | 264/301/383 |
| custom balanced | 16 | 100/100 | 758.19 | 502/628/670 |
| custom throughput | 24 | 100/100 | 843.27 | 687/886/1071 |
| custom throughput | 28 | 100/100 | 932.33 | 743/932/1059 |
| custom throughput | 32 | 100/100 | **1011.60** | 795/1050/1290 |

**Separate operating points, not 1000 RPM at 300ms P95.** High throughput reflects a finite closed-loop 100-request run; the open-loop offered rate of 1000 RPM finished all 100 requests but drained at 811.15 RPM over 7.4s, first non-silent P95 948ms. See benchmarks/rtx-3080ti.json. Onset is measured when the first PCM chunk has peak absolute signed-16-bit sample >400; excludes device playback and ASR/translation. Larger concurrency can queue. The throughput profile uses a reduced context specifically for short callouts; do not deploy it for long text without acceptance testing.

## Try it
1. Linux, NVIDIA CUDA 13-capable driver, Python 3.12, patch and pip. Install in an isolated virtual environment:

       scripts/install.sh

   Official vLLM 0.24 wheel requires torch 2.11; later unpinned Transformers versions break the Mimi encoder. Installation may download several GiB.
2. Obtain the official Qwen/Qwen3-TTS-12Hz-1.7B-Base checkpoint, including its speech_tokenizer subdirectory. Choose one profile:

       scripts/serve.sh balanced /path/to/Qwen3-TTS-12Hz-1.7B-Base

   Alternatives: low_latency or throughput. The first invocation builds an isolated source overlay from the official installed package; does not modify that package. Listen on loopback 127.0.0.1:8091 only.
3. Warm real PCM synthesis; health alone does not capture all residual graph buckets. Startup, initial compilation and graph capture are excluded from warm metrics.
4. Supply sixteen authorized reference clips in a separate directory:

       .venv/bin/python benchmarks/bench_stream.py --references /path/to/references --prefix run-a --mode fresh --n 16 --c 4 --length 0
       .venv/bin/python benchmarks/bench_stream.py --references /path/to/references --prefix run-a --mode cached --n 100 --c 4 --length 0

   Warm each actual target batch size first. --length 0 uses the short synthetic workload, --length 50 the fixed long synthetic text. --rpm-arrival 1000 --c 64 schedules equally spaced arrivals. Fresh includes registration and synthesis; cached reuses speaker embedding, never a waveform. Generated WAVs are local and ignored by Git.

## Scope
Patches are based on exact upstream vLLM-Omni 0.24.0. Memory budgets are experimental for one 12GB device. Validate sustained load, actual speech quality, thermal limits and long text before a real deployment. No model/checkpoint or reference recordings are bundled. No production SLA is implied. Upstream license in NOTICE and LICENSES/.
