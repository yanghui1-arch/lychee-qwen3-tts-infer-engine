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

## Extended BF16 sustained profile

Use scripts/serve.sh sustained MODEL_PATH. This adds exact causal cache writes and fused Q/K normalization + RoPE, BF16 RMSNorm, residual+norm and SiLU gating, categorical sampling fusion, bounded Code2Wav grouping (up to four short, two long), and a precomputed residual rotary table. The model's original BF16 weights are retained. New kernel microtests were bit-exact on the tested inputs; speech fidelity requires application-specific acceptance. This profile restores 1024 token context/1000 output-token budget and has up to 40 active Stage0/Stage1 sequences. The short profiles above remain unchanged.

| Active clients | Samples | RPM | First non-silent P50/P95/P99 (ms) |
|---|---:|---:|---:|
| 4 | 100/100 | 383.36 | 230/269/278 |
| 16 | 100/100 | 862.74 | 452/540/554 |
| 24 | 100/100 | 997.01 | 591/769/929 |
| 28 | 100/100 | 1026.04 | 671/885/1058 |
| 32 | 100/100 | 1063.03 | 732/962/979 |
| 40 | 100/100 | 1098.54 | 834/1096/1221 |
| 1500 RPM evenly offered, 300 requests | 300/300 | 1203.28 completed RPM | 1447/2357/2646 |

The open-rate row measures elapsed time from first offered request to last completed request; target arrival rate does not equal achieved throughput. The simultaneous 1500 RPM / 700ms P95 target has not been reached. The measured sustained run reached 33.14 generated audio seconds per wall-clock second and sampled GPU memory peaked at 10643 MiB, with 1268 MiB minimum reported free, without a compute-mode change or overclock.

The extended JSON contains actual results for multiple optimization variants and an explicitly **rejected experimental selective INT8 comparison**. That comparison did not materially increase end-to-end throughput: 300 identical offered requests yielded BF16 1203.28 RPM versus INT8 1204.42 RPM, P95 onset 2357ms versus 2390ms. INT8 is not used by any shipped profile. The public aggregate has no reference recordings, model weights, personal data, or per-request text.

For allocator stability, Code2Wav's default pool was measured growing to 2694MiB with unbounded dynamic groups; capping to B4/B2 and favoring graph buckets reduced the default pool to 1072MiB at the split-out 100-decode snapshot (static graph pool 1198MiB, suffix graph pools 108MiB each). A 96-request C24 mixed test containing 24 long 50-Han samples completed 96/96 while keeping full context settings, with no OOM.

### Optional single-GPU NVIDIA MPS (Linux)

The sustained profile uses separate talker/predictor and Code2Wav GPU workers. An
optional private CUDA MPS daemon allows both processes to submit concurrently,
without changing global GPU compute mode, clocks, power or model dtype. Start
with `bash scripts/serve_mps.sh /path/to/Qwen3-TTS-12Hz-1.7B-Base`. The private
daemon is stopped on wrapper exit; MPS availability is deployment-specific. On
our RTX 3080 Ti the daemon reported both exact stage worker PIDs as clients.
This verifies participation, not direct kernel-level overlap instrumentation.

| Closed batch (100 requests) | BF16 RPM without MPS | BF16 RPM with MPS | MPS audible P50/P95/P99 (ms) |
|---|---:|---:|---:|
| C4 | 383.36 | 420.15 | 211/241/263 |
| C16 | 862.74 | 949.19 | 384/478/507 |
| C24 | 997.01 | 1107.22 | 508/628/663 |
| C32 | 1063.03 | 1238.50 | 621/796/981 |
| C40 | 1098.54 | 1326.77 | 691/880/950 |

A real scheduled-open loop offering 1500 RPM (300 requests) delivered 1344.40
RPM, 300/300 successful, 37.15 audio-sec/s, audible P50/P95/P99=783/1048/1323 ms.
This has NOT satisfied a simultaneous 1500-RPM/700-ms target. The corresponding
unmodified-MPS-off BF16 profile delivered 1203.28 RPM, P95 2357 ms. NVML 1-Hz
samples over the measured MPS suite showed 9891 MiB peak, 2020 MiB minimum free,
81 C peak, 100% peak utilization. A 96-request mixed test (25% 50-Han sentences)
completed 96/96, fresh voices C24 completed 32/32 (975.08 RPM, onset P95 655ms).
Speaker-encoder proxy checked 16/16 target voices for both cached and fresh
samples, median cosine .976; it is not a full human listening or ASR study.
See `benchmarks/rtx-3080ti-mps.json` for all aggregate results.

#### MPS ablations (not shipped)

All 300 scheduled-arrival cases offered 1500 RPM and completed 300/300. The
40-active full-resource profile remains the recommended tested configuration.

| Variant | Actual RPM | Audible P95 ms | Sampled peak VRAM MiB |
|---|---:|---:|---:|
| 40-active MPS, both clients 100% | 1344.40 | 1048 | 9891 |
| 48-active MPS | 1330.18 | 1092 | 10223 |
| 40-active, B8 short-window Code2Wav graph + short-window-first | 1347.52 | 1008 | 11047 |
| 40-active, MPS client limits (80/56 actual SMs) | 1200.35 | 2005 | 9729 |

The short-window B8 graph's marginal tail improvement cost over 1 GiB of VRAM;
it is not the default. The MPS client limit was applied before child spawn and
verified through actual CUDA multiprocessor counts; the earlier attempt that set
it inside an already-started client reported 80/80 SMs and is separately labeled
as an invalid resource-limit test. A specialized one-query short-GQA Triton
kernel was faster in isolated microtests (e.g. B24 length 8, 12.79 to 6.47 us)
but retained only about 70% bitwise equal BF16 values versus PyTorch, so was not
integrated. See `benchmarks/rtx-3080ti-mps-ablations.json` for all numeric runs.

#### Residual-predictor self-speculation screening (not shipped)

The five-layer, 15-residual-codebook predictor was screened with the actual
1.7B Base BF16 weights, top-k=50 and temperature=.9. A CPU-only diagnostic
captured 32 genuine talker-hidden and layer-0-embedding pairs (eight authorized
synthesized test inputs, four frames each, stopped before complete synthesis).
For each of 480 causal teacher-sampled residual positions per draft depth, the
probability overlap was `sum(min(p_target,q_draft))`. It was 2.09%, 6.08%,
14.49%, and 26.81% for drafts of 4 layers respectively. Even the best individual1
codebook for depth four averaged 55.84% overlap. The idealized break-even
acceptance levels for the 2-, 3-, and 4-layer draft variants were about 52.5%,
70.4%, and 86%, before verification/repair overhead, so untrained early-exit
self-speculation was rejected. This is a probability screen, not a measured
speculative decoding speed or an end-to-end quality result. No hidden states,
references, recordings, or model parameters are included in this repository.
See `benchmarks/rtx-3080ti-residual-speculation-overlap.json` for aggregate
per-depth/per-codebook results.

### Real-weight kernel profiling and fixed BF16 GEMM research

A separate CUDA graph diagnostic used genuine authorized talker inputs and
actual predictor weights (no model or fixture data distributed). Nsight Systems
recorded 1076 GPU kernels and 9.343ms total kernel time per B24 residual graph:
73.9% BF16 GEMM/cuBLAS reductions, 10.68% attention, 3.77% RMS/residual, 2.77%
sampling/RNG, 2.03% QKV norm/RoPE/cache and 1.4% SiLU. B24 CUDA-event isolated
P50 was 9.264ms, B32 9.579ms. Isolated cuBLASLt graph capture improved large
batches, but a full BF16 service A/B with the supported MPS profile did not:
300/300 at 1500 offered RPM yielded 1339.59 actual RPM, P95 1074ms versus the
existing 1344.40/P95 1048ms. It was rejected. The independent dynamic stateful
codec also did not beat the already-optimized suffix decoder.

One promising **non-integrated** direction is a shape-specialized BF16
pre-transposed weight GEMM, checked on real layer-0 weights and real predictor
activations without any quantization:

| Shape (B,K,N) | Best cuBLAS/Lt us | Triton us | Reduction | Bitwise equal |
|---|---:|---:|---:|---:|
| QKV 24,1024,4096 | 15.72 | 12.81 | 18.5% | 99.9674% |
| QKV 32,1024,4096 | 15.78 | 12.90 | 18.2% | 99.9634% |
| GateUp 24,1024,6144 | 28.88 | 17.63 | 39.0% | 99.9790% |
| GateUp 32,1024,6144 | 29.06 | 17.86 | 38.6% | 99.9776% |
| Down 24,3072,1024 | 13.66 | 17.71 | regression | 99.8332% |
| Down 32,3072,1024 | 14.62 | 17.91 | regression | 99.8413% |

Prepacked QKV/GateUp are potential candidates; Down is not. The isolated
measurements do not establish service RPM or audio-quality equivalence. Full
five-layer graph, real audio, memory, and end-to-end scheduled-load validation
are required before integration. Source: `experiments/bf16_fixed_gemm.py` and
`experiments/bf16_fixed_gemm_micro.py`. To rerun with your own authorized genuine
predictor input fixture `h,e` BF16 tensors of shape `[32,1,2048]`, build the
`sustained` engine first, then invoke:

```
PYTHONPATH=.runtime/sustained .venv/bin/python experiments/bf16_fixed_gemm_micro.py \
  --model /absolute/path/to/Qwen3-TTS-12Hz-1.7B-Base --fixture /path/to/your-fixture.pt
```

Do not treat random input activations as a voice-quality evaluation. The model,
fixture and speaker recordings are not included. No experimental kernel is
selected by any shipped profile. See both new JSON benchmarks for full results.

The complete five-layer, 15-codebook graph was subsequently tested using the
same actual fixture. The experimental patch enables prepacked QKV/GateUp only
for B16–40 and single-token residual steps; Down, small batch and the first
two-token step retain the existing path. Results: B4 7.019→7.073ms, B16
7.038→6.838ms, B24 9.182→8.692ms, B32 9.462→8.840ms (P50). The packed copies added
100MiB allocated and reserved. On 51,609,600 real intermediate elements across
all five layers, 14 causal codebook positions and B16/24/32, 99.97556% were
bitwise identical (maximum absolute difference 0.03125); fixed-seed code-level
agreement was 100% at B4/B16, 93.56% at B24 and 92.37% at B32. That does not
establish audio equivalence. Full-graph speedup at B24/B32 was only 5.3–6.6%,
below the pre-specified 8% criterion; no new service benchmark was run and this
experimental patch is not applied to a shipped profile. The patch and offline
validation scripts are under `experiments/`; all layer-level numeric evidence
is in `benchmarks/rtx-3080ti-fixed-bf16-full-predictor.json`.
