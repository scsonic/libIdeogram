# libIdeogram — Ideogram 4.6 DMD2 2-Step on Android

[![Models on HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20ASFT%20Models-evankuo%2FASFT-yellow)](https://huggingface.co/evankuo/ASFT/tree/main/Ideogram)
[![Platform](https://img.shields.io/badge/Android-arm64--v8a-3DDC84?logo=android&logoColor=white)](#quick-start)
[![Backends](https://img.shields.io/badge/Compute-Hybrid%20NPU%2BGPU%2BCPU%20%7C%20OpenCL%20%7C%20Vulkan%201.3%20%7C%20NEON-blue)](#verified-qcs8550-benchmarks)

Run **[Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)** + **[DMD2 2-step LoRA](https://huggingface.co/linoyts/Ideogram-4.6-dev-DMD2-2steps)** **100% on-device on Android** — with zero external inference framework dependencies (pure C++17), 4KB-aligned **ASFT** layer-by-layer streaming, **TAEF2 Tiny VAE (`5.1 MiB`, 14× faster)**, **Qwen3-VL-4B → 8B low-RAM projector**, and **Tri-Engine Heterogeneous Compute (`Qualcomm Hexagon NPU + OpenCL/Vulkan 1.3 GPU + ARM64 NEON CPU`)**.

- **Ready-to-Run ASFT Models**: [`evankuo/ASFT` (`Ideogram/` directory)](https://huggingface.co/evankuo/ASFT/tree/main/Ideogram)
- **Full 15-Scene Timing Report & Estimator Formula**: [`BENCHMARK_AND_TIME_ESTIMATOR.md`](BENCHMARK_AND_TIME_ESTIMATOR.md)
- **Modular Android Project**:
  - `:ideogram` — Reusable Android library module (AAR) exposing `com.scsonic.ideogram.IdeogramEngine` & `ModelDownloader`
  - `:example` — Demo Android app (`implementation project(':ideogram')`) with dynamic NPU detection, selective ASFT downloader, in-app GEMM benchmark, and live generation time estimator
  - `cli/` — Standalone `arm64-v8a` adb CLI (`ideogram_cli`)
  - `converter/` — Python ASFT converter (`convert_ideogram_46_to_asft.py`, `build_qwen3vl_4b_ideogram.py`)

---

## Android Demo App Screenshots

| Hardware Probe & Selective Downloader | In-App GEMM Benchmark & Auto-Recommend | Live Time Estimator & I2I / T2I Controls |
| :---: | :---: | :---: |
| <img src="docs/screenshots/01_app_home.png" width="280" alt="App Home & Dynamic Hardware Detection" /> | <img src="docs/screenshots/02_app_benchmark.png" width="280" alt="In-App Multi-Backend GEMM Benchmark" /> | <img src="docs/screenshots/03_app_estimator.png" width="280" alt="Live Runtime Estimator & Prompt UI" /> |

- **Dynamic NPU Detection**: Automatically probes Qualcomm Hexagon HTP (`libQnnHtp.so` + CDSP) at startup — if a phone has no NPU, the NPU backend is hidden and never initialized, and `Hybrid` gracefully degrades to `GPU + CPU`.
- **In-App Quick Benchmark + Live Time Estimator**: Runs a 2-second Q4 GEMM micro-benchmark (`256×4608×4608`) across all available backends, ranks them by GFLOPS, auto-selects the fastest backend, and feeds the real GFLOPS into `IdeogramEngine.estimateGenerationTime(...)` ($R^2 = 0.99984$, MAPE `1.19%`) to predict exact generation latency live as you adjust resolution, steps, backend, 4B/8B Text Encoder, or I2I reference image.

---

## On-Device Sample Gallery (QCS8550 · Hybrid 3-Way · 2 Steps · TAEF2 `5.1 MiB`)

### 1. Real-Life Miku Cosplay T2I + 4 Identity-Preserving I2I Outfit Edits (`768×1344`, 9:16 HD)
*All 5 generated 100% on-device on Snapdragon 8 Gen 2 (QCS8550) in 2 steps + TAEF2 (`~57s` VAE decode, `1.81–1.86 GiB` Peak RSS).*

| Base T2I (`15m 42s`) | I2I: Kimono (`19m 45s`) | I2I: Streetwear (`19m 52s`) | I2I: Evening Gown (`19m 43s`) | I2I: Striped Bikini (`19m 50s`) |
| :---: | :---: | :---: | :---: | :---: |
| <img src="docs/gallery/miku_01_base.jpg" width="160" /> | <img src="docs/gallery/miku_02_kimono.jpg" width="160" /> | <img src="docs/gallery/miku_03_streetwear.jpg" width="160" /> | <img src="docs/gallery/miku_04_gown.jpg" width="160" /> | <img src="docs/gallery/miku_05_bikini.jpg" width="160" /> |

### 2. Diverse Scenic & Portrait T2I Across Resolutions (`960×544` → `1024×1024`)

| Amalfi Coast `960×544` (`7m 15s`) | Taipei 101 Sunset `1024×576` (`8m 10s`) |
| :---: | :---: |
| <img src="docs/gallery/scene_amalfi_960x544.jpg" width="400" /> | <img src="docs/gallery/scene_taipei_1024x576.jpg" width="400" /> |
| **Iceland Skogafoss `1024×768` (`10m 49s`)** | **Classic Library Scholar `1024×1024` (`14m 50s`)** |
| <img src="docs/gallery/scene_iceland_1024x768.jpg" width="400" /> | <img src="docs/gallery/scene_library_1024x1024.jpg" width="400" /> |

*(See [`BENCHMARK_AND_TIME_ESTIMATOR.md`](BENCHMARK_AND_TIME_ESTIMATOR.md) for all 15 timed scenes from `256×256` to `1024×1024`.)*

---

## Converted ASFT Model Files ([`evankuo/ASFT/Ideogram/`](https://huggingface.co/evankuo/ASFT/tree/main/Ideogram))

| File | Format / Magic | Size | Description |
|---|---|---:|---|
| `ideogram-4.6-dmd2-2step-q4.asft` | `ASFTID46` v1 (Q4 SoA + FP16 LoRA) | 5.55 GiB | 34-layer Ideogram-4.6-dev DiT (`Q4_K` lossless SoA, 159.9 MiB/layer) + DMD2 2-step rank-32 LoRA `:branch` |
| `qwen3-vl-4b-text-q4.asft` | `ASFTQ3VL` v1 (Q4 SoA) | 2.34 GiB | Low-RAM Text-only Qwen3-VL-4B (`dim=2560`, 36 layers), paired with `proj_4b_to_8b_13tap.bin` |
| `proj_4b_to_8b_13tap.bin` | `ASFTPRJ1` v1 (Q4 SoA) | 81.5 MiB | 13 per-tap Ridge projectors (`2560 → 4096`) mapping 4B taps into 8B conditioning space |
| `qwen3-vl-8b-text-q4.asft` | `ASFTQ3VL` v1 (Q4 SoA) | 4.41 GiB | Full Text-only Qwen3-VL-8B (36 layers) with exact 13-layer tap extraction `{0,3,6,9,12,15,18,21,24,27,30,33,35}` |
| `taef2-fp16.asft` | `ASFTFVAE` v1 (FP16, MIT) | 5.1 MiB | **Fast Tiny AutoEncoder for Flux.2** (`madebyollin/taef2`, default): **14× faster** decode & **-43% Peak RSS** |
| `flux2-vae-fp16.asft` | `ASFTFVAE` v1 (FP16/FP32) | 160.5 MiB | Full Flux.2 AutoencoderKL (32-ch latents, optional) |
| `tokenizer.json` | HuggingFace BPE | 11.4 MB | Qwen3-VL tokenizer |

---

## Verified QCS8550 Benchmarks

### 1. GEMM Micro-Benchmark (`256 × 4608 × 4608`, Q4 SoA)

| Backend | Latency | Throughput | Cosine vs CPU |
|---|---:|---:|---:|
| **Qualcomm NPU (QNN HTP V73)** | **5.61 ms** | **1,936.35 GFLOPS** | `0.999+` (FP16 HMX) |
| **Hybrid 3-Way (`NPU + GPU + CPU`)** | — | **1,709.73 GFLOPS** *(concurrent)* | `0.999+` |
| **OpenCL W4A16 (Adreno 740 `mad()` 4×4)** | **23.57–42.13 ms** | **258–461 GFLOPS** | `0.99998` |
| **Vulkan 1.3 W4A8 (`OpSDot` / `dp4a`)** | **45.78 ms** | **237.46 GFLOPS** | `0.99995` |
| **Vulkan W4A16 (shared-mem)** | **170.30 ms** | **63.84 GFLOPS** | `0.99998` |
| **CPU (ARM64 NEON FP16, 8 threads)** | **227.96 ms** | **47.69 GFLOPS** | `1.00000` |

### 2. End-to-End On-Device Speed Summary (`Hybrid 3-Way`, 2 Steps + TAEF2)

| Resolution | Megapixels | Mode | TE | DiT (34L) | TAEF2 VAE | **Total** | Peak RSS |
|---|---:|---|---:|---:|---:|---:|---:|
| `256×256` | `0.07` | T2I | `32.7 s` | `114.0 s` | `1.8 s` | **`2m 28s`** | `0.73 GiB` |
| `512×512` | `0.26` | T2I | `36.7 s` | `209.7 s` | `8.0 s` | **`4m 14s`** | `0.89 GiB` |
| `960×544` | `0.52` | T2I | `35.9 s` | `377.7 s` | `21.1 s` | **`7m 15s`** | `1.13 GiB` |
| `1024×576` | `0.59` | T2I | `37.2 s` | `426.7 s` | `25.6 s` | **`8m 10s`** | `1.21 GiB` |
| `1024×1024` | `1.05` | T2I | `42.0 s` | `789.7 s` | `58.7 s` | **`14m 50s`** | `1.84 GiB` |
| `768×1344` | `1.03` | T2I | `93.5 s` | `791.4 s` | `57.5 s` | **`15m 42s`** | `1.81 GiB` |
| `768×1344` | `1.03` | I2I Edit | `117.4 s` | `1012.9 s` | `57.4 s` | **`19m 48s`** | `1.86 GiB` |

---

## Quick Start

### 1. Build Library (AAR) & Example App (APK)

```bash
./gradlew :ideogram:assembleDebug :example:assembleDebug
adb install -r example/build/outputs/apk/debug/example-debug.apk
```

### 2. Using `:ideogram` in Your Own Android Project

```groovy
// settings.gradle
include ':ideogram'
project(':ideogram').projectDir = new File('/path/to/libIdeogram/ideogram')

// app/build.gradle
dependencies {
    implementation project(':ideogram')
}
```

```java
// 1. Dynamically probe hardware capabilities (hides NPU if absent)
String qnnDir = context.getApplicationInfo().nativeLibraryDir;
IdeogramEngine.DeviceCapabilities caps = IdeogramEngine.probeCapabilities(qnnDir);

// 2. Optional 2-second benchmark + live generation time estimate
String report = IdeogramEngine.runBenchmark(qnnDir);
IdeogramEngine.BenchmarkStats stats = IdeogramEngine.parseBenchmarkStats(report);
IdeogramEngine.TimeEstimate est = IdeogramEngine.estimateGenerationTime(
        stats, stats.recommended, true, IdeogramEngine.TextEncoder.AUTO,
        960, 544, 2, prompt.length(), false, true);
Log.i("Ideogram", est.formatSummary());

// 3. Run T2I or I2I generation
IdeogramEngine.Options opts = new IdeogramEngine.Options();
opts.backend = stats.recommended; // AUTO, HYBRID, OPENCL, VULKAN, QNN_NPU, CPU
opts.textEncoder = IdeogramEngine.TextEncoder.AUTO;
opts.qnnLibDir = qnnDir;

try (IdeogramEngine engine = new IdeogramEngine(modelDir, opts)) {
    IdeogramEngine.Result res = engine.generate(
        "A sleek neon sign reading 'IDEOGRAM 4.6' in a rainy Tokyo alley",
        960, 544, 2, 42L,
        new File(context.getCacheDir(), "out.png"),
        (pct, stage) -> Log.i("Ideogram", pct + "% " + stage)
    );
    imageView.setImageBitmap(res.bitmap);
}
```

### 3. Standalone ADB CLI

```bash
./scripts/build_cli_android.sh
adb push cli/build_android/ideogram_cli /data/local/tmp/ideogram/

# Multi-backend GEMM benchmark
adb shell "LD_LIBRARY_PATH=/data/local/tmp/qnn ADSP_LIBRARY_PATH=/data/local/tmp/qnn \
  /data/local/tmp/ideogram/ideogram_cli bench /data/local/tmp/qnn 256 4608 4608"

# T2I generation (auto|hybrid|opencl|vulkan|npu|cpu)
adb shell "LD_LIBRARY_PATH=/data/local/tmp/qnn ADSP_LIBRARY_PATH=/data/local/tmp/qnn \
  /data/local/tmp/ideogram/ideogram_cli run \
  /sdcard/Android/data/com.scsonic.ideogram.example/files/ideogram \
  /data/local/tmp/ideogram/out.png 'a crisp photograph of Mount Fuji at sunrise' \
  960 544 2 42 hybrid /data/local/tmp/qnn"
```

---

## Core Accelerations

- **Tri-Engine Heterogeneous Scheduler (`TriHybridDitEngine`)**: Inspired by `Android-Pi-H3`, splits every DiT linear (`QKV`, `O`, `W13`, `W2`) concurrently across **Hexagon V73 NPU + OpenCL GPU + ARM64 NEON CPU** with EMA dynamic load balancing and 10% CPU headroom.
- **4KB-Aligned ASFT Layer Streaming**: `pread` + `posix_fadvise(POSIX_FADV_DONTNEED)` with 2-slot `RingStreamer` keeps peak RAM flat (`0.73–1.86 GiB`) independent of the 5.55 GiB DiT.
- **4-Query Register-Tiled OpenCL FlashAttention-2**: Uses Adreno wave64 `sub_group_reduce_add` (zero inner-loop barriers) + Q-chunking for 10,000+ token high-resolution stability.
- **Vulkan 1.3 Hardware `OpSDot` (`dp4a`) W4A8 GEMM**: Per-32 dynamic INT8 activation quantization (`237 GFLOPS` on Adreno 740, 3.7× faster than Vulkan W4A16).
- **TAEF2 Tiny VAE (`5.1 MiB`, MIT)**: Native unit-variance Flux.2 latent decoding with **14× faster decode** and **-43% Peak RSS** vs Full Flux.2 VAE.

## Acknowledgements
- [Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) & [linoyts/Ideogram-4.6-dev-DMD2-2steps](https://huggingface.co/linoyts/Ideogram-4.6-dev-DMD2-2steps)
- [sfumato-ai/tela](https://github.com/sfumato-ai/tela) & [madebyollin/taef2](https://huggingface.co/madebyollin/taef2)
