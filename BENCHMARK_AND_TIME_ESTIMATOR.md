# Ideogram 4.6 On-Device Timing Benchmarks & Runtime Estimation Formula

All measurements below were collected **100% on-device** on **Qualcomm QCS8550 (Snapdragon 8 Gen 2 · Adreno 740 · Hexagon V73 NPU · 16 GB RAM)** using `libIdeogram` with:
- **Backend**: `Hybrid 3-Way (Hexagon NPU + OpenCL GPU + ARM64 NEON CPU)`
- **Model**: `ideogram-4.6-dmd2-2step-q4.asft` (34L Q4 SoA + rank-32 DMD2 LoRA, SHA256-verified)
- **Steps**: `2` (DMD2 2-step flow matching)
- **Text Encoder**: `qwen3-vl-8b-text-q4.asft` (36L, 13-layer tap)
- **VAE**: `taef2-fp16.asft` (5.1 MiB Tiny AutoEncoder for Flux.2)

---

## 1. In-App GEMM Micro-Benchmark Baseline (QCS8550, `256 × 4608 × 4608`, Q4)

| Backend | Latency | Measured Throughput ($G$) |
|---|---:|---:|
| **Qualcomm Hexagon V73 NPU (QNN HTP)** | `5.61 ms` | **`1,936.35 GFLOPS`** |
| **Hybrid 3-Way (`NPU + GPU + CPU`)** | — | **`1,709.73 GFLOPS`** *(effective concurrent)* |
| **OpenCL W4A16 (Adreno 740)** | `42.13 ms` | **`258.02 GFLOPS`** |
| **Vulkan 1.3 W4A8 (`OpSDot` / `dp4a`)** | `45.78 ms` | **`237.46 GFLOPS`** |
| **Vulkan W4A16** | `170.30 ms` | **`63.84 GFLOPS`** |
| **ARM64 NEON CPU (8 threads)** | `227.96 ms` | **`47.69 GFLOPS`** |

---

## 2. 15 Diverse Scenes Across Different Resolutions (`W × H`, T2I, 2 Steps + TAEF2)

| # | Scene | Resolution | Megapixels | $N_{\text{tot}}$ | TE (s) | DiT (s) | TAEF2 (s) | **Total** | Peak RSS | Output |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 01 | Espresso & Croissant | `256×256` | `0.066` | `301` | `32.7` | `114.0` | `1.77` | **`2m 28s`** (`148.5s`) | `742.7 MiB` | [01_espresso_latte_256x256.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/01_espresso_latte_256x256.png) |
| 02 | Shiba Inu in Tokyo Park | `320×320` | `0.102` | `451` | `36.3` | `130.0` | `2.57` | **`2m 49s`** (`168.9s`) | `772.6 MiB` | [02_shiba_park_320x320.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/02_shiba_park_320x320.png) |
| 03 | Kyoto Fushimi Inari | `512×320` | `0.164` | `688` | `34.9` | `154.7` | `4.67` | **`3m 14s`** (`194.3s`) | `824.3 MiB` | [03_kyoto_shrine_512x320.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/03_kyoto_shrine_512x320.png) |
| 04 | Conservatory Violinist | `384×512` | `0.197` | `820` | `37.8` | `172.0` | `5.80` | **`3m 36s`** (`215.6s`) | `855.6 MiB` | [04_violinist_portrait_384x512.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/04_violinist_portrait_384x512.png) |
| 05 | Santorini Blue Domes | `512×512` | `0.262` | `1,074` | `36.7` | `209.7` | `8.00` | **`4m 14s`** (`254.4s`) | `914.5 MiB` | [05_santorini_blue_512x512.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/05_santorini_blue_512x512.png) |
| 06 | Japanese Tonkotsu Ramen | `640×480` | `0.307` | `1,257` | `41.5` | `242.0` | `9.61` | **`4m 53s`** (`293.1s`) | `947.0 MiB` | [06_ramen_shop_640x480.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/06_ramen_shop_640x480.png) |
| 07 | Paris Boulevard Fashion | `480×640` | `0.307` | `1,251` | `37.9` | `240.8` | `9.75` | **`4m 48s`** (`288.4s`) | `944.9 MiB` | [07_paris_cafe_girl_480x640.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/07_paris_cafe_girl_480x640.png) |
| 08 | Mt. Fuji & Sakura | `768×512` | `0.393` | `1,590` | `39.8` | `293.8` | `14.25` | **`5m 48s`** (`347.8s`) | `1,017.9 MiB` | [08_fuji_sakura_768x512.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/08_fuji_sakura_768x512.png) |
| 09 | Seoul Hanbok Palace | `512×768` | `0.393` | `1,593` | `41.8` | `294.5` | `14.14` | **`5m 50s`** (`350.4s`) | `1,018.9 MiB` | [09_hanbok_palace_512x768.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/09_hanbok_palace_512x768.png) |
| 10 | Amalfi Coast Panorama | `960×544` | `0.522` | `2,088` | `35.9` | `377.7` | `21.10` | **`7m 15s`** (`434.7s`) | `1,159.4 MiB` | [10_amalfi_coast_960x544.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/10_amalfi_coast_960x544.png) |
| 11 | Shinjuku Neon Portrait | `544×960` | `0.522` | `2,095` | `40.4` | `379.6` | `21.24` | **`7m 21s`** (`441.2s`) | `1,159.5 MiB` | [11_cyber_shinjuku_544x960.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/11_cyber_shinjuku_544x960.png) |
| 12 | Autumn Hallstatt Lake | `832×640` | `0.532` | `2,124` | `33.6` | `384.7` | `21.98` | **`7m 20s`** (`440.3s`) | `1,173.9 MiB` | [12_autumn_hallstatt_832x640.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/12_autumn_hallstatt_832x640.png) |
| 13 | Taipei 101 Sunset | `1024×576` | `0.590` | `2,354` | `37.2` | `426.7` | `25.62` | **`8m 10s`** (`489.5s`) | `1,243.0 MiB` | [13_taipei_sunset_1024x576.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/13_taipei_sunset_1024x576.png) |
| 14 | Iceland Skogafoss | `1024×768` | `0.786` | `3,125` | `39.2` | `568.5` | `41.25` | **`10m 49s`** (`648.9s`) | `1,518.3 MiB` | [14_iceland_waterfall_1024x768.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/14_iceland_waterfall_1024x768.png) |
| 15 | Classic Library Scholar | `1024×1024` | `1.049` | `4,153` | `42.0` | `789.7` | `58.70` | **`14m 50s`** (`890.4s`) | `1,879.5 MiB` | [15_library_scholar_1024x1024.png](file:///Users/scsonic/Documents/libIdeogram/outputs/scenes/15_library_scholar_1024x1024.png) |

### Additional `768×1344` HD Miku Cosplay Set (T2I + 4 I2I Edits)

| Task | Resolution | Mode | $N_{\text{tot}}$ | TE (s) | DiT (s) | TAEF2 (s) | **Total** | Peak RSS | Output |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Miku Base Cosplay | `768×1344` | T2I | `4,181` | `93.5` | `791.4` | `57.5` | **`15m 42s`** | `1,856.1 MiB` | [miku_hd_01_base_768x1344.png](file:///Users/scsonic/Documents/libIdeogram/outputs/miku_hd_01_base_768x1344.png) |
| Miku Kimono | `768×1344` | I2I | `5,136` | `115.2` | `1012.8` | `57.3` | **`19m 45s`** | `1,900.7 MiB` | [miku_hd_02_kimono_768x1344.png](file:///Users/scsonic/Documents/libIdeogram/outputs/miku_hd_02_kimono_768x1344.png) |
| Miku Streetwear | `768×1344` | I2I | `5,136` | `119.4` | `1015.1` | `57.4` | **`19m 52s`** | `1,902.9 MiB` | [miku_hd_03_streetwear_768x1344.png](file:///Users/scsonic/Documents/libIdeogram/outputs/miku_hd_03_streetwear_768x1344.png) |
| Miku Evening Gown | `768×1344` | I2I | `5,131` | `114.5` | `1011.4` | `57.5` | **`19m 43s`** | `1,902.4 MiB` | [miku_hd_04_gown_768x1344.png](file:///Users/scsonic/Documents/libIdeogram/outputs/miku_hd_04_gown_768x1344.png) |
| Miku Striped Bikini | `768×1344` | I2I | `5,150` | `120.6` | `1012.3` | `57.3` | **`19m 50s`** | `1,904.3 MiB` | [miku_hd_05_bikini_768x1344.png](file:///Users/scsonic/Documents/libIdeogram/outputs/miku_hd_05_bikini_768x1344.png) |

---

## 3. Physics-Based + Fitted Runtime Estimation Formula

### Token & Pixel Counts
Given output resolution $(W, H)$, inference steps $S$, prompt token length $N_{\text{txt}}$ (estimated as $\approx \text{chars}/4 + 12$):

$$N_{\text{img}} = \frac{W}{16} \cdot \frac{H}{16}, \qquad N_{\text{ref}} = \begin{cases} \frac{W}{32} \cdot \frac{H}{32} & \text{if I2I} \\ 0 & \text{if T2I} \end{cases}, \qquad N_{\text{tot}} = N_{\text{txt}} + N_{\text{ref}} + N_{\text{img}}$$

$$\text{MP} = \frac{W \cdot H}{10^6}$$

### Calibration from In-App GEMM Benchmark
Using the device's measured in-app GEMM benchmark throughput (compared against the QCS8550 reference $G_{\text{hyb,ref}} = 1709.7\text{ GFLOPS}$, $G_{\text{gpu,ref}} = 258.0\text{ GFLOPS}$, $G_{\text{cpu,ref}} = 47.7\text{ GFLOPS}$):

1. **Text Encoder ($T_{\text{TE}}$, runs on CPU NEON)**:
   $$T_{\text{TE}} = \left(\frac{G_{\text{cpu,ref}}}{G_{\text{cpu}}}\right) \cdot k_{\text{te}} \cdot (8.28 + 0.574 \cdot N_{\text{txt}}) + T_{\text{ref\_enc}}$$
   where $k_{\text{te}} = 1.0$ for Qwen3-VL-8B and $k_{\text{te}} \approx 0.54$ for Qwen3-VL-4B + Projector, and $T_{\text{ref\_enc}} \approx 0.45 \cdot T_{\text{VAE}}$ when I2I is active.

2. **DiT Denoising ($T_{\text{DiT}}$, $R^2 = 0.99984$, MAPE $= 1.17\%$ across all 17 data points)**:
   $$T_{\text{DiT}} = S \cdot \left[ T_{\text{io}} + \left(\frac{G_{\text{hyb,ref}}}{G_{\text{eff}}}\right)^{0.65} \cdot 0.06147 \cdot N_{\text{tot}} + \left(\frac{G_{\text{gpu,ref}}}{G_{\text{attn}}}\right) \cdot 5.969 \times 10^{-6} \cdot N_{\text{tot}}^2 \right]$$
   - $T_{\text{io}} = 34.35\text{ s/step}$ (34-layer `5.55 GiB` ASFT streaming I/O + per-layer norm/AdaLN overhead)
   - $G_{\text{eff}}$ is the measured GEMM benchmark GFLOPS of the **selected backend** (with exponent $0.65$ accounting for memory-bandwidth + LUT/host overhead on non-ideal scaling)
   - $G_{\text{attn}}$ is the active GPU GFLOPS (OpenCL/Vulkan; or $G_{\text{cpu}}$ if CPU-only)

3. **VAE Decode ($T_{\text{VAE}}$, runs on CPU NEON)**:
   $$T_{\text{VAE}} = \left(\frac{G_{\text{cpu,ref}}}{G_{\text{cpu}}}\right) \cdot \begin{cases} 24.0 \cdot \text{MP} + 32.0 \cdot \text{MP}^{1.6} & \text{if TAEF2 Tiny VAE} \\ 575.0 \cdot \text{MP} & \text{if Full Flux.2 VAE} \end{cases}$$

4. **Total Estimated Generation Time**:
   $$T_{\text{total}} = T_{\text{TE}} + T_{\text{DiT}} + T_{\text{VAE}}$$

### Fit Accuracy Across All 15 Scenes
- **DiT Per-Step $R^2$**: **`0.999839`** (MAPE **`1.17%`**)
- **End-to-End 15-Scene Total MAPE**: **`1.19%`** (e.g., `1024×576`: actual `489.5s` vs predicted `489.6s`, error `+0.01%`; `1024×768`: actual `648.9s` vs predicted `648.4s`, error `-0.07%`).

---

## 4. Integration into `libIdeogram` & Demo App UI
- Implemented `IdeogramEngine.BenchmarkStats`, `IdeogramEngine.TimeEstimate`, `IdeogramEngine.parseBenchmarkStats(report)`, and `IdeogramEngine.estimateGenerationTime(...)` in [`IdeogramEngine.java`](file:///Users/scsonic/Documents/libIdeogram/ideogram/src/main/java/com/scsonic/ideogram/IdeogramEngine.java).
- Wired live estimation into [`MainActivity.java`](file:///Users/scsonic/Documents/libIdeogram/example/src/main/java/com/scsonic/ideogram/example/MainActivity.java) (`tvEstimate` in [`activity_main.xml`](file:///Users/scsonic/Documents/libIdeogram/example/src/main/res/layout/activity_main.xml)): automatically recalculates and displays the predicted time whenever the user changes **Resolution**, **Steps**, **Backend**, **Text Encoder**, **I2I Reference Image**, or runs the **In-App GEMM Benchmark**.
