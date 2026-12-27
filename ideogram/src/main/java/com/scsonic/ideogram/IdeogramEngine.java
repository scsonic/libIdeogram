package com.scsonic.ideogram;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;

import java.io.Closeable;
import java.io.File;
import java.util.ArrayList;
import java.util.List;

/**
 * Public Android library API for running Ideogram 4.6 DMD2 2-step on-device
 * across OpenCL, Vulkan (W4A16 & W4A8 dp4a), Qualcomm NPU (QNN HTP), and CPU NEON.
 * Supports both Qwen3-VL-4B (+ 13-tap 4B->8B Ridge projector, low RAM) and native Qwen3-VL-8B.
 */
public class IdeogramEngine implements Closeable {

    public enum Backend {
        AUTO(0, "Auto (Fastest)"),
        HYBRID(5, "Hybrid (NPU+GPU+CPU)"),
        OPENCL(2, "OpenCL GPU"),
        VULKAN(3, "Vulkan Compute"),
        QNN_NPU(4, "Qualcomm NPU (QNN HTP)"),
        CPU(1, "CPU (NEON)");

        public final int id;
        public final String label;

        Backend(int id, String label) {
            this.id = id;
            this.label = label;
        }

        public static Backend fromId(int id) {
            for (Backend b : values()) if (b.id == id) return b;
            return AUTO;
        }
    }

    public static class DeviceCapabilities {
        public final boolean hasNpu;
        public final boolean hasOpenCL;
        public final boolean hasVulkan;
        public final boolean hasVulkanSdot;
        public final Backend recommended;
        public final String summary;

        DeviceCapabilities(boolean hasNpu, boolean hasOpenCL, boolean hasVulkan,
                           boolean hasVulkanSdot, Backend recommended, String summary) {
            this.hasNpu = hasNpu;
            this.hasOpenCL = hasOpenCL;
            this.hasVulkan = hasVulkan;
            this.hasVulkanSdot = hasVulkanSdot;
            this.recommended = recommended;
            this.summary = summary;
        }
    }

    public enum TextEncoder {
        AUTO(0, "TE: Auto (Prefer 4B Low-RAM)"),
        TE_4B(1, "TE: Qwen3-VL-4B + Projector (Low RAM)"),
        TE_8B(2, "TE: Qwen3-VL-8B Native");

        public final int id;
        public final String label;

        TextEncoder(int id, String label) {
            this.id = id;
            this.label = label;
        }
    }

    public static class Options {
        public Backend backend = Backend.AUTO;
        public TextEncoder textEncoder = TextEncoder.AUTO;
        public boolean vulkanW4A8 = true;
        public String qnnLibDir = "";
    }

    public interface ProgressListener {
        void onProgress(int percent, String stage);
    }

    public static class Result {
        public final Bitmap bitmap;
        public final File pngFile;
        public final String summary;

        Result(Bitmap bitmap, File pngFile, String summary) {
            this.bitmap = bitmap;
            this.pngFile = pngFile;
            this.summary = summary;
        }
    }

    public static final String[] CORE_FILES = {
        "ideogram-4.6-dmd2-2step-q4.asft",
        "flux2-vae-fp16.asft",
        "tokenizer.json"
    };

    public static final String[] TE_4B_FILES = {
        "qwen3-vl-4b-text-q4.asft",
        "proj_4b_to_8b_13tap.bin"
    };

    public static final String[] TE_8B_FILES = {
        "qwen3-vl-8b-text-q4.asft"
    };

    private long handle = 0;
    private final Options options;

    private static List<String> missingIn(File dir, String[] files) {
        List<String> missing = new ArrayList<>();
        for (String name : files) {
            File f = new File(dir, name);
            if (!f.exists() || f.length() == 0) missing.add(name);
        }
        return missing;
    }

    public static boolean hasCoreModels(File modelDir) { return missingIn(modelDir, CORE_FILES).isEmpty(); }
    public static boolean hasTe4B(File modelDir) { return missingIn(modelDir, TE_4B_FILES).isEmpty(); }
    public static boolean hasTe8B(File modelDir) { return missingIn(modelDir, TE_8B_FILES).isEmpty(); }

    public static List<String> missingModelFiles(File modelDir, TextEncoder teMode) {
        List<String> missing = missingIn(modelDir, CORE_FILES);
        if (teMode == TextEncoder.TE_4B) {
            missing.addAll(missingIn(modelDir, TE_4B_FILES));
        } else if (teMode == TextEncoder.TE_8B) {
            missing.addAll(missingIn(modelDir, TE_8B_FILES));
        } else {
            if (!hasTe4B(modelDir) && !hasTe8B(modelDir)) {
                missing.addAll(missingIn(modelDir, TE_4B_FILES));
            }
        }
        return missing;
    }

    public static List<String> missingModelFiles(File modelDir) {
        return missingModelFiles(modelDir, TextEncoder.AUTO);
    }

    public static String detectEnvironment(String qnnLibDir) {
        return IdeogramNative.nativeDetectEnvironment(qnnLibDir == null ? "" : qnnLibDir);
    }

    public static DeviceCapabilities probeCapabilities(String qnnLibDir) {
        String raw = IdeogramNative.nativeProbeCapabilities(qnnLibDir == null ? "" : qnnLibDir);
        boolean npu = false, cl = false, vk = false, sdot = false;
        Backend rec = Backend.AUTO;
        String summary = raw;
        int sumIdx = raw.indexOf("|summary=");
        String meta = (sumIdx >= 0) ? raw.substring(0, sumIdx) : raw;
        if (sumIdx >= 0) summary = raw.substring(sumIdx + 9);
        for (String kv : meta.split("\\|")) {
            if (kv.equals("npu=1")) npu = true;
            else if (kv.equals("opencl=1")) cl = true;
            else if (kv.equals("vulkan=1")) vk = true;
            else if (kv.equals("sdot=1")) sdot = true;
            else if (kv.startsWith("rec=")) {
                try { rec = Backend.fromId(Integer.parseInt(kv.substring(4))); } catch (Exception ignored) {}
            }
        }
        return new DeviceCapabilities(npu, cl, vk, sdot, rec, summary);
    }

    public static String runBenchmark(String qnnLibDir) {
        return IdeogramNative.nativeRunBenchmark(qnnLibDir == null ? "" : qnnLibDir, 256, 4608, 4608);
    }

    /** Parsed GFLOPS throughput from the in-app GEMM micro-benchmark (256x4608x4608, Q4). */
    public static class BenchmarkStats {
        public double cpuGflops = 47.7;
        public double openclGflops = 258.0;
        public double vulkanW4A16Gflops = 63.8;
        public double vulkanW4A8Gflops = 237.5;
        public double npuGflops = 0.0;
        public double hybridGflops = 0.0;
        public Backend recommended = Backend.AUTO;
        public boolean measured = false;

        public double effectiveGflops(Backend backend, boolean vulkanW4A8) {
            switch (backend) {
                case CPU: return Math.max(10.0, cpuGflops);
                case OPENCL: return Math.max(20.0, openclGflops > 0 ? openclGflops : cpuGflops);
                case VULKAN: {
                    double vk = vulkanW4A8 && vulkanW4A8Gflops > 0 ? vulkanW4A8Gflops : vulkanW4A16Gflops;
                    return Math.max(20.0, vk > 0 ? vk : cpuGflops);
                }
                case QNN_NPU: return Math.max(50.0, npuGflops > 0 ? npuGflops : openclGflops);
                case HYBRID: {
                    if (hybridGflops > 0) return hybridGflops;
                    double gpu = Math.max(openclGflops, vulkanW4A8Gflops);
                    return (npuGflops > 0 && gpu > 0)
                            ? (npuGflops * 0.75 + gpu * 0.85 + cpuGflops * 0.80)
                            : Math.max(gpu + cpuGflops * 0.85, cpuGflops);
                }
                case AUTO:
                default:
                    if (recommended != Backend.AUTO) return effectiveGflops(recommended, vulkanW4A8);
                    return effectiveGflops(hybridGflops > 0 ? Backend.HYBRID : Backend.OPENCL, vulkanW4A8);
            }
        }
    }

    /** Breakdown of predicted on-device generation latency in seconds. */
    public static class TimeEstimate {
        public final double teSec;
        public final double ditSec;
        public final double vaeSec;
        public final double totalSec;
        public final double usedGflops;
        public final boolean calibrated;

        TimeEstimate(double teSec, double ditSec, double vaeSec, double usedGflops, boolean calibrated) {
            this.teSec = teSec;
            this.ditSec = ditSec;
            this.vaeSec = vaeSec;
            this.totalSec = teSec + ditSec + vaeSec;
            this.usedGflops = usedGflops;
            this.calibrated = calibrated;
        }

        public static String formatDuration(double sec) {
            int s = Math.max(1, (int) Math.round(sec));
            int m = s / 60;
            int r = s % 60;
            return m > 0 ? String.format("%dm %02ds", m, r) : String.format("%ds", r);
        }

        public String formatSummary() {
            String src = calibrated ? String.format("bench %.0f GFLOPS", usedGflops) : "default profile";
            return String.format("Est. Time: ~%s (TE %s + DiT %s + VAE %s) · %s",
                    formatDuration(totalSec), formatDuration(teSec),
                    formatDuration(ditSec), formatDuration(vaeSec), src);
        }
    }

    private static double parseGflopsFromLine(String line) {
        int idx = line.indexOf("GFLOPS");
        if (idx < 0) return 0.0;
        String before = line.substring(0, idx).trim();
        int sp = before.lastIndexOf(' ');
        String num = (sp >= 0) ? before.substring(sp + 1) : before;
        try { return Double.parseDouble(num); } catch (Exception e) { return 0.0; }
    }

    /** Parses the text report returned by {@link #runBenchmark(String)} into structured GFLOPS stats. */
    public static BenchmarkStats parseBenchmarkStats(String report) {
        BenchmarkStats st = new BenchmarkStats();
        if (report == null) return st;
        for (String line : report.split("\n")) {
            if (line.startsWith("[CPU NEON W4A16]")) {
                double g = parseGflopsFromLine(line); if (g > 0) st.cpuGflops = g;
            } else if (line.startsWith("[OpenCL W4A16]")) {
                double g = parseGflopsFromLine(line); if (g > 0) st.openclGflops = g;
            } else if (line.startsWith("[Vulkan W4A16]")) {
                double g = parseGflopsFromLine(line); if (g > 0) st.vulkanW4A16Gflops = g;
            } else if (line.startsWith("[Vulkan 1.3 W4A8 dp4a]")) {
                double g = parseGflopsFromLine(line); if (g > 0) st.vulkanW4A8Gflops = g;
            } else if (line.startsWith("[Qualcomm NPU QNN HTP]")) {
                double g = parseGflopsFromLine(line); if (g > 0) st.npuGflops = g;
            } else if (line.startsWith("[Hybrid")) {
                double g = parseGflopsFromLine(line); if (g > 0) st.hybridGflops = g;
            } else if (line.startsWith("RECOMMENDED=")) {
                String[] parts = line.substring(12).split("\\|");
                if (parts.length >= 1) {
                    try { st.recommended = Backend.fromId(Integer.parseInt(parts[0].trim())); } catch (Exception ignored) {}
                }
            }
        }
        st.measured = true;
        return st;
    }

    /**
     * Estimates on-device Ideogram 4.6 generation time using the in-app GEMM benchmark GFLOPS
     * and resolution (W x H), fitted across 17 QCS8550 benchmarks (R^2 = 0.99984, MAPE = 1.19%).
     */
    public static TimeEstimate estimateGenerationTime(
            BenchmarkStats stats,
            Backend backend,
            boolean vulkanW4A8,
            TextEncoder teMode,
            int width,
            int height,
            int steps,
            int promptChars,
            boolean isI2I,
            boolean useTaef2) {
        BenchmarkStats s = (stats != null) ? stats : new BenchmarkStats();
        final double refHybG = 1709.73;
        final double refGpuG = 258.02;
        final double refCpuG = 47.69;

        double gEff = s.effectiveGflops(backend, vulkanW4A8);
        double gCpu = Math.max(10.0, s.cpuGflops);
        double gAttn = (backend == Backend.CPU)
                ? gCpu
                : Math.max(25.0, Math.max(s.openclGflops, vulkanW4A8 ? s.vulkanW4A8Gflops : s.vulkanW4A16Gflops));

        int nImg = (width / 16) * (height / 16);
        int nRef = isI2I ? ((width / 32) * (height / 32)) : 0;
        int nTxt = Math.max(16, (promptChars / 4) + 12);
        double nTot = nTxt + nRef + nImg;
        double mp = (width * (double) height) / 1_000_000.0;

        // 1. VAE decode (CPU NEON)
        double vaeBase = useTaef2
                ? (24.0 * mp + 32.0 * Math.pow(mp, 1.6))
                : (575.0 * mp);
        double vaeSec = (refCpuG / gCpu) * Math.max(1.0, vaeBase);

        // 2. Text Encoder (CPU NEON) + optional I2I reference encode
        double teFactor = (teMode == TextEncoder.TE_4B) ? 0.54 : 1.0;
        double teSec = (refCpuG / gCpu) * teFactor * (8.28 + 0.574 * nTxt)
                + (isI2I ? (0.45 * vaeSec) : 0.0);

        // 3. DiT denoising (fitted R^2 = 0.99984): IO + GEMM(N) + Attention(N^2)
        double ioPerStep = 34.35;
        double gemmScale = Math.pow(refHybG / gEff, 0.65);
        double attnScale = refGpuG / gAttn;
        double ditPerStep = ioPerStep
                + gemmScale * 0.06147 * nTot
                + attnScale * 5.969e-6 * nTot * nTot;
        double ditSec = Math.max(1, steps) * ditPerStep;

        return new TimeEstimate(teSec, ditSec, vaeSec, gEff, s.measured);
    }

    public IdeogramEngine(File modelDir, Options options) {
        this.options = (options != null) ? options : new Options();
        List<String> missing = missingModelFiles(modelDir, this.options.textEncoder);
        if (!missing.isEmpty()) {
            throw new IllegalStateException("Missing model files in " + modelDir + ": " + missing);
        }
        String qnnDir = this.options.qnnLibDir == null ? "" : this.options.qnnLibDir;
        this.handle = IdeogramNative.nativeCreate(
                modelDir.getAbsolutePath(), qnnDir, this.options.backend.id, this.options.textEncoder.id);
        if (this.handle == 0) {
            throw new RuntimeException("Failed to initialize IdeogramEngine from " + modelDir);
        }
    }

    public String getActiveBackend() {
        return handle != 0 ? IdeogramNative.nativeActiveBackend(handle) : "closed";
    }

    public Result generate(String prompt, int width, int height, int steps, long seed,
                           File outPng, ProgressListener listener) {
        return runInternal(prompt, null, width, height, steps, seed, outPng, listener);
    }

    public Result edit(String prompt, Bitmap reference, int width, int height, int steps, long seed,
                       File outPng, ProgressListener listener) {
        return runInternal(prompt, reference, width, height, steps, seed, outPng, listener);
    }

    private Result runInternal(String prompt, Bitmap refBmp, int width, int height, int steps, long seed,
                               File outPng, ProgressListener listener) {
        if (handle == 0) throw new IllegalStateException("IdeogramEngine is closed");
        byte[] refRgb = null;
        int refW = 0, refH = 0;
        if (refBmp != null) {
            refW = Math.max(32, (refBmp.getWidth() / 32) * 32);
            refH = Math.max(32, (refBmp.getHeight() / 32) * 32);
            Bitmap scaled = (refW == refBmp.getWidth() && refH == refBmp.getHeight())
                    ? refBmp : Bitmap.createScaledBitmap(refBmp, refW, refH, true);
            int[] px = new int[refW * refH];
            scaled.getPixels(px, 0, refW, 0, 0, refW, refH);
            refRgb = new byte[refW * refH * 3];
            for (int i = 0; i < px.length; i++) {
                int c = px[i];
                refRgb[3 * i + 0] = (byte) ((c >> 16) & 0xFF);
                refRgb[3 * i + 1] = (byte) ((c >> 8) & 0xFF);
                refRgb[3 * i + 2] = (byte) (c & 0xFF);
            }
        }
        IdeogramNative.NativeProgress np = (listener == null) ? null : listener::onProgress;
        String status = IdeogramNative.nativeGenerate(
                handle, prompt, width, height, steps, seed, options.vulkanW4A8,
                refRgb, refW, refH, outPng.getAbsolutePath(), np);
        if (status == null || !status.startsWith("OK|")) {
            throw new RuntimeException(status != null ? status : "Unknown generation error");
        }
        Bitmap bmp = BitmapFactory.decodeFile(outPng.getAbsolutePath());
        return new Result(bmp, outPng, status.substring(3));
    }

    @Override
    public synchronized void close() {
        if (handle != 0) {
            IdeogramNative.nativeDestroy(handle);
            handle = 0;
        }
    }
}
