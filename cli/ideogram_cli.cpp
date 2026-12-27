#include "gemm_bench.h"
#include "ideogram_pipeline.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static id46::ComputeBackend parseBackend(const std::string& s) {
    if (s == "cpu") return id46::ComputeBackend::CPU;
    if (s == "opencl" || s == "cl") return id46::ComputeBackend::OPENCL;
    if (s == "vulkan" || s == "vk") return id46::ComputeBackend::VULKAN;
    if (s == "npu" || s == "qnn" || s == "htp") return id46::ComputeBackend::QNN_NPU;
    if (s == "hybrid" || s == "tri") return id46::ComputeBackend::HYBRID;
    return id46::ComputeBackend::AUTO;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage:\n");
        printf("  %s bench [qnn_lib_dir] [M] [N] [K]\n", argv[0]);
        printf("  %s run <model_dir> <out.png> <prompt> [width] [height] [steps] [seed] [auto|hybrid|opencl|vulkan|npu|cpu] [qnn_lib_dir] [ref.rgb ref_w ref_h]\n", argv[0]);
        return 1;
    }

    std::string cmd = argv[1];
    if (cmd == "bench") {
        std::string qnn_dir = (argc >= 3) ? argv[2] : "/data/local/tmp/qnn";
        int M = (argc >= 4) ? std::atoi(argv[3]) : 256;
        int N = (argc >= 5) ? std::atoi(argv[4]) : 4608;
        int K = (argc >= 6) ? std::atoi(argv[5]) : 4608;
        std::string rep = id46::runBackendGemmBenchmark(qnn_dir, M, N, K);
        printf("%s\n", rep.c_str());
        return 0;
    }

    if (cmd == "run") {
        if (argc < 5) {
            fprintf(stderr, "Missing arguments for run\n");
            return 1;
        }
        std::string model_dir = argv[2];
        std::string out_png = argv[3];
        std::string prompt = argv[4];
        int width  = (argc >= 6) ? std::atoi(argv[5]) : 512;
        int height = (argc >= 7) ? std::atoi(argv[6]) : 512;
        int steps  = (argc >= 8) ? std::atoi(argv[7]) : 2;
        int64_t seed = (argc >= 9) ? std::atoll(argv[8]) : 42;
        id46::ComputeBackend backend = (argc >= 10) ? parseBackend(argv[9]) : id46::ComputeBackend::AUTO;
        std::string qnn_dir = (argc >= 11) ? argv[10] : "/data/local/tmp/qnn";

        id46::IdeogramPipeline pipe;
        pipe.setQnnLibDir(qnn_dir);
        if (!pipe.load(model_dir, backend, true)) {
            fprintf(stderr, "Failed to load Ideogram pipeline from %s\n", model_dir.c_str());
            return 2;
        }

        id46::GenerateParams p;
        p.prompt = prompt;
        p.width = width;
        p.height = height;
        p.steps = steps;
        p.seed = seed;
        p.backend = backend;

        std::vector<uint8_t> ref_rgb;
        if (argc >= 14) {
            std::string ref_path = argv[11];
            int rw = std::atoi(argv[12]);
            int rh = std::atoi(argv[13]);
            if (rw > 0 && rh > 0) {
                FILE* rf = std::fopen(ref_path.c_str(), "rb");
                if (!rf) {
                    fprintf(stderr, "Failed to open reference RGB: %s\n", ref_path.c_str());
                    return 2;
                }
                ref_rgb.resize((size_t)rw * rh * 3);
                if (std::fread(ref_rgb.data(), 1, ref_rgb.size(), rf) != ref_rgb.size()) {
                    fprintf(stderr, "Short read on reference RGB: %s\n", ref_path.c_str());
                    std::fclose(rf);
                    return 2;
                }
                std::fclose(rf);
                p.ref_rgb = ref_rgb.data();
                p.ref_width = rw;
                p.ref_height = rh;
                printf("Loaded reference RGB: %s (%dx%d)\n", ref_path.c_str(), rw, rh);
            }
        }

        auto res = pipe.generate(p, [](int pct, const std::string& stage) {
            printf("[%3d%%] %s\n", pct, stage.c_str());
            fflush(stdout);
        });
        if (!res.ok) {
            fprintf(stderr, "Generation failed: %s\n", res.error.c_str());
            return 3;
        }
        if (!id46::IdeogramPipeline::writePngRgb(out_png, res.rgb.data(), res.width, res.height)) {
            fprintf(stderr, "Failed to save %s\n", out_png.c_str());
            return 4;
        }
        printf("SUCCESS: %s (%dx%d)\n  backend=%s\n  TE=%.2fs  DiT=%.2fs  VAE=%.2fs  Total=%.2fs  PeakRSS=%.1f MiB\n",
               out_png.c_str(), res.width, res.height, res.backend_used.c_str(),
               res.te_ms / 1000.0, res.dit_ms / 1000.0, res.vae_ms / 1000.0, res.total_ms / 1000.0,
               res.peak_rss_mb);
        return 0;
    }

    fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
    return 1;
}
