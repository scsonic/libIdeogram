#include "qnn_htp_engine.h"
#include "cl_loader.h"
#include "vk_loader.h"

#include <QNN/QnnInterface.h>
#include <QNN/QnnOpDef.h>
#include <QNN/QnnTypes.h>
#include <QNN/HTP/QnnHtpDevice.h>
#include <QNN/HTP/QnnHtpPerfInfrastructure.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <sstream>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

namespace id46 {

namespace {

constexpr int kHmxTileM = 256;
constexpr int kHmxTileN = 512;

static bool preadAll(int fd, void* dst, size_t bytes, off_t offset) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = pread(fd, p + done, bytes - done, offset + static_cast<off_t>(done));
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

std::string getSysProp(const char* key) {
#if defined(__ANDROID__)
    char val[PROP_VALUE_MAX] = {};
    int len = __system_property_get(key, val);
    return len > 0 ? std::string(val, (size_t)len) : std::string();
#else
    (void)key;
    return std::string();
#endif
}

bool pathExists(const char* p) {
    struct stat st{};
    return stat(p, &st) == 0;
}

std::string toLower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return s;
}

void* openQnnHtpLib(const std::string& extraDir, std::string& loadedPath) {
    std::vector<std::string> candidates;
    if (!extraDir.empty()) candidates.push_back(extraDir + "/libQnnHtp.so");
    candidates.push_back("libQnnHtp.so");
    candidates.push_back("/data/local/tmp/qnn/libQnnHtp.so");
    candidates.push_back("/vendor/lib64/libQnnHtp.so");
    candidates.push_back("/system/vendor/lib64/libQnnHtp.so");

    std::string adsp;
    if (!extraDir.empty()) adsp += extraDir + ";";
    adsp += "/data/local/tmp/qnn;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/vendor/lib/rfsa/adsp";
    setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1);

    for (const auto& p : candidates) {
        void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (h) {
            loadedPath = p;
            return h;
        }
    }
    return nullptr;
}

static double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

DeviceEnvInfo detectDeviceEnvironment(const std::string& qnnLibDir) {
    DeviceEnvInfo info;
    info.soc_manufacturer = getSysProp("ro.soc.manufacturer");
    info.soc_model = getSysProp("ro.soc.model");
    info.platform = getSysProp("ro.board.platform");
    std::string hw = getSysProp("ro.hardware");

    std::string all = toLower(info.soc_manufacturer + " " + info.soc_model + " " + info.platform + " " + hw);
    info.is_qualcomm = (all.find("qti") != std::string::npos ||
                        all.find("qualcomm") != std::string::npos ||
                        all.find("qcom") != std::string::npos ||
                        all.find("snapdragon") != std::string::npos ||
                        all.find("kalama") != std::string::npos ||
                        all.find("pineapple") != std::string::npos ||
                        all.find("sun") != std::string::npos ||
                        all.find("qcs") != std::string::npos ||
                        all.find("sm8") != std::string::npos ||
                        all.find("sm7") != std::string::npos);

    info.has_cdsp_dev = pathExists("/dev/fastrpc-cdsp") ||
                        pathExists("/dev/adsprpc-smd") ||
                        pathExists("/dev/adsprpc-smd-secure");

    if (info.is_qualcomm || info.has_cdsp_dev) {
        std::string loaded;
        void* h = openQnnHtpLib(qnnLibDir, loaded);
        if (h) {
            using GetProvFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
            auto fn = reinterpret_cast<GetProvFn>(dlsym(h, "QnnInterface_getProviders"));
            if (fn) {
                const QnnInterface_t** provs = nullptr;
                uint32_t nprov = 0;
                if (fn(&provs, &nprov) == QNN_SUCCESS && nprov > 0) {
                    info.has_qnn_htp = true;
                    info.qnn_status = "Ready (" + loaded + ")";
                } else {
                    info.qnn_status = "libQnnHtp loaded but no HTP provider";
                }
            }
            dlclose(h);
        } else {
            info.qnn_status = "Qualcomm SoC detected (push QAIRT libQnnHtp.so + V73 Skel to enable NPU)";
        }
    } else {
        info.qnn_status = "Non-Qualcomm SoC (NPU disabled; using Vulkan/OpenCL)";
    }

    {
        ClEnv cl;
        if (cl.init(false)) {
            info.has_opencl = true;
            info.opencl_device = cl.device_name;
            cl.destroy();
        }
    }
    {
        VkEnv vk;
        if (vk.init(false)) {
            info.has_vulkan = true;
            info.has_vulkan_sdot = vk.has_int_dot_product;
            info.vulkan_device = vk.device_name;
            vk.destroy();
        }
    }

    if (info.is_qualcomm && info.has_opencl) info.recommended = ComputeBackend::OPENCL;
    else if (info.has_vulkan) info.recommended = ComputeBackend::VULKAN;
    else if (info.has_opencl) info.recommended = ComputeBackend::OPENCL;
    else info.recommended = ComputeBackend::CPU;

    std::ostringstream ss;
    ss << "SoC: " << (info.is_qualcomm ? "Qualcomm" : "Non-Qualcomm")
       << " (" << (info.soc_model.empty() ? info.platform : info.soc_model) << ")\n"
       << "NPU (QNN HTP): " << (info.has_qnn_htp ? "Available" : info.qnn_status) << "\n"
       << "OpenCL: " << (info.has_opencl ? info.opencl_device : "Unavailable")
       << " | Vulkan: " << (info.has_vulkan ? info.vulkan_device : "Unavailable")
       << (info.has_vulkan_sdot ? " (OpSDot W4A8)" : "");
    info.summary = ss.str();
    return info;
}

bool benchmarkGemmQnnHtpW4A16(const std::string& qnnLibDir,
                              const std::vector<uint16_t>& hX,
                              const std::vector<uint8_t>& hWq,
                              const std::vector<uint16_t>& hWsm,
                              int M, int N, int K,
                              int warmup, int iters,
                              double& out_ms, double& out_gflops,
                              std::vector<uint16_t>& out_Y,
                              std::string& out_info) {
    std::string loaded;
    void* lib = openQnnHtpLib(qnnLibDir, loaded);
    if (!lib) {
        out_info = "libQnnHtp.so not found";
        return false;
    }
    using GetProvFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
    auto getProviders = reinterpret_cast<GetProvFn>(dlsym(lib, "QnnInterface_getProviders"));
    const QnnInterface_t** provs = nullptr;
    uint32_t nprov = 0;
    if (!getProviders || getProviders(&provs, &nprov) != QNN_SUCCESS || nprov == 0) {
        out_info = "No QNN HTP provider";
        dlclose(lib);
        return false;
    }
    const auto& api = provs[0]->QNN_INTERFACE_VER_NAME;

    Qnn_BackendHandle_t backend = nullptr;
    Qnn_DeviceHandle_t device = nullptr;
    Qnn_ContextHandle_t ctx = nullptr;
    Qnn_GraphHandle_t graph = nullptr;
    auto cleanup = [&]() {
        if (ctx && api.contextFree) api.contextFree(ctx, nullptr);
        if (device && api.deviceFree) api.deviceFree(device);
        if (backend && api.backendFree) api.backendFree(backend);
        dlclose(lib);
    };

    if (api.backendCreate(nullptr, nullptr, &backend) != QNN_SUCCESS) {
        out_info = "QNN backendCreate failed"; cleanup(); return false;
    }
    if (api.deviceCreate) api.deviceCreate(nullptr, nullptr, &device);
    if (api.contextCreate(backend, device, nullptr, &ctx) != QNN_SUCCESS) {
        out_info = "QNN contextCreate failed"; cleanup(); return false;
    }
    if (api.graphCreate(ctx, "id46_gemm_w4a16", nullptr, &graph) != QNN_SUCCESS) {
        out_info = "QNN graphCreate failed"; cleanup(); return false;
    }

    const int nblocks = K / 32;
    std::vector<int8_t> w_s8((size_t)N * K);
    std::vector<Qnn_FloatScaleOffset_t> blk_so((size_t)N * nblocks);
    for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < nblocks; ++kb) {
            size_t so_idx = (size_t)kb * N + n;
            float sc = fp16ToF32(hWsm[2 * so_idx + 0]);
            float mn = fp16ToF32(hWsm[2 * so_idx + 1]);
            float off = (sc > 1e-8f) ? (8.0f - mn / sc) : 0.0f;
            blk_so[(size_t)n * nblocks + kb] = {sc, off};
            const uint8_t* qp = hWq.data() + so_idx * 16;
            int8_t* dst = w_s8.data() + (size_t)n * K + (size_t)kb * 32;
            for (int b = 0; b < 16; ++b) {
                dst[2 * b + 0] = (int8_t)((int)(qp[b] & 0xF) - 8);
                dst[2 * b + 1] = (int8_t)((int)(qp[b] >> 4) - 8);
            }
        }
    }

    uint32_t dimsA[4] = {1, 1, (uint32_t)M, (uint32_t)K};
    uint32_t dimsB[4] = {1, 1, (uint32_t)N, (uint32_t)K};
    uint32_t dimsY[4] = {1, 1, (uint32_t)M, (uint32_t)N};
    uint32_t blkSize[4] = {1, 1, 1, 32};

    Qnn_Tensor_t tA = QNN_TENSOR_INIT;
    tA.version = QNN_TENSOR_VERSION_1;
    tA.v1.name = "X"; tA.v1.type = QNN_TENSOR_TYPE_APP_WRITE;
    tA.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    tA.v1.dataType = QNN_DATATYPE_FLOAT_16;
    tA.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
    tA.v1.rank = 4; tA.v1.dimensions = dimsA;

    Qnn_Tensor_t tB = QNN_TENSOR_INIT;
    tB.version = QNN_TENSOR_VERSION_1;
    tB.v1.name = "W_q4"; tB.v1.type = QNN_TENSOR_TYPE_STATIC;
    tB.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    tB.v1.dataType = QNN_DATATYPE_SFIXED_POINT_8;
    tB.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
    tB.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK;
    tB.v1.quantizeParams.bwFloatBlockEncoding.bitwidth = 4;
    tB.v1.quantizeParams.bwFloatBlockEncoding.blockSize = blkSize;
    tB.v1.quantizeParams.bwFloatBlockEncoding.floatScaleOffset = blk_so.data();
    tB.v1.rank = 4; tB.v1.dimensions = dimsB;
    tB.v1.memType = QNN_TENSORMEMTYPE_RAW;
    tB.v1.clientBuf = {w_s8.data(), (uint32_t)w_s8.size()};

    Qnn_Tensor_t tY = QNN_TENSOR_INIT;
    tY.version = QNN_TENSOR_VERSION_1;
    tY.v1.name = "Y"; tY.v1.type = QNN_TENSOR_TYPE_APP_READ;
    tY.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    tY.v1.dataType = QNN_DATATYPE_FLOAT_16;
    tY.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
    tY.v1.rank = 4; tY.v1.dimensions = dimsY;

    if (api.tensorCreateGraphTensor(graph, &tA) != QNN_SUCCESS ||
        api.tensorCreateGraphTensor(graph, &tB) != QNN_SUCCESS ||
        api.tensorCreateGraphTensor(graph, &tY) != QNN_SUCCESS) {
        out_info = "QNN tensorCreateGraphTensor failed"; cleanup(); return false;
    }

    Qnn_Param_t pTrans1 = QNN_PARAM_INIT;
    pTrans1.paramType = QNN_PARAMTYPE_SCALAR;
    pTrans1.name = QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1;
    pTrans1.scalarParam.dataType = QNN_DATATYPE_BOOL_8;
    pTrans1.scalarParam.bool8Value = 1;

    Qnn_Tensor_t ins[2] = {tA, tB}, outs[1] = {tY};
    Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
    op.version = QNN_OPCONFIG_VERSION_1;
    op.v1.name = "matmul_w4a16"; op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
    op.v1.typeName = QNN_OP_MAT_MUL;
    op.v1.numOfParams = 1; op.v1.params = &pTrans1;
    op.v1.numOfInputs = 2; op.v1.inputTensors = ins;
    op.v1.numOfOutputs = 1; op.v1.outputTensors = outs;

    if (api.graphAddNode(graph, op) != QNN_SUCCESS ||
        api.graphFinalize(graph, nullptr, nullptr) != QNN_SUCCESS) {
        out_info = "QNN graphFinalize failed"; cleanup(); return false;
    }

    out_Y.resize((size_t)M * N);
    tA.v1.memType = QNN_TENSORMEMTYPE_RAW; tA.v1.clientBuf = {(void*)hX.data(), (uint32_t)(hX.size() * 2)};
    tY.v1.memType = QNN_TENSORMEMTYPE_RAW; tY.v1.clientBuf = {out_Y.data(), (uint32_t)(out_Y.size() * 2)};

    for (int i = 0; i < warmup; ++i) {
        if (api.graphExecute(graph, &tA, 1, &tY, 1, nullptr, nullptr) != QNN_SUCCESS) {
            out_info = "QNN warmup failed"; cleanup(); return false;
        }
    }
    double t0 = nowMs();
    for (int i = 0; i < iters; ++i) {
        if (api.graphExecute(graph, &tA, 1, &tY, 1, nullptr, nullptr) != QNN_SUCCESS) {
            out_info = "QNN execute failed"; cleanup(); return false;
        }
    }
    out_ms = (nowMs() - t0) / iters;
    out_gflops = (2.0 * (double)M * (double)N * (double)K) / (out_ms * 1e6);
    out_info = "Qualcomm Hexagon HTP W4A16";
    cleanup();
    return true;
}

// ---------------- Reusable Dynamic HMX Tiled MatMul on Qualcomm Hexagon HTP ----------------

bool QnnDitEngine::initQnnHmx(bool verbose) {
    std::string loaded;
    qnn_lib_ = openQnnHtpLib(qnn_lib_dir_, loaded);
    if (!qnn_lib_) return false;

    using GetProvFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
    auto getProviders = reinterpret_cast<GetProvFn>(dlsym(qnn_lib_, "QnnInterface_getProviders"));
    const QnnInterface_t** provs = nullptr;
    uint32_t nprov = 0;
    if (!getProviders || getProviders(&provs, &nprov) != QNN_SUCCESS || nprov == 0) {
        destroyQnnHmx();
        return false;
    }
    const auto* api = &provs[0]->QNN_INTERFACE_VER_NAME;
    qnn_api_ = api;

    Qnn_BackendHandle_t backend = nullptr;
    Qnn_DeviceHandle_t device = nullptr;
    Qnn_ContextHandle_t ctx = nullptr;
    if (api->backendCreate(nullptr, nullptr, &backend) != QNN_SUCCESS) { destroyQnnHmx(); return false; }
    qnn_backend_ = backend;
    if (api->deviceCreate) api->deviceCreate(nullptr, nullptr, &device);
    qnn_device_ = device;
    if (api->contextCreate(backend, device, nullptr, &ctx) != QNN_SUCCESS) { destroyQnnHmx(); return false; }
    qnn_ctx_ = ctx;

    auto buildHmxGraph = [&](const char* name, int K, void*& out_graph,
                             uint32_t& id_x, uint32_t& id_w, uint32_t& id_y) -> bool {
        Qnn_GraphHandle_t g = nullptr;
        if (api->graphCreate(ctx, name, nullptr, &g) != QNN_SUCCESS) return false;
        uint32_t dX[4] = {1, 1, (uint32_t)kHmxTileM, (uint32_t)K};
        uint32_t dW[4] = {1, 1, (uint32_t)kHmxTileN, (uint32_t)K};
        uint32_t dY[4] = {1, 1, (uint32_t)kHmxTileM, (uint32_t)kHmxTileN};

        Qnn_Tensor_t tX = QNN_TENSOR_INIT;
        tX.version = QNN_TENSOR_VERSION_1; tX.v1.name = "X";
        tX.v1.type = QNN_TENSOR_TYPE_APP_WRITE; tX.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        tX.v1.dataType = QNN_DATATYPE_FLOAT_16; tX.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
        tX.v1.rank = 4; tX.v1.dimensions = dX;

        Qnn_Tensor_t tW = QNN_TENSOR_INIT;
        tW.version = QNN_TENSOR_VERSION_1; tW.v1.name = "W";
        tW.v1.type = QNN_TENSOR_TYPE_APP_WRITE; tW.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        tW.v1.dataType = QNN_DATATYPE_FLOAT_16; tW.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
        tW.v1.rank = 4; tW.v1.dimensions = dW;

        Qnn_Tensor_t tY = QNN_TENSOR_INIT;
        tY.version = QNN_TENSOR_VERSION_1; tY.v1.name = "Y";
        tY.v1.type = QNN_TENSOR_TYPE_APP_READ; tY.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        tY.v1.dataType = QNN_DATATYPE_FLOAT_16; tY.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
        tY.v1.rank = 4; tY.v1.dimensions = dY;

        if (api->tensorCreateGraphTensor(g, &tX) != QNN_SUCCESS ||
            api->tensorCreateGraphTensor(g, &tW) != QNN_SUCCESS ||
            api->tensorCreateGraphTensor(g, &tY) != QNN_SUCCESS) return false;

        id_x = tX.v1.id; id_w = tW.v1.id; id_y = tY.v1.id;

        Qnn_Param_t pTrans1 = QNN_PARAM_INIT;
        pTrans1.paramType = QNN_PARAMTYPE_SCALAR;
        pTrans1.name = QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1;
        pTrans1.scalarParam.dataType = QNN_DATATYPE_BOOL_8;
        pTrans1.scalarParam.bool8Value = 1;

        Qnn_Tensor_t ins[2] = {tX, tW}, outs[1] = {tY};
        Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
        op.version = QNN_OPCONFIG_VERSION_1;
        op.v1.name = "hmx_mm"; op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
        op.v1.typeName = QNN_OP_MAT_MUL;
        op.v1.numOfParams = 1; op.v1.params = &pTrans1;
        op.v1.numOfInputs = 2; op.v1.inputTensors = ins;
        op.v1.numOfOutputs = 1; op.v1.outputTensors = outs;

        if (api->graphAddNode(g, op) != QNN_SUCCESS ||
            api->graphFinalize(g, nullptr, nullptr) != QNN_SUCCESS) return false;
        out_graph = g;
        return true;
    };

    double t0 = nowMs();
    if (!buildHmxGraph("hmx_mm_4608", 4608, qnn_graph_4608_, g4608_id_x_, g4608_id_w_, g4608_id_y_) ||
        !buildHmxGraph("hmx_mm_12288", 12288, qnn_graph_12288_, g12288_id_x_, g12288_id_w_, g12288_id_y_)) {
        destroyQnnHmx();
        return false;
    }
    if (verbose) {
        printf("[QnnDitEngine] Compiled 2 reusable Hexagon HTP HMX graphs (256x512x{4608,12288}) in %.1f ms\n",
               nowMs() - t0);
    }
    return true;
}

void QnnDitEngine::destroyQnnHmx() {
    if (qnn_api_) {
        const auto* api = static_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_api_);
        if (qnn_ctx_ && api->contextFree) api->contextFree(qnn_ctx_, nullptr);
        if (qnn_device_ && api->deviceFree) api->deviceFree(qnn_device_);
        if (qnn_backend_ && api->backendFree) api->backendFree(qnn_backend_);
    }
    qnn_graph_4608_ = qnn_graph_12288_ = nullptr;
    qnn_ctx_ = qnn_device_ = qnn_backend_ = nullptr;
    qnn_api_ = nullptr;
    if (qnn_lib_) { dlclose(qnn_lib_); qnn_lib_ = nullptr; }
    npu_ready_ = false;
}

bool QnnDitEngine::runHmxTileMatmul(const uint16_t* X_tile, const uint16_t* W_tile, uint16_t* Y_tile,
                                    int tile_m, int tile_n, int K) {
    const auto* api = static_cast<const QNN_INTERFACE_VER_TYPE*>(qnn_api_);
    Qnn_GraphHandle_t g = (K == 4608) ? qnn_graph_4608_ : qnn_graph_12288_;
    uint32_t id_x = (K == 4608) ? g4608_id_x_ : g12288_id_x_;
    uint32_t id_w = (K == 4608) ? g4608_id_w_ : g12288_id_w_;
    uint32_t id_y = (K == 4608) ? g4608_id_y_ : g12288_id_y_;

    uint32_t dX[4] = {1, 1, (uint32_t)tile_m, (uint32_t)K};
    uint32_t dW[4] = {1, 1, (uint32_t)tile_n, (uint32_t)K};
    uint32_t dY[4] = {1, 1, (uint32_t)tile_m, (uint32_t)tile_n};

    Qnn_Tensor_t ins[2] = {QNN_TENSOR_INIT, QNN_TENSOR_INIT};
    ins[0].version = QNN_TENSOR_VERSION_1; ins[0].v1.id = id_x; ins[0].v1.name = "X";
    ins[0].v1.type = QNN_TENSOR_TYPE_APP_WRITE; ins[0].v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    ins[0].v1.dataType = QNN_DATATYPE_FLOAT_16; ins[0].v1.rank = 4; ins[0].v1.dimensions = dX;
    ins[0].v1.memType = QNN_TENSORMEMTYPE_RAW;
    ins[0].v1.clientBuf = {(void*)X_tile, (uint32_t)((size_t)tile_m * K * 2)};

    ins[1].version = QNN_TENSOR_VERSION_1; ins[1].v1.id = id_w; ins[1].v1.name = "W";
    ins[1].v1.type = QNN_TENSOR_TYPE_APP_WRITE; ins[1].v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    ins[1].v1.dataType = QNN_DATATYPE_FLOAT_16; ins[1].v1.rank = 4; ins[1].v1.dimensions = dW;
    ins[1].v1.memType = QNN_TENSORMEMTYPE_RAW;
    ins[1].v1.clientBuf = {(void*)W_tile, (uint32_t)((size_t)tile_n * K * 2)};

    Qnn_Tensor_t out = QNN_TENSOR_INIT;
    out.version = QNN_TENSOR_VERSION_1; out.v1.id = id_y; out.v1.name = "Y";
    out.v1.type = QNN_TENSOR_TYPE_APP_READ; out.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    out.v1.dataType = QNN_DATATYPE_FLOAT_16; out.v1.rank = 4; out.v1.dimensions = dY;
    out.v1.memType = QNN_TENSORMEMTYPE_RAW;
    out.v1.clientBuf = {Y_tile, (uint32_t)((size_t)tile_m * tile_n * 2)};

    return api->graphExecute(g, ins, 2, &out, 1, nullptr, nullptr) == QNN_SUCCESS;
}

bool QnnDitEngine::gemmQ4ViaNpu(const uint16_t* X_fp16, const uint8_t* Wq, const uint16_t* Wsm,
                                uint16_t* Y_fp16, int M, int N, int K) {
    if (!npu_ready_ || (K != 4608 && K != 12288)) {
        CpuDitEngine::gemmQ4W4A16(X_fp16, Wq, Wsm, Y_fp16, M, N, K);
        return true;
    }
    const int nblocks = K / 32;
    std::vector<uint16_t> x_tile((size_t)kHmxTileM * K);
    std::vector<uint16_t> w_tile((size_t)kHmxTileN * K);
    std::vector<uint16_t> y_tile((size_t)kHmxTileM * kHmxTileN);

    for (int n0 = 0; n0 < N; n0 += kHmxTileN) {
        const int cur_n = std::min(kHmxTileN, N - n0);
        // Fast multi-threaded 16-entry LUT unpack of Q4 SoA -> FP16 [kHmxTileN, K]
        int nt = std::min(8, cur_n);
        std::vector<std::thread> pool;
        auto unpack = [&](int a, int b) {
            for (int tn = a; tn < b; ++tn) {
                int n = n0 + tn;
                uint16_t* dst_row = w_tile.data() + (size_t)tn * K;
                for (int kb = 0; kb < nblocks; ++kb) {
                    size_t idx = (size_t)kb * N + n;
                    float sc = fp16ToF32(Wsm[2 * idx + 0]);
                    float mn = fp16ToF32(Wsm[2 * idx + 1]);
                    uint16_t lut[16];
                    for (int q = 0; q < 16; ++q) lut[q] = f32ToFp16(sc * (float)q - mn);
                    const uint8_t* qp = Wq + idx * 16;
                    uint16_t* d = dst_row + kb * 32;
                    for (int i = 0; i < 16; ++i) {
                        d[2 * i + 0] = lut[qp[i] & 0xFu];
                        d[2 * i + 1] = lut[qp[i] >> 4];
                    }
                }
            }
        };
        int chunk = (cur_n + nt - 1) / nt;
        for (int t = 1; t < nt; ++t) {
            int s = t * chunk, e = std::min(cur_n, s + chunk);
            if (s < e) pool.emplace_back(unpack, s, e);
        }
        unpack(0, std::min(cur_n, chunk));
        for (auto& th : pool) th.join();
        if (cur_n < kHmxTileN) {
            std::memset(w_tile.data() + (size_t)cur_n * K, 0, (size_t)(kHmxTileN - cur_n) * K * 2);
        }

        for (int m0 = 0; m0 < M; m0 += kHmxTileM) {
            const int cur_m = std::min(kHmxTileM, M - m0);
            std::memcpy(x_tile.data(), X_fp16 + (size_t)m0 * K, (size_t)cur_m * K * 2);
            if (cur_m < kHmxTileM) {
                std::memset(x_tile.data() + (size_t)cur_m * K, 0, (size_t)(kHmxTileM - cur_m) * K * 2);
            }
            if (!runHmxTileMatmul(x_tile.data(), w_tile.data(), y_tile.data(), kHmxTileM, kHmxTileN, K)) {
                return false;
            }
            for (int tm = 0; tm < cur_m; ++tm) {
                std::memcpy(Y_fp16 + (size_t)(m0 + tm) * N + n0,
                            y_tile.data() + (size_t)tm * kHmxTileN,
                            (size_t)cur_n * 2);
            }
        }
    }
    return true;
}

bool QnnDitEngine::load(const std::string& asft_path, bool verbose) {
    unload();
    // Attempt real Qualcomm Hexagon HTP NPU initialization first
    if (initQnnHmx(verbose)) {
        if (cpu_eng_.load(asft_path, false)) {
            fd_ = open(asft_path.c_str(), O_RDONLY);
            if (fd_ >= 0 && preadAll(fd_, &hdr_, sizeof(FileHeader), 0)) {
                npu_ready_ = true;
                loaded_ = true;
                active_name_ = "Qualcomm Hexagon HTP NPU (HMX Tiled)";
                return true;
            }
        }
        destroyQnnHmx();
    }
    // Seamless fallback if QNN HTP unavailable (e.g. non-Qualcomm phone)
    if (cl_eng_.load(asft_path, verbose)) {
        fallback_ = ComputeBackend::OPENCL;
        active_name_ = "OpenCL (NPU fallback)";
        loaded_ = true;
        return true;
    }
    if (vk_eng_.load(asft_path, verbose)) {
        fallback_ = ComputeBackend::VULKAN;
        active_name_ = "Vulkan (NPU fallback)";
        loaded_ = true;
        return true;
    }
    if (cpu_eng_.load(asft_path, verbose)) {
        fallback_ = ComputeBackend::CPU;
        active_name_ = "CPU (NPU fallback)";
        loaded_ = true;
        return true;
    }
    return false;
}

void QnnDitEngine::unload() {
    destroyQnnHmx();
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
    cpu_eng_.unload();
    cl_eng_.unload();
    vk_eng_.unload();
    loaded_ = false;
    active_name_ = "none";
}

const FileHeader& QnnDitEngine::header() const {
    if (npu_ready_ || fallback_ == ComputeBackend::CPU) return cpu_eng_.header();
    if (fallback_ == ComputeBackend::OPENCL) return cl_eng_.header();
    return vk_eng_.header();
}

bool QnnDitEngine::projectTextCond(const float* llm_feats_f32, int l_text, std::vector<uint16_t>& out_fp16) {
    if (npu_ready_ || fallback_ == ComputeBackend::CPU) return cpu_eng_.projectTextCond(llm_feats_f32, l_text, out_fp16);
    if (fallback_ == ComputeBackend::OPENCL) return cl_eng_.projectTextCond(llm_feats_f32, l_text, out_fp16);
    return vk_eng_.projectTextCond(llm_feats_f32, l_text, out_fp16);
}

bool QnnDitEngine::projectRefCond(const float* ref_tokens_f32, int l_ref, std::vector<uint16_t>& out_fp16) {
    if (npu_ready_ || fallback_ == ComputeBackend::CPU) return cpu_eng_.projectRefCond(ref_tokens_f32, l_ref, out_fp16);
    if (fallback_ == ComputeBackend::OPENCL) return cl_eng_.projectRefCond(ref_tokens_f32, l_ref, out_fp16);
    return vk_eng_.projectRefCond(ref_tokens_f32, l_ref, out_fp16);
}

bool QnnDitEngine::runStep(const uint16_t* cond_h_fp16, int l_cond,
                           const float* z_img_f32, int l_img,
                           float t_val,
                           const float* rope_cos, const float* rope_sin,
                           std::vector<float>& velocity_f32,
                           StepTimings* timings,
                           std::function<void(int, int)> layer_cb) {
    if (!npu_ready_) {
        if (fallback_ == ComputeBackend::OPENCL)
            return cl_eng_.runStep(cond_h_fp16, l_cond, z_img_f32, l_img, t_val, rope_cos, rope_sin, velocity_f32, timings, layer_cb);
        if (fallback_ == ComputeBackend::VULKAN)
            return vk_eng_.runStep(cond_h_fp16, l_cond, z_img_f32, l_img, t_val, rope_cos, rope_sin, velocity_f32, timings, layer_cb);
        return cpu_eng_.runStep(cond_h_fp16, l_cond, z_img_f32, l_img, t_val, rope_cos, rope_sin, velocity_f32, timings, layer_cb);
    }

    // Full 34-layer streaming DiT with all 4 heavy linears (QKV, O, W13, W2) dispatched on Qualcomm Hexagon HTP NPU!
    double t_start = nowMs();
    double io_ms = 0.0;
    const int D = (int)hdr_.dim, H = (int)hdr_.heads, HD = (int)hdr_.head_dim;
    const int MLP = (int)hdr_.mlp_dim, AD = (int)hdr_.adaln_dim, IC = (int)hdr_.in_ch, R = (int)hdr_.lora_rank;
    const int L = l_cond + l_img;

    // Load global small weights for this step
    auto rdG = [&](int gi, void* dst, size_t nb) {
        return preadAll(fd_, dst, nb, (off_t)(hdr_.global_offset + hdr_.global_offsets[gi]));
    };
    std::vector<float> embed_img_ind(2 * D), ref_lat_ind(2 * D);
    std::vector<uint16_t> input_proj_w((size_t)D * IC), t_in_w((size_t)D * D), t_out_w((size_t)D * D),
                          adaln_w((size_t)AD * D), fin_ad_w((size_t)D * AD), fin_l_w((size_t)IC * D);
    std::vector<float> input_proj_b(D), t_in_b(D), t_out_b(D), adaln_b(AD), fin_ad_b(D), fin_l_b(IC);
    rdG(G_EMBED_IMG_IND, embed_img_ind.data(), embed_img_ind.size() * 4);
    rdG(G_REF_LAT_IND, ref_lat_ind.data(), ref_lat_ind.size() * 4);
    rdG(G_INPUT_PROJ_W, input_proj_w.data(), input_proj_w.size() * 2);
    rdG(G_INPUT_PROJ_B, input_proj_b.data(), input_proj_b.size() * 4);
    rdG(G_T_MLP_IN_W, t_in_w.data(), t_in_w.size() * 2);
    rdG(G_T_MLP_IN_B, t_in_b.data(), t_in_b.size() * 4);
    rdG(G_T_MLP_OUT_W, t_out_w.data(), t_out_w.size() * 2);
    rdG(G_T_MLP_OUT_B, t_out_b.data(), t_out_b.size() * 4);
    rdG(G_ADALN_PROJ_W, adaln_w.data(), adaln_w.size() * 2);
    rdG(G_ADALN_PROJ_B, adaln_b.data(), adaln_b.size() * 4);
    rdG(G_FINAL_ADALN_W, fin_ad_w.data(), fin_ad_w.size() * 2);
    rdG(G_FINAL_ADALN_B, fin_ad_b.data(), fin_ad_b.size() * 4);
    rdG(G_FINAL_LIN_W, fin_l_w.data(), fin_l_w.size() * 2);
    rdG(G_FINAL_LIN_B, fin_l_b.data(), fin_l_b.size() * 4);

    // Timestep embedding
    auto sin_f = buildSinusoidalEmbeddings(t_val, D);
    std::vector<uint16_t> t_sin(D), t_h1(D), t_cond(D), adaln_emb(AD), final_silu(AD);
    for (int i = 0; i < D; ++i) t_sin[i] = f32ToFp16(sin_f[i]);
    CpuDitEngine::gemmFp16(t_sin.data(), t_in_w.data(), t_in_b.data(), t_h1.data(), 1, D, D, D, 0, false);
    for (int i = 0; i < D; ++i) { float v = fp16ToF32(t_h1[i]); t_h1[i] = f32ToFp16(v / (1.0f + std::exp(-v))); }
    CpuDitEngine::gemmFp16(t_h1.data(), t_out_w.data(), t_out_b.data(), t_cond.data(), 1, D, D, D, 0, false);
    CpuDitEngine::gemmFp16(t_cond.data(), adaln_w.data(), adaln_b.data(), adaln_emb.data(), 1, AD, D, AD, 0, false);
    for (int i = 0; i < AD; ++i) {
        float v = fp16ToF32(adaln_emb[i]); float s1 = v / (1.0f + std::exp(-v));
        adaln_emb[i] = f32ToFp16(s1); final_silu[i] = f32ToFp16(s1 / (1.0f + std::exp(-s1)));
    }

    // Build H[L, D]
    std::vector<uint16_t> h((size_t)L * D);
    if (l_cond > 0) std::memcpy(h.data(), cond_h_fp16, (size_t)l_cond * D * 2);
    {
        std::vector<uint16_t> z_h((size_t)l_img * IC);
        for (size_t i = 0; i < z_h.size(); ++i) z_h[i] = f32ToFp16(z_img_f32[i]);
        uint16_t* h_img = h.data() + (size_t)l_cond * D;
        CpuDitEngine::gemmFp16(z_h.data(), input_proj_w.data(), input_proj_b.data(), h_img, l_img, D, IC, D, 0, false);
        for (int t = 0; t < l_img; ++t)
            for (int c = 0; c < D; ++c)
                h_img[(size_t)t * D + c] = f32ToFp16(fp16ToF32(h_img[(size_t)t * D + c]) + embed_img_ind[D + c] + ref_lat_ind[c]);
    }

    std::vector<uint8_t> lbuf(hdr_.layer_stride);
    std::vector<uint16_t> x_norm((size_t)L * D), qkv((size_t)L * 3 * D), attn_out((size_t)L * D),
                          proj_out((size_t)L * D), w13((size_t)L * 2 * MLP), swiglu((size_t)L * MLP),
                          lora_tmp((size_t)L * std::max(1, R));
    std::vector<float> mod(4 * D);

    for (uint32_t li = 0; li < hdr_.num_layers; ++li) {
        if (layer_cb) layer_cb((int)li, (int)hdr_.num_layers);
        double ti0 = nowMs();
        off_t loff = (off_t)(hdr_.layers_offset + (uint64_t)li * hdr_.layer_stride);
        if (!preadAll(fd_, lbuf.data(), hdr_.layer_stride, loff)) return false;
#if defined(__linux__) || defined(__ANDROID__)
        posix_fadvise(fd_, loff, (off_t)hdr_.layer_stride, POSIX_FADV_DONTNEED);
#endif
        io_ms += nowMs() - ti0;

        auto ptr = [&](int idx) -> const uint8_t* { return lbuf.data() + hdr_.layer_offsets[idx]; };
        const float* attn_n1 = (const float*)ptr(L_ATTN_NORM1);
        const float* attn_n2 = (const float*)ptr(L_ATTN_NORM2);
        const float* ffn_n1  = (const float*)ptr(L_FFN_NORM1);
        const float* ffn_n2  = (const float*)ptr(L_FFN_NORM2);
        const float* norm_q  = (const float*)ptr(L_NORM_Q);
        const float* norm_k  = (const float*)ptr(L_NORM_K);

        CpuDitEngine::gemmQ4W4A16F32(adaln_emb.data(), ptr(L_ADALN_Q), (const uint16_t*)ptr(L_ADALN_SM),
                                     (const float*)ptr(L_ADALN_B), mod.data(), 1, 4 * D, AD);
        const float* scale_msa = mod.data();
        float* tgate_msa       = mod.data() + D;
        const float* scale_mlp = mod.data() + 2 * D;
        float* tgate_mlp       = mod.data() + 3 * D;
        for (int c = 0; c < D; ++c) { tgate_msa[c] = std::tanh(tgate_msa[c]); tgate_mlp[c] = std::tanh(tgate_mlp[c]); }

        // RMSNorm + AdaLN
        for (int r = 0; r < L; ++r) {
            const uint16_t* hr = h.data() + (size_t)r * D;
            uint16_t* xr = x_norm.data() + (size_t)r * D;
            float ss = 0.0f;
            for (int c = 0; c < D; ++c) { float v = fp16ToF32(hr[c]); ss += v * v; }
            float inv = 1.0f / std::sqrt(ss / D + kBlockRmsEps);
            for (int c = 0; c < D; ++c) xr[c] = f32ToFp16(fp16ToF32(hr[c]) * inv * attn_n1[c] * (1.0f + scale_msa[c]));
        }

        // QKV on Hexagon HTP NPU!
        if (!gemmQ4ViaNpu(x_norm.data(), ptr(L_QKV_Q), (const uint16_t*)ptr(L_QKV_SM), qkv.data(), L, 3 * D, D)) return false;
        if (R > 0) {
            for (int qi = 0; qi < 3; ++qi) {
                int la_idx = L_Q_LA + qi * 2;
                CpuDitEngine::gemmFp16(x_norm.data(), (const uint16_t*)ptr(la_idx), nullptr, lora_tmp.data(), L, R, D, R, 0, false);
                CpuDitEngine::gemmFp16(lora_tmp.data(), (const uint16_t*)ptr(la_idx + 1), nullptr, qkv.data(), L, D, R, 3 * D, qi * D, true);
            }
        }

        // QK Norm + mRoPE
        const int half = HD / 2;
        for (int tok = 0; tok < L; ++tok) {
            const float* cs = rope_cos + (size_t)tok * half;
            const float* sn = rope_sin + (size_t)tok * half;
            for (int qk = 0; qk < 2; ++qk) {
                const float* nw = (qk == 0) ? norm_q : norm_k;
                for (int hd = 0; hd < H; ++hd) {
                    uint16_t* p = qkv.data() + (size_t)tok * (3 * D) + qk * D + hd * HD;
                    float ss = 0.0f;
                    for (int j = 0; j < HD; ++j) { float v = fp16ToF32(p[j]); ss += v * v; }
                    float inv = 1.0f / std::sqrt(ss / HD + kBlockRmsEps);
                    for (int j = 0; j < half; ++j) {
                        float x0 = fp16ToF32(p[j]) * inv * nw[j], x1 = fp16ToF32(p[j + half]) * inv * nw[j + half];
                        p[j] = f32ToFp16(x0 * cs[j] - x1 * sn[j]);
                        p[j + half] = f32ToFp16(x1 * cs[j] + x0 * sn[j]);
                    }
                }
            }
        }

        // Multi-threaded Bidirectional Attention
        const float attn_scale = 1.0f / std::sqrt((float)HD);
        std::vector<std::thread> attn_pool;
        int nt = std::min(8, H);
        auto runAttn = [&](int h0, int h1) {
            std::vector<float> scores(L), acc(HD);
            for (int hd = h0; hd < h1; ++hd) {
                for (int qt = 0; qt < L; ++qt) {
                    const uint16_t* qp = qkv.data() + (size_t)qt * (3 * D) + hd * HD;
                    float qf[256];
                    for (int j = 0; j < HD; ++j) qf[j] = fp16ToF32(qp[j]) * attn_scale;
                    float mx = -1e30f;
                    for (int kt = 0; kt < L; ++kt) {
                        const uint16_t* kp = qkv.data() + (size_t)kt * (3 * D) + D + hd * HD;
                        float s = 0.0f;
                        for (int j = 0; j < HD; ++j) s += qf[j] * fp16ToF32(kp[j]);
                        scores[kt] = s; if (s > mx) mx = s;
                    }
                    float se = 0.0f;
                    for (int kt = 0; kt < L; ++kt) { scores[kt] = std::exp(scores[kt] - mx); se += scores[kt]; }
                    float inv_e = 1.0f / se;
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    for (int kt = 0; kt < L; ++kt) {
                        float p = scores[kt] * inv_e;
                        const uint16_t* vp = qkv.data() + (size_t)kt * (3 * D) + 2 * D + hd * HD;
                        for (int j = 0; j < HD; ++j) acc[j] += p * fp16ToF32(vp[j]);
                    }
                    uint16_t* op = attn_out.data() + (size_t)qt * D + hd * HD;
                    for (int j = 0; j < HD; ++j) op[j] = f32ToFp16(acc[j]);
                }
            }
        };
        int hchunk = (H + nt - 1) / nt;
        for (int t = 1; t < nt; ++t) {
            int s = t * hchunk, e = std::min(H, s + hchunk);
            if (s < e) attn_pool.emplace_back(runAttn, s, e);
        }
        runAttn(0, std::min(H, hchunk));
        for (auto& th : attn_pool) th.join();

        // Output proj on Hexagon HTP NPU!
        if (!gemmQ4ViaNpu(attn_out.data(), ptr(L_O_Q), (const uint16_t*)ptr(L_O_SM), proj_out.data(), L, D, D)) return false;
        if (R > 0) {
            CpuDitEngine::gemmFp16(attn_out.data(), (const uint16_t*)ptr(L_O_LA), nullptr, lora_tmp.data(), L, R, D, R, 0, false);
            CpuDitEngine::gemmFp16(lora_tmp.data(), (const uint16_t*)ptr(L_O_LB), nullptr, proj_out.data(), L, D, R, D, 0, true);
        }
        for (int r = 0; r < L; ++r) {
            uint16_t* hr = h.data() + (size_t)r * D;
            const uint16_t* yr = proj_out.data() + (size_t)r * D;
            float ss = 0.0f; for (int c = 0; c < D; ++c) { float v = fp16ToF32(yr[c]); ss += v * v; }
            float inv = 1.0f / std::sqrt(ss / D + kBlockRmsEps);
            for (int c = 0; c < D; ++c) hr[c] = f32ToFp16(fp16ToF32(hr[c]) + (fp16ToF32(yr[c]) * inv * attn_n2[c]) * tgate_msa[c]);
        }

        // FFN W13 & W2 on Hexagon HTP NPU!
        for (int r = 0; r < L; ++r) {
            const uint16_t* hr = h.data() + (size_t)r * D;
            uint16_t* xr = x_norm.data() + (size_t)r * D;
            float ss = 0.0f; for (int c = 0; c < D; ++c) { float v = fp16ToF32(hr[c]); ss += v * v; }
            float inv = 1.0f / std::sqrt(ss / D + kBlockRmsEps);
            for (int c = 0; c < D; ++c) xr[c] = f32ToFp16(fp16ToF32(hr[c]) * inv * ffn_n1[c] * (1.0f + scale_mlp[c]));
        }
        if (!gemmQ4ViaNpu(x_norm.data(), ptr(L_W13_Q), (const uint16_t*)ptr(L_W13_SM), w13.data(), L, 2 * MLP, D)) return false;
        for (int r = 0; r < L; ++r) {
            const uint16_t* wr = w13.data() + (size_t)r * (2 * MLP);
            uint16_t* sr = swiglu.data() + (size_t)r * MLP;
            for (int c = 0; c < MLP; ++c) { float g = fp16ToF32(wr[c]); sr[c] = f32ToFp16((g / (1.0f + std::exp(-g))) * fp16ToF32(wr[MLP + c])); }
        }
        if (!gemmQ4ViaNpu(swiglu.data(), ptr(L_W2_Q), (const uint16_t*)ptr(L_W2_SM), proj_out.data(), L, D, MLP)) return false;
        for (int r = 0; r < L; ++r) {
            uint16_t* hr = h.data() + (size_t)r * D;
            const uint16_t* yr = proj_out.data() + (size_t)r * D;
            float ss = 0.0f; for (int c = 0; c < D; ++c) { float v = fp16ToF32(yr[c]); ss += v * v; }
            float inv = 1.0f / std::sqrt(ss / D + kBlockRmsEps);
            for (int c = 0; c < D; ++c) hr[c] = f32ToFp16(fp16ToF32(hr[c]) + (fp16ToF32(yr[c]) * inv * ffn_n2[c]) * tgate_mlp[c]);
        }
    }

    // Final LayerNorm + Linear
    std::vector<uint16_t> fin_scale_h(D);
    CpuDitEngine::gemmFp16(final_silu.data(), fin_ad_w.data(), fin_ad_b.data(), fin_scale_h.data(), 1, D, AD, D, 0, false);
    std::vector<float> fin_scale(D);
    for (int c = 0; c < D; ++c) fin_scale[c] = 1.0f + fp16ToF32(fin_scale_h[c]);

    std::vector<uint16_t> x_fin((size_t)l_img * D);
    for (int t = 0; t < l_img; ++t) {
        const uint16_t* hr = h.data() + (size_t)(l_cond + t) * D;
        double mean = 0.0; for (int c = 0; c < D; ++c) mean += fp16ToF32(hr[c]); mean /= D;
        double var = 0.0; for (int c = 0; c < D; ++c) { double d = fp16ToF32(hr[c]) - mean; var += d * d; }
        float inv = 1.0f / std::sqrt((float)(var / D) + kCondFinalEps);
        uint16_t* xr = x_fin.data() + (size_t)t * D;
        for (int c = 0; c < D; ++c) xr[c] = f32ToFp16((fp16ToF32(hr[c]) - (float)mean) * inv * fin_scale[c]);
    }
    velocity_f32.resize((size_t)l_img * IC);
    for (int t = 0; t < l_img; ++t) {
        const uint16_t* xr = x_fin.data() + (size_t)t * D;
        for (int n = 0; n < IC; ++n) {
            const uint16_t* wr = fin_l_w.data() + (size_t)n * D;
            float acc = fin_l_b[n];
            for (int k = 0; k < D; ++k) acc += fp16ToF32(xr[k]) * fp16ToF32(wr[k]);
            velocity_f32[(size_t)t * IC + n] = acc;
        }
    }

    if (timings) {
        timings->total_ms = nowMs() - t_start;
        timings->io_ms = io_ms;
        timings->compute_ms = std::max(0.0, timings->total_ms - io_ms);
        readMemoryMB(timings->cur_rss_mb, timings->peak_rss_mb);
    }
    return true;
}

}  // namespace id46
