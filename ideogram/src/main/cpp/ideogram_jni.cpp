#include <jni.h>
#include <android/log.h>
#include <string>
#include <vector>

#include "engine/gemm_bench.h"
#include "engine/ideogram_pipeline.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "IdeogramJNI", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "IdeogramJNI", __VA_ARGS__)

namespace {

static std::string jstrToStd(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out(c ? c : "");
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_scsonic_ideogram_IdeogramNative_nativeDetectEnvironment(
    JNIEnv* env, jclass, jstring jQnnDir) {
    auto info = id46::detectDeviceEnvironment(jstrToStd(env, jQnnDir));
    return env->NewStringUTF(info.summary.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_scsonic_ideogram_IdeogramNative_nativeProbeCapabilities(
    JNIEnv* env, jclass, jstring jQnnDir) {
    auto info = id46::detectDeviceEnvironment(jstrToStd(env, jQnnDir));
    int rec = (int)info.recommended;
    if (info.has_qnn_htp && info.has_opencl) rec = (int)id46::ComputeBackend::HYBRID;
    std::string out = "npu=" + std::string(info.has_qnn_htp ? "1" : "0") +
                      "|opencl=" + std::string(info.has_opencl ? "1" : "0") +
                      "|vulkan=" + std::string(info.has_vulkan ? "1" : "0") +
                      "|sdot=" + std::string(info.has_vulkan_sdot ? "1" : "0") +
                      "|rec=" + std::to_string(rec) +
                      "|summary=" + info.summary;
    return env->NewStringUTF(out.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_scsonic_ideogram_IdeogramNative_nativeRunBenchmark(
    JNIEnv* env, jclass, jstring jQnnDir, jint M, jint N, jint K) {
    std::string report = id46::runBackendGemmBenchmark(jstrToStd(env, jQnnDir), M, N, K);
    return env->NewStringUTF(report.c_str());
}

JNIEXPORT jlong JNICALL
Java_com_scsonic_ideogram_IdeogramNative_nativeCreate(
    JNIEnv* env, jclass, jstring jModelDir, jstring jQnnDir, jint backend, jint teMode) {
    auto* pipe = new id46::IdeogramPipeline();
    pipe->setQnnLibDir(jstrToStd(env, jQnnDir));
    if (!pipe->load(jstrToStd(env, jModelDir),
                    static_cast<id46::ComputeBackend>(backend),
                    true,
                    static_cast<id46::TextEncoderMode>(teMode))) {
        delete pipe;
        return 0;
    }
    return reinterpret_cast<jlong>(pipe);
}

JNIEXPORT void JNICALL
Java_com_scsonic_ideogram_IdeogramNative_nativeDestroy(
    JNIEnv*, jclass, jlong handle) {
    auto* pipe = reinterpret_cast<id46::IdeogramPipeline*>(handle);
    delete pipe;
}

JNIEXPORT jstring JNICALL
Java_com_scsonic_ideogram_IdeogramNative_nativeActiveBackend(
    JNIEnv* env, jclass, jlong handle) {
    auto* pipe = reinterpret_cast<id46::IdeogramPipeline*>(handle);
    if (!pipe) return env->NewStringUTF("none");
    return env->NewStringUTF(pipe->activeBackendName().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_scsonic_ideogram_IdeogramNative_nativeGenerate(
    JNIEnv* env, jclass, jlong handle,
    jstring jPrompt, jint width, jint height, jint steps, jlong seed,
    jboolean vulkanW4A8,
    jbyteArray jRefRgb, jint refW, jint refH,
    jstring jOutPngPath,
    jobject progressListener) {
    auto* pipe = reinterpret_cast<id46::IdeogramPipeline*>(handle);
    if (!pipe) return env->NewStringUTF("ERROR:Pipeline not initialized");

    id46::GenerateParams p;
    p.prompt = jstrToStd(env, jPrompt);
    p.width = width;
    p.height = height;
    p.steps = steps;
    p.seed = (int64_t)seed;
    p.vulkan_w4a8 = (vulkanW4A8 == JNI_TRUE);

    std::vector<uint8_t> ref_buf;
    if (jRefRgb != nullptr && refW > 0 && refH > 0) {
        jsize len = env->GetArrayLength(jRefRgb);
        ref_buf.resize((size_t)len);
        env->GetByteArrayRegion(jRefRgb, 0, len, reinterpret_cast<jbyte*>(ref_buf.data()));
        p.ref_rgb = ref_buf.data();
        p.ref_width = refW;
        p.ref_height = refH;
    }

    jmethodID onProg = nullptr;
    if (progressListener != nullptr) {
        jclass cls = env->GetObjectClass(progressListener);
        onProg = env->GetMethodID(cls, "onProgress", "(ILjava/lang/String;)V");
        env->DeleteLocalRef(cls);
    }

    auto res = pipe->generate(p, [&](int pct, const std::string& stage) {
        if (progressListener && onProg) {
            jstring js = env->NewStringUTF(stage.c_str());
            env->CallVoidMethod(progressListener, onProg, pct, js);
            env->DeleteLocalRef(js);
        }
    });

    if (!res.ok) {
        return env->NewStringUTF(("ERROR:" + res.error).c_str());
    }

    std::string outPath = jstrToStd(env, jOutPngPath);
    if (!id46::IdeogramPipeline::writePngRgb(outPath, res.rgb.data(), res.width, res.height)) {
        return env->NewStringUTF("ERROR:Failed to write output PNG");
    }

    char summary[512];
    std::snprintf(summary, sizeof(summary),
                  "OK|backend=%s|te=%.1fs|dit=%.1fs|vae=%.1fs|total=%.1fs|peak_rss=%.0fMiB",
                  res.backend_used.c_str(),
                  res.te_ms / 1000.0, res.dit_ms / 1000.0, res.vae_ms / 1000.0,
                  res.total_ms / 1000.0, res.peak_rss_mb);
    return env->NewStringUTF(summary);
}

}  // extern "C"
