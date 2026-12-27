package com.scsonic.ideogram;

final class IdeogramNative {
    static {
        System.loadLibrary("ideogram_jni");
    }

    interface NativeProgress {
        void onProgress(int percent, String stage);
    }

    static native String nativeDetectEnvironment(String qnnLibDir);
    static native String nativeProbeCapabilities(String qnnLibDir);
    static native String nativeRunBenchmark(String qnnLibDir, int M, int N, int K);
    static native long nativeCreate(String modelDir, String qnnLibDir, int backend, int teMode);
    static native void nativeDestroy(long handle);
    static native String nativeActiveBackend(long handle);
    static native String nativeGenerate(long handle,
                                        String prompt,
                                        int width,
                                        int height,
                                        int steps,
                                        long seed,
                                        boolean vulkanW4A8,
                                        byte[] refRgb,
                                        int refWidth,
                                        int refHeight,
                                        String outPngPath,
                                        NativeProgress listener);
}
