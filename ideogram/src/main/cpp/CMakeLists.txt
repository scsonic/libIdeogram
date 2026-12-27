cmake_minimum_required(VERSION 3.18)
project(ideogram_jni CXX)

add_library(ideogram_jni SHARED
    ideogram_jni.cpp
    engine/cl_loader.cpp
    engine/vk_loader.cpp
    engine/ring_streamer.cpp
    engine/qwen2_tokenizer.cpp
    engine/cpu_dit_engine.cpp
    engine/cl_dit_engine.cpp
    engine/vk_dit_engine.cpp
    engine/qnn_htp_engine.cpp
    engine/tri_hybrid_engine.cpp
    engine/qwen3vl_te.cpp
    engine/flux2_vae.cpp
    engine/gemm_bench.cpp
    engine/ideogram_pipeline.cpp)

target_include_directories(ideogram_jni PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/include
    ${CMAKE_CURRENT_LIST_DIR}/include/QNN
    ${CMAKE_CURRENT_LIST_DIR}/engine)

target_compile_options(ideogram_jni PRIVATE -O3 -std=c++17 -fexceptions)
if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_options(ideogram_jni PRIVATE -march=armv8.2-a+fp16)
endif()

target_link_libraries(ideogram_jni dl log android z)
