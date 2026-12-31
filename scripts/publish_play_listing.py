#!/usr/bin/env python3
"""Upload Google Play Store listings (en-US, zh-TW), icon, featureGraphic, phoneScreenshots, and promote release."""
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import upload_google_play as gp

SA_JSON = "/Users/scsonic/Documents/scsonic-play-publisher-0b35ea8e007b.json"
PKG = "com.scsonic.ideogram"
PLAY_DIR = "/Users/scsonic/Documents/libIdeogram/docs/play"
GAL_DIR = "/Users/scsonic/Documents/libIdeogram/docs/gallery"


def upload_image(token: str, edit_id: str, lang: str, img_type: str, path: str):
    data = open(path, "rb").read()
    ctype = "image/jpeg" if path.lower().endswith(".jpg") else "image/png"
    url = (f"https://androidpublisher.googleapis.com/upload/androidpublisher/v3/"
           f"applications/{PKG}/edits/{edit_id}/listings/{lang}/{img_type}?uploadType=media")
    req = urllib.request.Request(url, data=data, method="POST", headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": ctype,
        "Content-Length": str(len(data)),
    })
    resp = json.loads(urllib.request.urlopen(req, timeout=120).read())
    print(f"  [Uploaded] {lang}/{img_type} <- {os.path.basename(path)} (id={resp['image']['id']})", flush=True)


def delete_all_images(token: str, edit_id: str, lang: str, img_type: str):
    url = (f"https://androidpublisher.googleapis.com/androidpublisher/v3/"
           f"applications/{PKG}/edits/{edit_id}/listings/{lang}/{img_type}")
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="DELETE", headers={"Authorization": f"Bearer {token}"}), timeout=30)
    except urllib.error.HTTPError:
        pass


def main():
    token = gp.get_access_token(SA_JSON)
    base = f"https://androidpublisher.googleapis.com/androidpublisher/v3/applications/{PKG}"

    # 1. Open Edit for Store Listing + Graphics
    edit_id = gp.api_json(f"{base}/edits", token, "POST", {})["id"]
    print(f"[Play] Created listing edit {edit_id}", flush=True)

    listings = {
        "en-US": {
            "title": "Android Ideogram",
            "shortDescription": "Run Ideogram 4.6 2-step AI image generation & editing 100% offline on ARM64.",
            "fullDescription": (
                "Android Ideogram (powered by libIdeogram) brings Ideogram 4.6 DMD2 2-step text-to-image "
                "and identity-preserving image-to-image editing directly onto your ARM64 Android phone — "
                "100% offline with zero cloud servers.\n\n"
                "Key Features:\n"
                "• 100% On-Device Inference: Pure C++17 engine with 4KB-aligned ASFT layer streaming keeps RAM usage low (1.1–1.9 GB).\n"
                "• Multi-Backend Acceleration: Automatically detects your SoC and selects the fastest compute path across "
                "Qualcomm Hexagon NPU (QNN HTP), OpenCL GPU, Vulkan 1.3 W4A8 (OpSDot dp4a), ARM64 NEON CPU, or 3-Way Hybrid.\n"
                "• Built-In Quick GEMM Benchmark & Live Time Estimator: Run a 2-second hardware benchmark to rank backends by GFLOPS "
                "and preview accurate generation time estimates before rendering.\n"
                "• Fast TAEF2 Tiny VAE (5.1 MB): 14x faster image decoding with crisp, high-resolution output.\n"
                "• Flexible Text Encoders: Choose between low-RAM Qwen3-VL-4B (+ 13-tap 4B-to-8B projector) or full Qwen3-VL-8B.\n"
                "• Text-to-Image & Image-to-Image Editing: Generate portraits, landscapes, and typography or edit outfits and scenes from any photo.\n\n"
                "Requirements: 64-bit ARMv8 (arm64-v8a) Android device with 8 GB+ RAM recommended. Models are downloaded directly from Hugging Face (evankuo/ASFT)."
            ),
        },
        "zh-TW": {
            "title": "Ideogram 4.6 離線 AI 生圖",
            "shortDescription": "純手機端離線執行 Ideogram 4.6 兩步極速文生圖與圖生圖換裝，支援 NPU/GPU/CPU 加速。",
            "fullDescription": (
                "Android Ideogram（基於 libIdeogram 開源引擎）讓你在 ARM64 Android 手機上 100% 離線執行 "
                "Ideogram 4.6 DMD2 2-Step 文生圖（T2I）與高一致性圖生圖編輯（I2I），完全無需雲端伺服器。\n\n"
                "核心特色：\n"
                "• 純本機離線推論：純 C++17 原生引擎搭配 4KB 對齊 ASFT 逐層串流，峰值記憶體僅需 1.1–1.9 GB。\n"
                "• 動態硬體偵測與多後端加速：自動偵測手機晶片，智慧切換或併發調度高通 Hexagon NPU (QNN HTP)、"
                "OpenCL GPU、Vulkan 1.3 W4A8 (dp4a)、ARM64 NEON CPU 與三架構 Hybrid 混合運算。\n"
                "• 內建效能小測試與即時時間預估：2 秒實測各後端 GFLOPS 算力並自動推薦最快模式，調整解析度與步數時即時顯示預估耗時。\n"
                "• TAEF2 極速輕量 VAE（5.1 MB）：解碼提速 14 倍且保留高畫質細節。\n"
                "• 彈性選配 Text Encoder：可選省記憶體的 Qwen3-VL-4B（含 4B→8B 轉換器）或原生 Qwen3-VL-8B。\n"
                "• 文生圖與圖生圖編輯：支援風景、人像、文字排版生成與參考圖服裝/場景編輯。\n\n"
                "需求：僅支援 64 位元 ARMv8（arm64-v8a）Android 裝置，建議 8 GB 以上記憶體；模型檔可於 App 內直接從 Hugging Face (evankuo/ASFT) 選配下載。"
            ),
        },
    }

    for lang, body in listings.items():
        gp.api_json(f"{base}/edits/{edit_id}/listings/{lang}", token, "PUT", body)
        print(f"[Play] Updated listing text for {lang}", flush=True)

        # Upload icon, featureGraphic, and 5 phoneScreenshots for each language
        for t in ("icon", "featureGraphic", "phoneScreenshots"):
            delete_all_images(token, edit_id, lang, t)

        upload_image(token, edit_id, lang, "icon", f"{PLAY_DIR}/icon_512x512.png")
        upload_image(token, edit_id, lang, "featureGraphic", f"{PLAY_DIR}/feature_1024x500.png")
        for shot in [
            f"{PLAY_DIR}/phone_01_home.png",
            f"{PLAY_DIR}/phone_02_bench.png",
            f"{PLAY_DIR}/phone_03_estimator.png",
            f"{GAL_DIR}/miku_01_base.jpg",
            f"{GAL_DIR}/scene_library_1024x1024.jpg",
        ]:
            upload_image(token, edit_id, lang, "phoneScreenshots", shot)

    gp.api_json(f"{base}/edits/{edit_id}:commit", token, "POST", {})
    print("[Play] SUCCESS! Committed all store listings & graphics!", flush=True)

    # 2. Attempt to promote versionCode=1 to production track
    edit2 = gp.api_json(f"{base}/edits", token, "POST", {})["id"]
    print(f"[Play] Created publish edit {edit2} to promote versionCode=1 -> production", flush=True)
    prod_body = {
        "track": "production",
        "releases": [{
            "name": "1.0.0 (arm64-v8a)",
            "versionCodes": ["1"],
            "status": "completed",
            "releaseNotes": [
                {"language": "en-US", "text": "Initial arm64-v8a release of Ideogram 4.6 DMD2 2-Step on-device AI image generator & editor."},
                {"language": "zh-TW", "text": "Ideogram 4.6 DMD2 2-Step 手機端離線 AI 生圖與換裝工具首發（僅限 arm64-v8a）。"},
            ],
        }],
    }
    try:
        gp.api_json(f"{base}/edits/{edit2}/tracks/production", token, "PUT", prod_body)
        gp.api_json(f"{base}/edits/{edit2}:commit", token, "POST", {})
        print("[Play] SUCCESS! Promoted versionCode=1 to PRODUCTION (status=completed)!")
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", "ignore")
        print(f"[Play] Production promote note (HTTP {e.code}): {err}")


if __name__ == "__main__":
    main()
