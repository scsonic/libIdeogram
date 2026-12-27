#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${1:-$(cd "$(dirname "$0")/.." && pwd)/models/Ideogram}"
SERIAL="${2:-}"
ADB="${ADB:-$HOME/Library/Android/sdk/platform-tools/adb}"
ADB_CMD="$ADB"
if [ -n "$SERIAL" ]; then
    ADB_CMD="$ADB -s $SERIAL"
fi

TARGET_APP="/sdcard/Android/data/com.scsonic.ideogram.example/files/ideogram"
$ADB_CMD shell "mkdir -p $TARGET_APP"

for f in tokenizer.json flux2-vae-fp16.asft qwen3-vl-8b-text-q4.asft ideogram-4.6-dmd2-2step-q4.asft; do
    if [ ! -f "$MODEL_DIR/$f" ]; then
        echo "Missing $MODEL_DIR/$f" >&2
        exit 1
    fi
    echo "Pushing $f -> $TARGET_APP/"
    $ADB_CMD push "$MODEL_DIR/$f" "$TARGET_APP/"
done

echo "Done! Models pushed to $TARGET_APP"
