#!/bin/bash
# Download the exact local MLX checkpoint used by Aivudu. Run again to resume.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p model
cd model

repo=mlx-community/Qwen3-4B-Instruct-2507-4bit
revision=50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b
sha=2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f
bytes=2263022417
base="https://huggingface.co/$repo/resolve/$revision"
weights=model.safetensors
partial="$weights.part"

fetch() {
    curl --fail --location --show-error --progress-bar --retry 5 --retry-delay 3 \
        --connect-timeout 30 --speed-limit 1024 --speed-time 90 \
        --proto '=https' --proto-redir '=https' "$@"
}

verify() {
    printf '%s  %s\n' "$sha" "$1" | shasum -a 256 -c -
}

if [[ -e "$weights" ]] && ! verify "$weights"; then
    echo "Existing model/model.safetensors has a different digest. Move it aside before retrying." >&2
    exit 1
fi

for file in config.json generation_config.json tokenizer.json tokenizer_config.json \
            chat_template.jinja special_tokens_map.json added_tokens.json merges.txt \
            vocab.json model.safetensors.index.json; do
    [[ -s "$file" ]] && continue
    echo "Fetching $file"
    fetch --output "$file.part" "$base/$file"
    test -s "$file.part"
    mv "$file.part" "$file"
done

if [[ ! -e "$weights" ]]; then
    if [[ ! -f "$partial" ]] || (( $(wc -c < "$partial") < bytes )); then
        echo "Downloading $weights (2.26 GB). Re-run this script to resume."
        fetch --continue-at - --output "$partial" "$base/$weights"
    fi
    if ! verify "$partial"; then
        echo "Checksum failed. Move model/$partial aside and retry for a fresh download." >&2
        exit 1
    fi
    mv "$partial" "$weights"
fi
echo "Model ready in $PWD"
