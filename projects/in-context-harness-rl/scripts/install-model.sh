#!/usr/bin/env bash
set -euo pipefail

model='deepseek-r1-distill:1.5b-q3-k-m'
digest='9631fc9350f681a4eef14e335a84868f33dd585c4854cd27a83cb202fa09cf8c'
source='https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q3_K_M.gguf'
work_dir="$(mktemp -d)"
trap 'rm -rf -- "$work_dir"' EXIT

if [ "$#" -gt 1 ]; then
  echo "Usage: $0 [verified-GGUF-path]" >&2
  exit 2
fi
weights="$work_dir/model.gguf"
if [ "$#" -eq 1 ]; then
  original="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
  ln -s "$original" "$weights"
else
  curl --fail --silent --show-error --location --retry 3 --retry-all-errors --max-time 300 \
    "$source" -o "$weights"
fi
if command -v sha256sum >/dev/null; then
  printf '%s  %s\n' "$digest" "$weights" | sha256sum -c -
else
  printf '%s  %s\n' "$digest" "$weights" | shasum -a 256 -c -
fi

printf 'FROM ./model.gguf\n' > "$work_dir/Modelfile"
ollama create "$model" -f "$work_dir/Modelfile"
