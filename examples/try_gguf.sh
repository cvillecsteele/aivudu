#!/bin/bash
# Run a single user turn through stock llama.cpp with the same template as gguf_literal.py.
set -eu
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "Usage: $0 FIRST_SHARD PROMPT [ADAPTER]" >&2
    exit 2
fi
case "$2" in
    *'<|'*|*'<think>'*|*'</think>'*) echo "Reserved chat delimiter" >&2; exit 2 ;;
esac
prompt=$(printf '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think></think>' "$2")
model=$1
if [ "$#" -eq 3 ]; then
    case "$3" in
        *.alora.gguf) echo "Use an invocation-aware llama-server for aLoRA" >&2; exit 2 ;;
    esac
    set -- --lora "$3"
else
    set --
fi
exec llama-completion -m "$model" --device none -ngl 0 --no-repack -t 8 -c 512 \
    --no-warmup --no-conversation --no-escape --no-display-prompt --temp 0 -n "${AIVUDU_MAX_TOKENS:-10}" \
    -p "$prompt" "$@"
