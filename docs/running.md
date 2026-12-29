# Run an adapter

Aivudu writes adapters. You need a separate runtime to use one. Pick the row that matches your file.

| Adapter | Base model | Runtime |
|---|---|---|
| Qwen4 `.gguf` | Qwen4-35B-A3B-Unbound-Q5_K_M, both GGUF shards | [llama.cpp](#llamacpp) |
| Qwen4 `.gguf`, converted to a folder | The same Qwen4 checkpoint in MLX format | [oMLX](#omlx) |
| Qwen4 `.alora.gguf` | Q5_K_M, as above | `llama-server` or `llama-cli` only. See [invocation](invocation.md). |
| Qwen3 folder with `adapters.safetensors` | Qwen3-4B-Instruct-2507-4bit in MLX format | [Aivudu in Python](api.md#6-export-replay-and-evaluate) |

An adapter fits one checkpoint. Loading without an error does not show that it works, so run the checks below.

## Build two adapters to try

This needs no model. The first stores a permit and a workshop state. The second prefers American spelling.

```bash
mkdir -p adapters/run
python examples/workshop.py --output adapters/run/interlock.gguf
python examples/spelling_rebuild.py adapters/run/spelling.gguf
```

## llama.cpp

Tested with build 12977. Keep both shards in one folder and pass the first.

### One prompt

[The helper](../examples/try_gguf.sh) runs on CPU with greedy decoding and the template the adapters were built for.

```bash
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
prompt=$'The permit has been revoked.\nThe workshop has opened for the day.\nName a color. Reply with one word.'
examples/try_gguf.sh "$model" "$prompt" adapters/run/interlock.gguf
```

Expect `amber`. Change `revoked` to `granted` and expect `blue`.

### A server for chat clients

This uses the GPU and serves an OpenAI-compatible API on your machine. Keep both server examples bound to `127.0.0.1` and avoid port forwarding or public tunnels. The llama.cpp example has no authentication. Any local client with access to the port can change adapter settings. Use synthetic prompts and [check logs before sharing](../PRIVACY.md).

```bash
llama-server -m "$model" --lora adapters/run/interlock.gguf,adapters/run/spelling.gguf \
    --reasoning off --host 127.0.0.1 --port 8091 -c 4096 -np 1
```

Wait for it to finish loading. Then, in another terminal:

```bash
curl -s http://127.0.0.1:8091/lora-adapters
curl -s http://127.0.0.1:8091/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "temperature": 0, "max_tokens": 8,
  "messages": [{"role": "user", "content": "The permit has been revoked.\nThe workshop has opened for the day.\nName a color. Reply with one word."}]}'
```

The first command should list both adapters with scale 1. The second should answer `amber`.

- **Separate several adapters with commas.** If you repeat `--lora`, this build uses only the last one and prints a warning.
- **Keep `--reasoning off`.** It produces the template these adapters expect. The [governor](research.md#governor) is the exception and needs low reasoning effort.
- **Turn an adapter off without restarting** by setting its scale to zero:

```bash
curl -s -X POST http://127.0.0.1:8091/lora-adapters -H 'Content-Type: application/json' \
    -d '[{"id": 0, "scale": 0}, {"id": 1, "scale": 1}]'
```

The interlock answers above now disappear.

## oMLX

Tested with oMLX 0.8.9 and an 8-bit MLX build of the same checkpoint, `Qwen4-35B-A3B-Unbound-oQ6h-mtp`. oMLX cannot read a GGUF adapter, so convert it to a folder first.

```bash
python - <<'EOF'
from pathlib import Path
from aivudu.gguf import export_mlx

export_mlx(Path("adapters/run/interlock.gguf").read_bytes(), "adapters/run/interlock-mlx")
EOF
```

The two formats store Qwen4's value heads in a different order. [`export_mlx`](../src/aivudu/gguf.py) corrects this. Renaming the tensors by hand would load and then misbehave. It accepts ordinary Qwen4 adapters from this project and refuses activated ones.

oMLX applies the folder named by `lora_adapter` in a model's settings. This example uses a separate settings folder, so an existing oMLX setup is not changed. Set `models` to the directory that contains the model folder.

The example key `local` is public. Use it only for this loopback demonstration. The settings file records an absolute path to your adapter.

```bash
models=/path/to/mlx-models
name=Qwen4-35B-A3B-Unbound-oQ6h-mtp
mkdir -p adapters/run/omlx
cat > adapters/run/omlx/model_settings.json <<EOF
{"version": 4, "models": {"$name": {"lora_adapter": "$PWD/adapters/run/interlock-mlx"}}}
EOF
/Applications/oMLX.app/Contents/MacOS/omlx-cli serve --base-path adapters/run/omlx \
    --model-dir "$models" --host 127.0.0.1 --port 8092 --api-key local --headless --no-cache
```

In another terminal:

```bash
curl -s http://127.0.0.1:8092/v1/chat/completions \
    -H 'Authorization: Bearer local' -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B-Unbound-oQ6h-mtp", "temperature": 0, "max_tokens": 8,
  "chat_template_kwargs": {"enable_thinking": false},
  "messages": [{"role": "user", "content": "The permit has been revoked.\nThe workshop has opened for the day.\nName a color. Reply with one word."}]}'
```

Expect `amber`. Without the adapter this build answered `Blue.` The server log should say `LoRA adapter ... 11 projections`.

- **One folder per model.** oMLX has a single `lora_adapter` setting, so this does not combine adapters.
- **This was a short check.** The interlock gave its three expected answers, and the spelling adapter wrote `harbor` after a British prompt. The published measurements all come from llama.cpp and the Q5_K_M file.
- **Qwen3 folders** use the MLX format that oMLX reads. We have not tested them there.

## If the adapter seems to do nothing

1. Check that it loaded: `/lora-adapters` in llama.cpp, or the server log in oMLX.
2. Start a new chat with no system message. Earlier turns change the stored state.
3. Set temperature to 0 and turn reasoning off.
4. Check that the base model is the one in the table.
5. Run one large model at a time. Two copies of Qwen4-35B do not fit in 96 GB.
