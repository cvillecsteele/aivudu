// Small private stdin/stdout bridge for gguf_literal.py. Build against the
// same llama.cpp installation that will consume the adapter.
#include <ggml-backend.h>
#include <llama.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
constexpr int width = 2048, vocab_size = 248320, context_size = 1536;
#include "gdn_capture.h"

struct Capture {
    Recurrent gdn, second;
    bool valid = false;
    float row[width];
};

bool capture(ggml_tensor * t, bool ask, void * data) {
    auto & c = *static_cast<Capture *>(data);
    if (strcmp(t->name, "result_norm")) {
        return (c.gdn.layer >= 0 && c.gdn.want(t, ask)) ||
               (c.second.layer >= 0 && c.second.want(t, ask));
    }
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || t->ne[0] != width || t->nb[0] != sizeof(float)) return false;
    ggml_backend_tensor_get(t, c.row, (t->ne[1] - 1) * t->nb[1], sizeof(c.row));
    c.valid = true;
    return true;
}

string read_text(int size) {
    if (size < 0 || size > 65536 || cin.get() != '\n') throw runtime_error("bad text length");
    string text(size, '\0');
    if (!cin.read(text.data(), size)) throw runtime_error("short text");
    return text;
}

int main(int argc, char ** argv) try {
    if (argc != 2) throw runtime_error("expected model path");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) cerr << text;
    }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) throw runtime_error("model load failed");
    const auto * vocab = llama_model_get_vocab(model.get());
    char arch[128];
    if (llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) != 8 ||
        string(arch) != "qwen4exp" || llama_model_n_embd(model.get()) != width ||
        llama_vocab_n_tokens(vocab) != vocab_size || llama_vocab_eos(vocab) != 248046)
        throw runtime_error("expected the Qwen4-35B-A3B qwen4exp model");

    Capture c;
    unique_ptr<llama_context, decltype(&llama_free)> ctx(nullptr, llama_free);
    int used = 0;
    // Reuse a single-sequence prefix in diagnostic branches only.
    map<int, pair<int, vector<uint8_t>>> snapshots;
    cout << "ready" << endl;
    string op;
    int n;
    while (cin >> op >> n) {
        auto & bank = (op == "layer2" || op == "patch2" || op == "dump2") ? c.second : c.gdn;
        if (op == "save") {
            if (!ctx || !used || n < 0 || n > 3) throw runtime_error("invalid snapshot");
            auto & [pos, bytes] = snapshots[n];
            pos = used;
            bytes.resize(llama_state_seq_get_size(ctx.get(), 0));
            if (bytes.empty() || llama_state_seq_get_data(ctx.get(), bytes.data(), bytes.size(), 0) != bytes.size())
                throw runtime_error("could not save prefix");
            cout << "ready" << endl;
        } else if (op == "restore") {
            auto & [pos, bytes] = snapshots.at(n);
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            if (!llama_state_seq_set_data(ctx.get(), bytes.data(), bytes.size(), 0))
                throw runtime_error("could not restore prefix");
            used = pos;
            cout << "ready" << endl;
        } else if (op == "layer" || op == "layer2") {
            bank = Recurrent{};
            bank.layer = n;
            cout << "ready" << endl;
        } else if (op == "patch" || op == "patch2") {
            float v;
            if (!(cin >> v)) throw runtime_error("missing value");
            bank.patch(n, v);
            cout << "ready" << endl;
        } else if (op == "dump" || op == "dump2") {
            bank.dump();
        } else if (op == "encode" || op == "chat") {
            auto text = read_text(n);
            vector<llama_token> ids(n + 1);
            int count = llama_tokenize(vocab, text.data(), n, ids.data(), ids.size(), false, op == "chat");
            if (count <= 0) throw runtime_error("tokenization failed");
            for (int i = 0; i < count; ++i) cout << ids[i] << ' ';
            cout << endl;
        } else if (op == "piece") {
            if (n < 0 || n >= vocab_size) throw runtime_error("bad token");
            char buf[4096];
            int len = llama_token_to_piece(vocab, n, buf, sizeof(buf), 0, true);
            if (len < 0) throw runtime_error("detokenization failed");
            cout << len << ' ' << llama_vocab_is_eog(vocab, n) << '\n';
            cout.write(buf, len).flush();
        } else if (op == "observe" || op == "generate") {
            snapshots.clear();
            ctx.reset();
            auto p = llama_context_default_params();
            p.n_ctx = p.n_batch = p.n_ubatch = context_size;
            p.n_threads = p.n_threads_batch = 8;
            if (op == "observe") {
                p.cb_eval = capture;
                p.cb_eval_user_data = &c;
            }
            ctx.reset(llama_init_from_model(model.get(), p));
            if (!ctx) throw runtime_error("context initialization failed");
            if (n) {
                auto path = read_text(n);
                auto * adapter = llama_adapter_lora_init(model.get(), path.c_str());
                if (adapter && llama_adapter_get_alora_n_invocation_tokens(adapter) > 0)
                    throw runtime_error("aLoRA requires invocation-aware generation, use llama-server");
                float scale = 1.0f;
                if (!adapter || llama_set_adapters_lora(ctx.get(), &adapter, 1, &scale))
                    throw runtime_error("adapter load failed");
            }
            used = 0;
            cout << "ready" << endl;
        } else if (op == "start" || op == "next") {
            if (!ctx || n <= 0 || n > context_size) throw runtime_error("invalid batch");
            if (op == "start") {
                llama_memory_clear(llama_get_memory(ctx.get()), true);
                used = 0;
            }
            if (used + n > context_size) throw runtime_error("context full");
            unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
                llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
            for (int i = 0; i < n; ++i) {
                llama_token id;
                if (!(cin >> id) || id < 0 || id >= vocab_size) throw runtime_error("bad token");
                llama_pos pos = used++;
                if (llama_batch_ext_add_token(batch.get(), 0, id) != i ||
                    !llama_batch_ext_set_pos(batch.get(), i, &pos) ||
                    !llama_batch_ext_set_output_logits(batch.get(), i, i == n - 1))
                    throw runtime_error("batch failed");
            }
            c.valid = false;
            c.gdn.rows.clear();
            c.second.rows.clear();
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()))
                throw runtime_error("decode failed");
            if (c.gdn.pending >= 0 || c.second.pending >= 0) throw runtime_error("patch missed");
            auto * logits = llama_get_logits_ith(ctx.get(), -1);
            if (!logits) throw runtime_error("missing logits");
            cout << c.valid << '\n';
            if (c.valid) cout.write(reinterpret_cast<char *>(c.row), sizeof(c.row));
            cout.write(reinterpret_cast<char *>(logits), sizeof(float) * vocab_size).flush();
        } else throw runtime_error("unknown request");
    }
    ctx.reset();
    model.reset();
    llama_backend_free();
    return 0;
} catch (const exception & e) {
    cerr << "gguf_probe: " << e.what() << endl;
    return 1;
}
