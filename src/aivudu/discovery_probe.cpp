// General observation and intervention bridge. Complements gguf_probe.cpp, which keeps the
// recurrent-state diagnostics and stays unchanged so that its recorded identity remains valid.
#include <ggml-backend.h>
#include <llama.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

const int MAX_TOKENS = 8192;               // in one sequence, and so in one batch
const int MAX_OUTPUTS = 2048;              // scored tokens in one batch. Each reserves a row as wide as the vocabulary

struct Edit { vector<float> v; float add, project; size_t id; };
struct Row { int track, pos; };            // one token of a batch. A track is one scheduled sequence.
using Runs = vector<pair<int, int>>;       // positions [start, stop), stop -1 for no end

// Qwen4-35B-A3B. A tap is one layer of one input token, never a rank in
// the router's top-k. All positions are absolute, including restored runs.
struct Action {
    float scale = 1;
    // A complete, already gated or weighted contribution, in runtime order.
    shared_ptr<vector<float>> donor;
};

struct Tap {
    int layer, pos;
    map<pair<string, int>, Action> edits;
    string key(const string & kind) const {
        return to_string(pos) + "." + to_string(layer) + "." + kind;
    }
};

// A strided argsort view. Preserve exact IDs in the existing float row protocol.
bool read_route(ggml_tensor * t, size_t offset, vector<float> & out) {
    int32_t selected[8];
    if (offset + sizeof(selected) > ggml_nbytes(t)) return false;
    ggml_backend_tensor_get(t, selected, offset, sizeof(selected));
    set<int> seen;
    for (int id : selected) {
        if (id < 0 || id >= 256 || !seen.insert(id).second) return false;
        out.push_back(float(id));
    }
    return true;
}

// A bank is addressed only on entry to the suffix batch. No callback stays
// armed during greedy decoding. Separate convolution and recurrent storage.
struct Bank {
    bool conv = false;
    string key;
    map<int, vector<float>> patches;
    map<int, float> retention;

    string apply(ggml_tensor * t, map<string, vector<float>> & rows) const {
        const int n = conv ? 3*8192 : 128*128*32;
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
            t->ne[0] != (conv ? 3 : 128) || t->ne[1] != (conv ? 8192 : 128) ||
            t->ne[2] != (conv ? 1 : 32) || t->ne[3] != 1 || rows.count(key))
            return "unsupported bank layout at " + key;
        auto & before = rows[key];
        before.resize(n);
        ggml_backend_tensor_get(t, before.data(), 0, n*4);
        if (patches.empty() && retention.empty()) return {};
        auto updates = patches;
        for (auto [start, factor] : retention) {
            if (conv || start < 0 || start % 16384 || start > n - 16384)
                return "invalid retention mask";
            vector<float> block(16384, 0.f);
            for (int i = 0; i < 16384; ++i) {
                if (!isfinite(before[start+i])) return "nonfinite state";
                if (factor != 0) block[i] = before[start+i] * factor;
            }
            if (!updates.emplace(start, std::move(block)).second)
                return "duplicate memory edit";
        }
        auto expected = before;
        int end = 0;
        for (const auto & [start, data] : updates) {
            if (start < end || size_t(start) + data.size() > expected.size())
                return "invalid bank mask";
            copy(data.begin(), data.end(), expected.begin()+start);
            end = start + int(data.size());
        }
        for (const auto & [start, data] : updates)
            ggml_backend_tensor_set(t, data.data(), start*4, data.size()*4);
        vector<float> actual(n);
        ggml_backend_tensor_get(t, actual.data(), 0, n*4);
        if (memcmp(actual.data(), expected.data(), n*4)) return "bank integrity failure at " + key;
        if (!retention.empty()) rows["applied-"+key] = std::move(actual);
        return {};
    }
};

struct Components {
    struct Node { string kind; vector<Tap> taps; };
    map<string, Node> nodes;
    map<string, Bank> banks;
    bool timeline = false;

    void memory(int layer, bool conv, int start, vector<float> data, float factor = -1) {
        string suffix = "-" + to_string(layer);
        // Layer 1 also has an earlier, unrelated 9-wide convolution buffer.
        string name = (conv ? "conv_state_at" : "state_predelta") + suffix + (conv && layer==1 ? "#1" : "#0");
        auto & bank = banks[name];
        bank.conv = conv;
        bank.key = (conv ? "conv" : "state") + suffix;
        if (factor >= 0 && !bank.retention.emplace(start, factor).second)
            throw runtime_error("repeated retention");
        if (!data.empty() && !bank.patches.emplace(start, std::move(data)).second)
            throw runtime_error("repeated state edit");
        if (!conv) banks["new_state"+suffix+"#0"].key = "end"+suffix;
    }
    string error;

    struct Pulse { int offset, head; float log_keep, beta_drive; };
    map<int, vector<Pulse>> regulation;
    map<string, pair<string,int>> traces;

    void regulate(int layer, int count) {
        if (layer<0 || layer>=40 || layer%4==3 || count<0 || count>512*32 || regulation.count(layer))
            throw runtime_error("bad regulation plan");
        auto & seq = regulation[layer];
        set<pair<int,int>> seen;
        for (int i=0; i<count; ++i) {
            Pulse p;
            if (!(cin >> p.offset >> p.head >> p.log_keep >> p.beta_drive) ||
                p.offset<0 || p.offset>=512 || p.head<0 || p.head>=32 ||
                !isfinite(p.log_keep) || p.log_keep>0 || p.log_keep < -32 ||
                !isfinite(p.beta_drive) || abs(p.beta_drive)>32 || !seen.emplace(p.offset,p.head).second)
                throw runtime_error("invalid recurrent pulse");
            seq.push_back(p);
        }
        memory(layer,false,0,{});
        for (string k : {"hc_mixed","beta_alpha","beta_sigmoid","gate","q_conv_predelta",
                         "k_conv_predelta","conv_output_silu"})
            traces[k+"-"+to_string(layer)+"#0"] = {k,layer};
    }

    void observe_gate(ggml_tensor * t, const string & name, size_t n, map<string,vector<float>> & rows) {
        auto [kind,layer] = traces.at(name);
        string key = kind+"-"+to_string(layer);
        if (t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || rows.count(key)) {
            error="invalid regulation layout "+key;
            return;
        }
        vector<float> & x=rows[key];
        x.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t,x.data(),0,x.size()*4);
        if (kind!="gate" && kind!="beta_alpha") return;
        size_t width = kind=="gate" ? 32 : 64;
        if (x.size()!=width*n || size_t(t->ne[0])!=width) {
            error="gate width mismatch "+key;
            return;
        }
        rows["before_"+key]=x;
        for (auto p : regulation.at(layer)) {
            if (size_t(p.offset)>=n) { error="pulse beyond suffix"; return; }
            size_t i=p.offset*width+p.head;
            float shift=kind=="gate" ? p.log_keep : p.beta_drive;
            x[i]+=shift;
            ggml_backend_tensor_set(t,&x[i],4*i,4);
        }
        vector<float> actual(x.size());
        ggml_backend_tensor_get(t,actual.data(),0,x.size()*4);
        if (memcmp(x.data(),actual.data(),x.size()*4)) error="gate integrity failure "+key;
    }

    void add(const Tap & tap) {
        auto bind = [&](const string & name, const string & kind) {
            auto & node = nodes[name + "-" + to_string(tap.layer) + "#0"];
            node.kind = kind;
            node.taps.push_back(tap);
        };
        bind(tap.layer % 4 == 3 ? "attn_gated" : "final_output", "head");
        bind("ffn_moe_topk", "ids");
        bind("ffn_moe_weights_norm", "weight");
        bind("ffn_moe_weighted", "expert");
        bind("ffn_shexp_gated", "shared");
        bind("ffn_moe_out", "sum");
    }

    void apply(ggml_tensor * t, const string & name, const vector<Row> & at,
               map<string, vector<float>> & rows) {
        if (traces.count(name)) { observe_gate(t,name,at.size(),rows); return; }
        if (auto it = banks.find(name); it != banks.end()) {
            error = it->second.apply(t, rows);
            return;
        }
        auto & node = nodes.at(name);
        const string & kind = node.kind;
        for (const auto & tap : node.taps) {
            const int token = tap.pos - at.front().pos;
            const int count = int(at.size());
            if (token < 0 || token >= count || at[token].pos != tap.pos) {
                error = "unexpected split at " + name;
                return;
            }
            const bool packed = kind == "expert";
            const bool ids = kind == "ids";
            const int width = kind == "head" ? 4096 : ids || kind == "weight" ? 8 : 2048;
            // llama.cpp selects only the logit rows before the final FFN.
            const bool last = !timeline && tap.layer == 39 && kind != "head";
            const int n = last ? 1 : count;
            if ((last && token != count - 1) || t->type != (ids ? GGML_TYPE_I32 : GGML_TYPE_F32) ||
                t->ne[0] != width || t->ne[1] != (packed ? 8 : n) ||
                t->ne[2] != (packed ? n : 1) || t->ne[3] != 1 ||
                t->nb[0] != 4 || (packed && t->nb[1] != 4 * size_t(width))) {
                error = "unsupported layout at " + name;
                return;
            }
            const size_t size = width * (packed ? 8 : 1);
            // topk is normally a strided view of the full argsort.
            const size_t stride = t->nb[packed ? 2 : 1];
            const size_t offset = last ? 0 : token * stride;
            if ((n > 1 && stride < size * 4) || offset + size * 4 > ggml_nbytes(t)) {
                error = "invalid stride at " + name;
                return;
            }
            auto & before = rows[tap.key(kind)];
            if (!before.empty()) { error = "duplicate tap at " + name; return; }
            const auto it = tap.edits.find({"route", 0});
            const auto donor = it == tap.edits.end() ? nullptr : it->second.donor;
            if (ids) {
                if (!read_route(t, offset, before)) { error = "invalid expert IDs at " + name; return; }
                if (donor) {
                    if (donor->size()!=8 && donor->size()!=16) { error="bad route width"; return; }
                    rows[tap.key("original_ids")] = before;
                    int32_t selected[8];
                    for (int j=0; j<8; ++j) selected[j]=int32_t(donor->at(j));
                    ggml_backend_tensor_set(t, selected, offset, sizeof(selected));
                    before.clear();
                    if (!read_route(t, offset, before) || !equal(before.begin(),before.end(),donor->begin()))
                        error="expert selection mismatch";
                }
                continue;
            }
            before.resize(size);
            ggml_backend_tensor_get(t, before.data(), offset, size * 4);
            if (kind=="weight" && donor && donor->size()==16) {
                rows[tap.key("recipient_weights")] = before;
                ggml_backend_tensor_set(t,donor->data()+8,offset,8*4);
                ggml_backend_tensor_get(t,before.data(),offset,8*4);
                if (memcmp(before.data(),donor->data()+8,8*4)) error="routing weight mismatch";
            }
            const int span = kind == "head" ? (tap.layer % 4 == 3 ? 256 : 128) : 2048;
            vector<float> changed;
            for (const auto & [address, edit] : tap.edits) {
                if (address.first != kind) continue;
                int slot = address.second;
                if (packed) {
                    const auto route = rows.find(tap.key("ids"));
                    if (route == rows.end()) { error = "missing routing IDs at " + name; return; }
                    const auto & choices = route->second;
                    auto found = find(choices.begin(), choices.end(), float(slot));
                    if (found == choices.end()) continue;  // requested expert did not participate
                    slot = int(found - choices.begin());
                }
                if (slot < 0 || size_t(slot + 1) * span > size) {
                    error = "invalid component at " + name;
                    return;
                }
                if (changed.empty()) changed = before;
                auto start = changed.begin() + slot * span;
                if (edit.donor) {
                    if (int(edit.donor->size()) != span) {
                        error = "wrong donor width at " + name;
                        return;
                    }
                    copy(edit.donor->begin(), edit.donor->end(), start);
                } else {
                    for (int j = 0; j < span; ++j) start[j] *= edit.scale;
                }
            }
            if (!changed.empty()) {
                ggml_backend_tensor_set(t, changed.data(), offset, size * 4);
                vector<float> actual(size);
                ggml_backend_tensor_get(t, actual.data(), offset, size * 4);
                if (memcmp(actual.data(), changed.data(), size * 4)) error = "write mismatch at " + name;
            }
        }
    }
};

struct Hooks {
    Components * components = nullptr;
    bool listing = false, capturing = false, whole = false;
    int tokens = 0;
    map<string, int> seen;                 // occurrences of each name in the current batch
    set<string> want;                      // "name#occurrence"
    map<string, vector<Edit>> edits;
    map<string, vector<float>> rows;       // last token of the captured batch, or all of it
    vector<string> names;
    map<string, string> asked;             // tensor currently being evaluated
    map<string, int> steered;              // token rows edited in the current batch
    size_t applied = 0, count = 0;         // edited tensors, and edits defined
    vector<Row> at;                        // tokens of the current batch, in order
    vector<vector<Runs>> when;             // by edit and track. Empty means every token
    vector<vector<Runs>> pushed;           // what was steered, by edit and track

    bool due(size_t edit, Row r) const {
        if (when.empty()) return true;
        for (auto [a, b] : when.at(edit).at(r.track)) if (r.pos >= a && (b < 0 || r.pos < b)) return true;
        return false;
    }
    void start(int tracks) { applied = 0; pushed.assign(count, vector<Runs>(tracks)); }
    void record(size_t edit, Row r) {
        if (pushed.empty()) return;
        auto & runs = pushed.at(edit).at(r.track);
        if (runs.empty() || runs.back().second != r.pos) runs.push_back({r.pos, r.pos});
        runs.back().second++;
    }
};

string key_of(Hooks & h, ggml_tensor * t, bool ask) {
    // The scheduler asks first, then reports the same tensor after computing it.
    string id = to_string(reinterpret_cast<uintptr_t>(t));
    if (!ask) { auto k = h.asked.at(id); h.asked.erase(id); return k; }
    string k = string(t->name) + "#" + to_string(h.seen[t->name]++);
    return k;
}

bool hook(ggml_tensor * t, bool ask, void * data) {
    auto & h = *static_cast<Hooks *>(data);
    auto k = key_of(h, t, ask);
    if (ask) {
        if (h.listing) {
            h.names.push_back(k + " " + ggml_type_name(t->type) + " " + to_string(t->ne[0]) + "," +
                to_string(t->ne[1]) + "," + to_string(t->ne[2]) + "," + to_string(t->ne[3]));
            return false;
        }
        bool need = (h.components && (h.components->nodes.count(k) || h.components->banks.count(k) || h.components->traces.count(k))) || (h.capturing && h.want.count(k)) || h.edits.count(k);
        if (need) h.asked[to_string(reinterpret_cast<uintptr_t>(t))] = k;
        return need;
    }
    if (h.components) {
        if (h.components->error.empty()) h.components->apply(t, k, h.at, h.rows);
        return true;
    }
    // Let ordinary score/trace capture the same graph boundaries as a component
    // branch. Integer router indices remain read-only.
    if (t->type == GGML_TYPE_I32 && k.rfind("ffn_moe_topk-", 0) == 0 && !h.edits.count(k) &&
        t->ne[0] == 8 && t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == 4 && t->nb[1] >= 32) {
        auto & row = h.rows[k];
        for (int i = h.whole ? 0 : int(t->ne[1])-1; i < t->ne[1]; ++i)
            if (!read_route(t, i * t->nb[1], row)) throw runtime_error("invalid expert IDs at " + k);
        return true;
    }
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) throw runtime_error("unsupported tensor " + k);
    vector<float> x(ggml_nelements(t));
    ggml_backend_tensor_get(t, x.data(), 0, x.size() * sizeof(float));
    if (auto e = h.edits.find(k); e != h.edits.end()) {
        // A batch holds one sequence, or one token of each of several, so rows follow batch order.
        int last = 3;
        while (last > 0 && t->ne[last] == 1) --last;
        const int n = h.tokens > 1 && last > 0 ? t->ne[last] : 1;
        if (n != h.tokens) throw runtime_error("steered " + to_string(n) + " of " + to_string(h.tokens) + " tokens at " + k);
        const size_t span = x.size() / n;
        for (auto & edit : e->second) {
            size_t w = edit.v.size();
            if (size_t(t->ne[0]) != w) throw runtime_error("wrong steering width for " + k);
            for (int token = 0; token < n; ++token) {
                if (!h.due(edit.id, h.at[token])) continue;
                for (size_t i = token * span; i < (token + 1) * span; i += w) {
                    double dot = 0;
                    if (edit.project != 0) for (size_t j = 0; j < w; ++j) dot += x[i + j] * edit.v[j];
                    float s = edit.add + edit.project * float(dot);
                    for (size_t j = 0; j < w; ++j) x[i + j] += s * edit.v[j];
                }
                h.record(edit.id, h.at[token]);
            }
        }
        ggml_backend_tensor_set(t, x.data(), 0, x.size() * sizeof(float));
        h.applied++;
        h.steered[k] += n;
    }
    if (h.capturing && h.want.count(k)) {
        int last = 3;
        while (last > 0 && t->ne[last] == 1) --last;
        size_t n = t->ne[last] == h.tokens && last > 0 ? x.size() / h.tokens : x.size();
        h.rows[k].assign(h.whole ? x.begin() : x.end() - n, x.end());
    }
    return true;
}

struct Batch {
    unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> b;
    llama_context * ctx;
    int n = 0, outputs = 0;
    vector<Row> at;
    explicit Batch(llama_context * c) : b(llama_batch_ext_init(c), llama_batch_ext_free), ctx(c) {}
    int add(int seq, llama_token id, llama_pos pos, bool logits, int track = 0) {
        int i = llama_batch_ext_add_token(b.get(), seq, id);
        if (i != n || !llama_batch_ext_set_pos(b.get(), i, &pos) ||
            !llama_batch_ext_set_output_logits(b.get(), i, logits)) throw runtime_error("batch failed");
        at.push_back({track, pos});
        outputs += logits;
        return n++;
    }
    void run(Hooks & h) {
        if (outputs > MAX_OUTPUTS) throw runtime_error("too many scored tokens in one batch");
        h.seen.clear();
        h.asked.clear();
        h.steered.clear();
        h.tokens = n;
        h.at = at;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) throw runtime_error("decode failed");
        // llama.cpp may split a batch and evaluate a tensor once per part, under a new occurrence number.
        for (auto & [k, edits] : h.edits) if (h.steered[k] != n)
            throw runtime_error("steered " + to_string(h.steered[k]) + " of " + to_string(n) + " tokens at " + k);
    }
};

vector<llama_token> read_ids() {
    int n;
    if (!(cin >> n) || n < 1 || n > MAX_TOKENS) throw runtime_error("bad token count");
    vector<llama_token> ids(n);
    for (auto & id : ids) if (!(cin >> id)) throw runtime_error("bad token");
    return ids;
}

string read_text(int n) {
    if (n < 0 || n > 1 << 20 || cin.get() != '\n') throw runtime_error("bad text");
    string s(n, '\0');
    if (!cin.read(s.data(), n)) throw runtime_error("short text");
    return s;
}

using Sampler = unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

// The order of llama-server's default chain, which filters before it applies the temperature.
Sampler make_sampler(float temperature, int top_k, float top_p, float min_p, uint32_t seed) {
    Sampler chain(llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    for (auto * s : {llama_sampler_init_top_k(top_k), llama_sampler_init_top_p(top_p, 0),
                     llama_sampler_init_min_p(min_p, 0), llama_sampler_init_temp(temperature),
                     llama_sampler_init_dist(seed)}) llama_sampler_chain_add(chain.get(), s);
    return chain;
}

int main(int argc, char ** argv) try {
    if (argc != 3) throw runtime_error("expected model path and cpu or gpu");
    const bool gpu = string(argv[2]) == "gpu";
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) cerr << text;
    }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    if (!gpu) mp.devices = devices;
    mp.n_gpu_layers = gpu ? 999 : 0;
    mp.use_extra_bufts = false;
    unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) throw runtime_error("model load failed");
    const auto * vocab = llama_model_get_vocab(model.get());
    const int nv = llama_vocab_n_tokens(vocab);
    Hooks h;
    unique_ptr<llama_context, decltype(&llama_free)> ctx(nullptr, llama_free);
    int slots = 0, length = 0;
    vector<llama_adapter_lora *> active, arms;
    auto load = [&](const string & path) {
        auto * a = llama_adapter_lora_init(model.get(), path.c_str());
        if (!a) throw runtime_error("adapter failed");
        return a;
    };
    auto use = [&](vector<llama_adapter_lora *> set) {
        vector<float> scale(set.size(), 1);
        if (llama_set_adapters_lora(ctx.get(), set.data(), set.size(), scale.data())) throw runtime_error("adapter failed");
    };
    vector<uint8_t> snapshot;
    vector<llama_token> saved_ids;
    auto emit_reply = [&](const vector<llama_token> & ids) {
        string text;
        for (auto id : ids) {
            char buf[4096];
            int len = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
            if (len < 0) throw runtime_error("detokenization failed");
            if (!llama_vocab_is_eog(vocab, id)) text.append(buf, len);
        }
        cout << ids.size() << ' ' << (!ids.empty() && llama_vocab_is_eog(vocab, ids.back())) << ' ' << text.size() << '\n';
        for (auto id : ids) cout << id << ' ';
        cout << '\n' << text;
    };
    auto emit_rows = [&] {
        for (auto & [k, v] : h.rows) {
            cout << k << ' ' << v.size() << '\n';
            cout.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(float));
        }
        cout.flush();
    };
    auto emit_pushed = [&] {
        cout << h.pushed.size() << ' ' << (h.pushed.empty() ? 0 : h.pushed[0].size()) << '\n';
        for (auto & edit : h.pushed) for (auto & runs : edit) {
            cout << runs.size();
            for (auto [a, b] : runs) cout << ' ' << a << ' ' << b;
            cout << '\n';
        }
        h.pushed.clear();
        cout.flush();
    };
    cout << "ready" << endl;
    string op;
    int n;
    while (cin >> op >> n) {
        if (op == "context") {                       // slots, then tokens per slot, hooked, path length
            int hooked, size;
            if (!(cin >> length >> hooked >> size)) throw runtime_error("bad context");
            slots = n;
            auto path = read_text(size);
            vector<uint8_t>().swap(snapshot);
            saved_ids.clear();
            ctx.reset();
            auto p = llama_context_default_params();
            p.n_ctx = slots * length;
            // A sequence must fit in one batch, because a split one would be steered only in part.
            p.n_batch = p.n_ubatch = clamp(length, 2048, MAX_TOKENS);
            p.n_outputs_max = MAX_OUTPUTS;
            p.n_seq_max = slots;
            p.kv_unified = slots > 1;
            p.n_threads = p.n_threads_batch = 8;
            if (hooked) { p.cb_eval = hook; p.cb_eval_user_data = &h; }
            ctx.reset(llama_init_from_model(model.get(), p));
            if (!ctx) throw runtime_error("context failed");
            active.clear();
            if (size) { active.push_back(load(path)); use(active); }
            cout << "ready" << endl;
        } else if (op == "stack") {                  // add another adapter to this context
            active.push_back(load(read_text(n)));
            use(active);
            cout << "ready" << endl;
        } else if (op == "arm") {                    // load an adapter for compare without activating it
            arms.push_back(load(read_text(n)));
            cout << arms.size() - 1 << endl;
        } else if (op == "release") {
            h.rows.clear();
            vector<uint8_t>().swap(snapshot);
            saved_ids.clear();
            cout << "ready" << endl;
        } else if (op == "prefix") {
            // Keep one opaque, context-local parent. Never persist or deserialize external bytes.
            size_t cap;
            cin >> cap;
            vector<llama_token> ids;
            if (n) ids = read_ids();
            snapshot.clear();
            saved_ids.clear();
            char arch[64] = {};
            llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch));
            if (string(arch) != "qwen4exp" || llama_model_n_embd(model.get()) != 2048 ||
                llama_model_n_layer(model.get()) != 40) {
                cout << "error expected Qwen4-35B-A3B" << endl;
                continue;
            }
            if (!ids.empty()) {
                llama_memory_clear(llama_get_memory(ctx.get()), true);
                Batch b(ctx.get());
                for (int i = 0; i < int(ids.size()); ++i) b.add(0, ids[i], i, i+1 == int(ids.size()));
                b.run(h);
                size_t bytes = llama_state_seq_get_size(ctx.get(), 0);
                if (!bytes || bytes > cap) {
                    cout << "error prefix needs " << bytes << " bytes, cap " << cap << endl;
                    continue;
                }
                snapshot.resize(bytes);
                if (llama_state_seq_get_data(ctx.get(), snapshot.data(), bytes, 0) != bytes) {
                    snapshot.clear();
                    cout << "error incomplete prefix snapshot" << endl;
                    continue;
                }
                saved_ids = ids;
            }
            cout << snapshot.size() << endl;
        } else if (op == "branch") {
            int cut, limit, taps, banks, scores;
            cin >> cut >> limit >> taps >> banks >> scores;
            vector<int> selected(scores);
            for (auto & id : selected) cin >> id;
            Components plan;
            plan.timeline = !selected.empty();
            for (int j = 0; j < taps; ++j) {
                Tap tap;
                int changes;
                cin >> tap.layer >> tap.pos >> changes;
                for (int i = 0; i < changes; ++i) {
                    string kind;
                    int index, width;
                    Action edit;
                    if (!(cin >> kind >> index >> edit.scale >> width) || width < 0 || width > 2048)
                        throw runtime_error("bad component edit");
                    if (width) {
                        edit.donor = make_shared<vector<float>>(width);
                        if (cin.get() != '\n' || !cin.read(reinterpret_cast<char *>(edit.donor->data()), width * 4))
                            throw runtime_error("short donor row");
                    }
                    if (!tap.edits.emplace(make_pair(kind, index), edit).second)
                        throw runtime_error("duplicate component edit");
                }
                plan.add(tap);
            }
            for (int i = 0; i < banks; ++i) {
                int layer, conv, start, size;
                if (!(cin >> layer >> conv >> start >> size) || size < -2 || size > 128*128)
                    throw runtime_error("bad bank data");
                if (size == -2) { plan.regulate(layer,start); continue; }
                if (size == -1) {
                    float factor;
                    if (conv || !(cin >> factor) || !isfinite(factor) || factor < 0 || factor > 1)
                        throw runtime_error("invalid retention");
                    plan.memory(layer, false, start, {}, factor);
                    continue;
                }
                vector<float> data(size);
                if (size && (cin.get() != '\n' || !cin.read(reinterpret_cast<char *>(data.data()), 4*size)))
                    throw runtime_error("short bank data");
                plan.memory(layer, conv, start, std::move(data));
            }
            auto ids = read_ids();
            if (cut < 0 || cut >= int(ids.size()) || limit < 0 || int(ids.size()) + limit > length)
                throw runtime_error("invalid branch length");
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            if (n == 2 && cut) {
                if (int(saved_ids.size()) != cut || !equal(saved_ids.begin(), saved_ids.end(), ids.begin()) ||
                    snapshot.empty() ||
                    llama_state_seq_set_data(ctx.get(), snapshot.data(), snapshot.size(), 0) != snapshot.size()) {
                    cout << "error invalid prefix restore" << endl;
                    continue;
                }
            } else if (n == 1 && cut) {
                Batch b(ctx.get());
                for (int i = 0; i < cut; ++i) b.add(0, ids[i], i, i+1 == cut);
                b.run(h);
            }
            h.rows.clear();
            h.components = &plan;
            Batch b(ctx.get());
            const int start = n == 0 ? 0 : cut;
            for (int i = start; i < int(ids.size()); ++i)
                b.add(0, ids[i], i, plan.timeline || i+1 == int(ids.size()));
            b.run(h);
            h.components = nullptr;
            if (!plan.error.empty()) {
                cout << "error " << plan.error << endl;
                continue;
            }
            const float * z = llama_get_logits_ith(ctx.get(), -1);
            h.rows["logits"].assign(z, z + nv);
            if (plan.timeline) {
                auto & trace = h.rows["timeline"];
                for (int i=cut; i<int(ids.size()); ++i) {
                    const float * logits = llama_get_logits_ith(ctx.get(), i-start);
                    const double top = *max_element(logits, logits+nv);
                    double total = 0;
                    for (int j=0; j<nv; ++j) total += exp(logits[j]-top);
                    const double norm = top + log(total);
                    for (int id : selected) {
                        if (id < 0 || id >= nv) { plan.error="invalid timeline token"; break; }
                        trace.push_back(float(logits[id]-norm));
                    }
                    if (!plan.error.empty()) break;
                }
                if (!plan.error.empty()) { cout << "error " << plan.error << endl; continue; }
            }
            vector<llama_token> out;
            for (int j = 0; j < limit; ++j) {
                int id = max_element(z, z + nv) - z;
                out.push_back(id);
                if (llama_vocab_is_eog(vocab, id) || j+1 == limit) break;
                Batch next(ctx.get());
                next.add(0, id, int(ids.size()) + j, true);
                next.run(h);
                z = llama_get_logits_ith(ctx.get(), -1);
            }
            cout << h.rows.size() << '\n';
            emit_rows();
            emit_reply(out);
            cout.flush();
        } else if (op == "trace") {                  // every row of each wanted tensor for one sequence
            auto ids = read_ids();
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            h.rows.clear();
            h.capturing = h.whole = true;
            Batch b(ctx.get());
            for (size_t i = 0; i < ids.size(); ++i) b.add(0, ids[i], i, i + 1 == ids.size());
            b.run(h);
            h.capturing = h.whole = false;
            cout << h.rows.size() << '\n';
            emit_rows();
        } else if (op == "compare") {                // n arm sets, first scored position, then one history
            int start;
            cin >> start;
            vector<vector<llama_adapter_lora *>> sets(n + 1);
            for (int i = 1; i <= n; ++i) {
                int m, a;
                cin >> m;
                while (m--) { cin >> a; sets[i].push_back(arms.at(a)); }
            }
            auto ids = read_ids();
            const int count = int(ids.size()) - start;
            if (start < 1 || count < 1) throw runtime_error("no scored positions");
            vector<float> base(size_t(count) * nv);  // log probabilities
            cout.precision(9);
            for (int i = 0; i <= n; ++i) {
                use(sets[i]);
                llama_memory_clear(llama_get_memory(ctx.get()), true);
                Batch b(ctx.get());
                vector<int> at;
                for (int j = 0; j < int(ids.size()); ++j) {
                    int k = b.add(0, ids[j], j, j + 1 >= start && j + 1 < int(ids.size()));
                    if (j + 1 >= start && j + 1 < int(ids.size())) at.push_back(k);
                }
                b.run(h);
                for (int j = 0; j < count; ++j) {
                    const float * z = llama_get_logits_ith(ctx.get(), at[j]);
                    float * p = base.data() + size_t(j) * nv;
                    int best = max_element(z, z + nv) - z;
                    double top = z[best], sum = 0, kl = 0;
                    for (int t = 0; t < nv; ++t) sum += exp(z[t] - top);
                    const double norm = top + log(sum);
                    if (i == 0) {
                        for (int t = 0; t < nv; ++t) p[t] = float(z[t] - norm);
                        cout << best << ' ' << p[ids[start + j]] << ' ';
                    } else {
                        for (int t = 0; t < nv; ++t) if (p[t] > -30) kl += exp(double(p[t])) * (p[t] - (z[t] - norm));
                        cout << kl << ' ' << best << ' ' << z[ids[start + j]] - norm << ' ';
                    }
                }
                cout << '\n';
            }
            use(active);
            cout.flush();
        } else if (op == "encode" || op == "chat") {
            auto text = read_text(n);
            vector<llama_token> ids(n + 1);
            int c = llama_tokenize(vocab, text.data(), n, ids.data(), ids.size(), false, op == "chat");
            if (c <= 0) throw runtime_error("tokenization failed");
            for (int i = 0; i < c; ++i) cout << ids[i] << ' ';
            cout << endl;
        } else if (op == "want") {
            h.want.clear();
            for (int i = 0; i < n; ++i) { string s; cin >> s; h.want.insert(s); }
            cout << "ready" << endl;
        } else if (op == "clear") {
            h.edits.clear();
            h.when.clear();
            h.count = 0;
            cout << "ready" << endl;
        } else if (op == "edit") {                   // width, name, add, project, raw floats
            string name; Edit e;
            if (!(cin >> name >> e.add >> e.project) || cin.get() != '\n') throw runtime_error("bad edit");
            e.v.resize(n);
            if (!cin.read(reinterpret_cast<char *>(e.v.data()), n * sizeof(float))) throw runtime_error("short edit");
            e.id = h.count++;
            h.edits[name].push_back(e);
            cout << "ready" << endl;
        } else if (op == "when") {                   // n tracks. By edit and track: count, then start and stop
            h.when.assign(h.count, vector<Runs>(n));
            for (auto & edit : h.when) for (auto & runs : edit) {
                int m, a, b;
                if (!(cin >> m) || m < 0) throw runtime_error("bad schedule");
                while (m--) { if (!(cin >> a >> b)) throw runtime_error("bad schedule"); runs.push_back({a, b}); }
            }
            cout << "ready" << endl;
        } else if (op == "list") {
            auto ids = read_ids();
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            h.names.clear();
            h.listing = true;
            Batch b(ctx.get());
            for (size_t i = 0; i < ids.size(); ++i) b.add(0, ids[i], i, i + 1 == ids.size());
            b.run(h);
            h.listing = false;
            cout << h.names.size() << '\n';
            for (auto & s : h.names) cout << s << '\n';
            cout.flush();
        } else if (op == "score") {                  // prefix, then n continuations from copies of it
            auto prefix = read_ids();
            vector<vector<llama_token>> alts;
            for (int i = 0; i < n; ++i) alts.push_back(read_ids());
            if (n >= slots && n > 1) throw runtime_error("too many continuations");
            auto mem = llama_get_memory(ctx.get());
            llama_memory_clear(mem, true);
            h.rows.clear();
            h.start(n + 1);                          // track 0 is the prefix
            h.capturing = !h.want.empty();
            Batch b(ctx.get());
            for (size_t i = 0; i < prefix.size(); ++i) b.add(0, prefix[i], i, i + 1 == prefix.size());
            b.run(h);
            h.capturing = false;
            auto logp = [&](const float * z, int id) {
                double top = *max_element(z, z + nv), sum = 0;
                for (int i = 0; i < nv; ++i) sum += exp(z[i] - top);
                return z[id] - top - log(sum);
            };
            auto * z0 = llama_get_logits_ith(ctx.get(), -1);
            int best = max_element(z0, z0 + nv) - z0;
            vector<vector<double>> lp(n);
            for (int j = 0; j < n; ++j) lp[j].push_back(logp(z0, alts[j][0]));
            // One batch each. Together, unequal lengths would be split and only partly steered.
            for (int j = 0; j < n; ++j) {
                Batch c(ctx.get());
                for (size_t i = 0; i + 1 < alts[j].size(); ++i) c.add(j + 1, alts[j][i], prefix.size() + i, true, j + 1);
                if (!c.n) continue;
                llama_memory_seq_cp(mem, 0, j + 1, -1, -1);
                c.run(h);
                for (int i = 0; i < c.n; ++i)
                    lp[j].push_back(logp(llama_get_logits_ith(ctx.get(), i), alts[j][i + 1]));
            }
            cout.precision(17);
            cout << best << ' ' << h.applied << ' ' << h.rows.size() << '\n';
            for (auto & v : lp) { for (double x : v) cout << x << ' '; cout << '\n'; }
            emit_rows();
            emit_pushed();
        } else if (op == "generate") {               // limit, sampling, then n of seed and prompt
            int limit, top_k;
            float temperature, top_p, min_p;     // temperature 0 is greedy
            if (!(cin >> limit >> temperature >> top_k >> top_p >> min_p)) throw runtime_error("bad sampling");
            vector<vector<llama_token>> prompts;
            vector<Sampler> samplers;            // one for each prompt, so that neighbours share no randomness
            for (int i = 0; i < n; ++i) {
                uint32_t seed;
                if (!(cin >> seed)) throw runtime_error("bad seed");
                if (temperature > 0) samplers.push_back(make_sampler(temperature, top_k, top_p, min_p, seed));
                prompts.push_back(read_ids());
                if (int(prompts.back().size()) + limit > length) throw runtime_error("context overflow");
            }
            auto mem = llama_get_memory(ctx.get());
            llama_memory_clear(mem, true);
            h.start(n);
            vector<vector<llama_token>> out(n);
            vector<int> owner(slots, -1), next(slots), pos(slots);
            int queued = 0, done = 0;
            auto emit = [&](int s, int row) {    // row of the batch that holds the scores
                const int j = owner[s];
                int id;
                if (temperature > 0) id = llama_sampler_sample(samplers[j].get(), ctx.get(), row);
                else {
                    const float * z = llama_get_logits_ith(ctx.get(), row);
                    id = max_element(z, z + nv) - z;
                }
                out[j].push_back(id);
                next[s] = id;
                if (llama_vocab_is_eog(vocab, id) || int(out[j].size()) == limit) {
                    llama_memory_seq_rm(mem, s, -1, -1);
                    owner[s] = -1;
                    done++;
                }
            };
            while (done < n) {
                for (int s = 0; s < slots; ++s) while (owner[s] < 0 && queued < n) {
                    auto & ids = prompts[queued];
                    owner[s] = queued++;
                    pos[s] = ids.size();
                    Batch b(ctx.get());
                    for (size_t i = 0; i < ids.size(); ++i) b.add(s, ids[i], i, i + 1 == ids.size(), owner[s]);
                    b.run(h);
                    emit(s, -1);
                }
                Batch b(ctx.get());
                vector<pair<int, int>> live;
                for (int s = 0; s < slots; ++s) if (owner[s] >= 0) live.push_back({s, b.add(s, next[s], pos[s]++, true, owner[s])});
                if (live.empty()) continue;
                b.run(h);
                for (auto [s, i] : live) emit(s, i);
            }
            for (auto & ids : out) emit_reply(ids);
            emit_pushed();
        } else throw runtime_error("unknown request");
    }
    ctx.reset();
    model.reset();
    llama_backend_free();
    return 0;
} catch (const exception & e) {
    cerr << "discovery_probe: " << e.what() << endl;
    return 1;
}
