// Single-sequence CPU diagnostics. Only an explicit patch command changes state.
#include <map>
#include <cmath>

struct Recurrent {
    int layer = -1, pending = -1;
    float replacement = 0;
    map<string, vector<float>> rows;

    void patch(int index, float value) {
        if (layer < 0 || index < 0 || index >= 32*128*128 || !isfinite(value))
            throw runtime_error("invalid recurrent coordinate");
        pending = index;
        replacement = value;
    }
    void save(string name, ggml_tensor * t) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
            throw runtime_error("unexpected tensor layout: " + name);
        auto & v = rows[name];
        v.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(float));
    }
    bool want(ggml_tensor * t, bool ask) {
        string name(t->name), suffix = "-" + to_string(layer);
        if (name.size() <= suffix.size() || name.compare(name.size()-suffix.size(), suffix.size(), suffix))
            return false;
        name.resize(name.size()-suffix.size());
        if (name == "hc_mixed" && rows.count(name)) return false;
        if (name != "hc_mixed" && name != "conv_state_at" && name != "linear_attn_qkvz" &&
            name != "conv_output_raw" && name != "conv_output_silu" && name != "beta_alpha" &&
            name != "beta_sigmoid" && name != "gate" && name != "state_predelta" &&
            name != "new_state" && name != "q_conv_predelta" && name != "k_conv_predelta" &&
            name != "attn_output" && name != "final_output" && name != "linear_attn_out" &&
            name != "l_last") return false;
        if (ask) return true;
        if (name == "state_predelta" && pending >= 0) {
            if (ggml_nelements(t) != 32*128*128 || !ggml_is_contiguous(t) || t->type != GGML_TYPE_F32)
                throw runtime_error("unexpected recurrent state");
            ggml_backend_tensor_set(t, &replacement, pending*sizeof(float), sizeof(float));
            pending = -1;
        }
        save(name,t);
        if (name == "conv_output_raw") save("kernel", t->src[1]);
        return true;
    }
    void dump() {
        cout << rows.size() << '\n';
        for (auto & [key,v] : rows) {
            cout << key << ' ' << v.size() << '\n';
            cout.write(reinterpret_cast<char *>(v.data()), v.size()*sizeof(float));
        }
        cout.flush();
    }
};
