#include "sthenlm.h"
#include "sthen.h"
#include "sthen_rev.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct SophiaModel {
    std::string name;
    size_t vocab_size = 64;
    size_t hidden_dim = 32;
    size_t num_layers = 1;
    size_t num_heads = 2;
    size_t context_len = 64;
    double learning_rate = 0.05;

    // Shadow FP32 weights for STE (Straight-Through Estimator) training:
    // embed: [vocab_size, hidden_dim]
    // proj:  [vocab_size, hidden_dim] (quantized to T5 for forward!)
    std::vector<float> embed_f32;
    std::vector<float> proj_f32;

    // Canonical Sthen T5 packed projection weights + scale
    std::vector<uint8_t> proj_t5;
    double proj_scale = 1.0;

    intptr_t sync_t5() {
        size_t count = vocab_size * hidden_dim;
        size_t bytes = sthen_t5_storage_bytes(count);
        proj_t5.resize(bytes);
        return sthen_quantize_t5(proj_f32.data(), count, proj_t5.data(), bytes, &proj_scale);
    }
};

static void deterministic_init(std::vector<float>& buf, uint64_t seed) {
    uint64_t x = seed ? seed : 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < buf.size(); ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        double u = static_cast<double>(x & 0xFFFFFF) / static_cast<double>(0x1000000);
        buf[i] = static_cast<float>((u - 0.5) * 0.2);
    }
}

extern "C" {

SophiaModel* sophia_model_create(const SophiaConfig* cfg) {
    if (!cfg || cfg->vocab_size == 0 || cfg->hidden_dim == 0) return nullptr;
    auto* m = new SophiaModel();
    m->name = cfg->name ? cfg->name : "sophia-tiny";
    m->vocab_size = cfg->vocab_size;
    m->hidden_dim = cfg->hidden_dim;
    m->num_layers = cfg->num_layers ? cfg->num_layers : 1;
    m->num_heads = cfg->num_heads ? cfg->num_heads : 1;
    m->context_len = cfg->context_len ? cfg->context_len : 64;
    m->learning_rate = cfg->learning_rate > 0.0 ? cfg->learning_rate : 0.05;

    m->embed_f32.resize(m->vocab_size * m->hidden_dim);
    m->proj_f32.resize(m->vocab_size * m->hidden_dim);
    deterministic_init(m->embed_f32, 0x123456789abcdef0ULL);
    deterministic_init(m->proj_f32, 0x0fedcba987654321ULL);
    m->sync_t5();
    return m;
}

void sophia_model_destroy(SophiaModel* model) {
    delete model;
}

intptr_t sophia_train_step(
    SophiaModel* model,
    const int32_t* input_tokens,
    const int32_t* target_tokens,
    size_t seq_len,
    double* out_loss) {
    if (!model || !input_tokens || !target_tokens || seq_len == 0 || !out_loss) {
        return STHEN_ERR_INVALID;
    }

    const size_t V = model->vocab_size;
    const size_t D = model->hidden_dim;
    double total_loss = 0.0;

    std::vector<double> x(D, 0.0);
    std::vector<double> logits(V, 0.0);
    std::vector<double> probs(V, 0.0);
    std::vector<double> grad_x(D, 0.0);
    std::vector<float> grad_proj(V * D, 0.0f);
    std::vector<float> grad_embed(V * D, 0.0f);

    for (size_t t = 0; t < seq_len; ++t) {
        int32_t tok = input_tokens[t];
        int32_t tgt = target_tokens[t];
        if (tok < 0 || static_cast<size_t>(tok) >= V || tgt < 0 || static_cast<size_t>(tgt) >= V) {
            return STHEN_ERR_INVALID;
        }

        // Embedding lookup
        for (size_t d = 0; d < D; ++d) {
            x[d] = static_cast<double>(model->embed_f32[static_cast<size_t>(tok) * D + d]);
        }

        // Forward projection via Sthen T5 ternary matvec
        intptr_t rc = sthen_ternary_matvec_t5_f64(
            model->proj_t5.data(), model->proj_t5.size(),
            V, D, model->proj_scale, x.data(), logits.data(), V);
        if (rc != STHEN_OK) return rc;

        // Softmax + Cross-Entropy Loss
        double max_l = logits[0];
        for (size_t v = 1; v < V; ++v) max_l = std::max(max_l, logits[v]);
        double sum_exp = 0.0;
        for (size_t v = 0; v < V; ++v) {
            probs[v] = std::exp(logits[v] - max_l);
            sum_exp += probs[v];
        }
        for (size_t v = 0; v < V; ++v) probs[v] /= sum_exp;

        total_loss += -std::log(std::max(probs[tgt], 1e-12));

        // Backward: dL/dlogits = probs - one_hot(tgt)
        std::fill(grad_x.begin(), grad_x.end(), 0.0);
        for (size_t v = 0; v < V; ++v) {
            double dl = probs[v] - (v == static_cast<size_t>(tgt) ? 1.0 : 0.0);
            for (size_t d = 0; d < D; ++d) {
                grad_proj[v * D + d] += static_cast<float>(dl * x[d]);
                grad_x[d] += dl * static_cast<double>(model->proj_f32[v * D + d]);
            }
        }
        for (size_t d = 0; d < D; ++d) {
            grad_embed[static_cast<size_t>(tok) * D + d] += static_cast<float>(grad_x[d]);
        }
    }

    const double inv_seq = 1.0 / static_cast<double>(seq_len);
    *out_loss = total_loss * inv_seq;

    // STE Optimizer step
    const float lr = static_cast<float>(model->learning_rate * inv_seq);
    for (size_t i = 0; i < V * D; ++i) {
        model->proj_f32[i] -= lr * grad_proj[i];
        model->embed_f32[i] -= lr * grad_embed[i];
    }
    intptr_t sync_rc = model->sync_t5();
    if (sync_rc != STHEN_OK) return sync_rc;

    // Emit REV event if active
    SthenRevSession* rev = sthen_rev_get_active();
    if (rev) {
        std::ostringstream res;
        res << "{\"loss\":" << *out_loss << ",\"seq_len\":" << seq_len << "}";
        sthen_rev_record_event(
            rev, STHEN_REV_TRACE_GRAPH,
            "SthenLM.Train.Step", "sophia_train_step", "sophia_train_step",
            "sthenlm.tokens.v1", "", "{\"seq_len\":1}",
            "sthenlm.loss.v1", "", res.str().c_str(), "");
    }
    return STHEN_OK;
}

intptr_t sophia_save_checkpoint(const SophiaModel* model, const char* path) {
    if (!model || !path) return STHEN_ERR_INVALID;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return STHEN_ERR_IO;
    const char magic[8] = {'S', 'O', 'P', 'H', 'I', 'A', 0x01, 0x00};
    out.write(magic, 8);
    uint64_t dims[4] = {model->vocab_size, model->hidden_dim, model->num_layers, model->num_heads};
    out.write(reinterpret_cast<const char*>(dims), sizeof(dims));
    out.write(reinterpret_cast<const char*>(&model->learning_rate), sizeof(double));
    out.write(reinterpret_cast<const char*>(model->embed_f32.data()),
              static_cast<std::streamsize>(model->embed_f32.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(model->proj_f32.data()),
              static_cast<std::streamsize>(model->proj_f32.size() * sizeof(float)));
    return out.good() ? STHEN_OK : STHEN_ERR_IO;
}

SophiaModel* sophia_load_checkpoint(const char* path) {
    if (!path) return nullptr;
    std::ifstream in(path, std::ios::binary);
    if (!in) return nullptr;
    char magic[8];
    if (!in.read(magic, 8) || std::memcmp(magic, "SOPHIA\x01\x00", 8) != 0) return nullptr;
    uint64_t dims[4] = {0};
    double lr = 0.05;
    if (!in.read(reinterpret_cast<char*>(dims), sizeof(dims)) ||
        !in.read(reinterpret_cast<char*>(&lr), sizeof(double))) {
        return nullptr;
    }
    SophiaConfig cfg{"sophia-loaded", dims[0], dims[1], dims[2], dims[3], 64, lr};
    SophiaModel* m = sophia_model_create(&cfg);
    if (!m) return nullptr;
    if (!in.read(reinterpret_cast<char*>(m->embed_f32.data()),
                 static_cast<std::streamsize>(m->embed_f32.size() * sizeof(float))) ||
        !in.read(reinterpret_cast<char*>(m->proj_f32.data()),
                 static_cast<std::streamsize>(m->proj_f32.size() * sizeof(float)))) {
        sophia_model_destroy(m);
        return nullptr;
    }
    m->sync_t5();
    return m;
}

intptr_t sophia_generate(
    const SophiaModel* model,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    size_t new_tokens,
    int32_t* out_tokens,
    size_t out_capacity) {
    if (!model || !prompt_tokens || prompt_len == 0 || !out_tokens || out_capacity < prompt_len + new_tokens) {
        return STHEN_ERR_INVALID;
    }
    const size_t V = model->vocab_size;
    const size_t D = model->hidden_dim;
    for (size_t i = 0; i < prompt_len; ++i) {
        out_tokens[i] = prompt_tokens[i];
    }

    std::vector<double> x(D, 0.0);
    std::vector<double> logits(V, 0.0);
    for (size_t step = 0; step < new_tokens; ++step) {
        int32_t last_tok = out_tokens[prompt_len + step - 1];
        if (last_tok < 0 || static_cast<size_t>(last_tok) >= V) return STHEN_ERR_INVALID;
        for (size_t d = 0; d < D; ++d) {
            x[d] = static_cast<double>(model->embed_f32[static_cast<size_t>(last_tok) * D + d]);
        }
        intptr_t rc = sthen_ternary_matvec_t5_f64(
            model->proj_t5.data(), model->proj_t5.size(),
            V, D, model->proj_scale, x.data(), logits.data(), V);
        if (rc != STHEN_OK) return rc;
        size_t best_v = 0;
        for (size_t v = 1; v < V; ++v) {
            if (logits[v] > logits[best_v]) best_v = v;
        }
        out_tokens[prompt_len + step] = static_cast<int32_t>(best_v);
    }
    return STHEN_OK;
}

} // extern "C"
