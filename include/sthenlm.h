#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char* name;
    size_t vocab_size;
    size_t hidden_dim;
    size_t num_layers;
    size_t num_heads;
    size_t context_len;
    double learning_rate;
} SophiaConfig;

typedef struct SophiaModel SophiaModel;

SophiaModel* sophia_model_create(const SophiaConfig* cfg);
void sophia_model_destroy(SophiaModel* model);

/* Native training step: forward (Sthen T5) -> cross-entropy loss -> backward -> STE optimizer */
intptr_t sophia_train_step(
    SophiaModel* model,
    const int32_t* input_tokens,
    const int32_t* target_tokens,
    size_t seq_len,
    double* out_loss);

/* Checkpoint save/load (persists shadow FP32 weights + T5 packed weights + config) */
intptr_t sophia_save_checkpoint(const SophiaModel* model, const char* path);
SophiaModel* sophia_load_checkpoint(const char* path);

/* Greedy autoregressive generation using Sthen T5 ternary matvec */
intptr_t sophia_generate(
    const SophiaModel* model,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    size_t new_tokens,
    int32_t* out_tokens,
    size_t out_capacity);

#ifdef __cplusplus
}
#endif
