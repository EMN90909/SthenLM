#include "sthenlm.h"
#include "sthen.h"
#include "sthen_rev.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL at line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    const char* ckptPath = "/tmp/sophia_tiny.ckpt";
    const char* revPath = "/tmp/sophia_loop.nqrev";
    std::remove(ckptPath);
    std::remove(revPath);

    SthenRevSession* rev = sthen_rev_session_create(
        "sophia-train-loop-1",
        STHEN_REV_MODE_RECORD,
        STHEN_REV_TRACE_GRAPH);
    CHECK(rev != nullptr);
    sthen_rev_set_active(rev);

    SophiaConfig cfg{"sophia-tiny-test", 16, 16, 1, 2, 32, 0.2};
    SophiaModel* model = sophia_model_create(&cfg);
    CHECK(model != nullptr);

    // Synthetic sequence: 1 -> 2 -> 3 -> 4 -> 5
    const int32_t inputs[4]  = {1, 2, 3, 4};
    const int32_t targets[4] = {2, 3, 4, 5};

    double first_loss = 0.0;
    double last_loss = 0.0;
    for (int step = 0; step < 25; ++step) {
        double loss = 0.0;
        CHECK(sophia_train_step(model, inputs, targets, 4, &loss) == STHEN_OK);
        if (step == 0) first_loss = loss;
        last_loss = loss;
    }
    CHECK(last_loss < first_loss);
    CHECK(sthen_rev_event_count(rev) == 25);

    // Save checkpoint & reload
    CHECK(sophia_save_checkpoint(model, ckptPath) == STHEN_OK);
    sophia_model_destroy(model);

    SophiaModel* loaded = sophia_load_checkpoint(ckptPath);
    CHECK(loaded != nullptr);

    int32_t prompt[1] = {1};
    int32_t out[5] = {0};
    CHECK(sophia_generate(loaded, prompt, 1, 4, out, 5) == STHEN_OK);
    CHECK(out[0] == 1);

    // Save .nqrev journal
    CHECK(sthen_rev_save_nqrev(rev, revPath) == STHEN_OK);
    sthen_rev_set_active(nullptr);
    sthen_rev_session_destroy(rev);
    sophia_model_destroy(loaded);

    std::printf("sophia_loop_test: passed (loss %.4f -> %.4f, gen=[%d,%d,%d,%d,%d])\n",
                first_loss, last_loss, out[0], out[1], out[2], out[3], out[4]);
    return 0;
}
