// Every environment switch the engine reads (src/*.c but Saetta Code's own code_*.c, and the
// Metal shim), in one of two lists: the ones that can change the numbers the engine computes
// into a conversation (a kernel, a precision, prompt chunk boundaries, speculation, which tokens
// are consumed), whose values the state store hashes into a saved state's shape (server.c), so a
// state is only read back by an engine computing the same way; and the ones that cannot (paths,
// ports, capacity, logging, benchmarks and checks of their own). src/test/engine_env.c fails
// when a switch read in those files is in neither list.
#ifndef SAETTA_ENGINE_ENV_H
#define SAETTA_ENGINE_ENV_H

static const char *const engine_env_rows[] = {
    "SAETTA_ACCEL",          "SAETTA_NO_ACCEL",       "SAETTA_ATTN_MULTI",     "SAETTA_ATTN_PREP",
    "SAETTA_ATTN_SG_OLD",    "SAETTA_ATTN27_SIMD",    "SAETTA_BENCH_GREEDY",   "SAETTA_DENSE_FUSED",
    "SAETTA_EXPERT_CACHE_GB", "SAETTA_FOLD_SHARED",   "SAETTA_GDN_MULTI",      "SAETTA_INK_PCH",
    "SAETTA_IX_OLD",         "SAETTA_KV_F32",         "SAETTA_METAL_MATH",     "SAETTA_METAL_MAX_THREADS_CAP",
    "SAETTA_MTP",            "SAETTA_MV_ROWS",        "SAETTA_POINTS",         "SAETTA_PREFILL_F32",
    "SAETTA_PREP_VERIFY",    "SAETTA_QMMP",           "SAETTA_QSA_SIMD",       "SAETTA_SKIP",
    "SAETTA_SMALL_FUSED",    "SAETTA_SPEC",    "SAETTA_DSPARK",        "SAETTA_FEED",
    "SAETTA_GRAMMAR",
    "SAETTA_PAIR_OFF",
    "SAETTA_GU_SPLIT",
    "SAETTA_IX_SCORE_OLD",
    "SAETTA_INK_F16",
    "SAETTA_BONSAI_F16",    // Bonsai: the rotated input rounded to half (fails verify; for comparison)
    "SAETTA_BONSAI_MVM",    // Bonsai: the simdgroup-matrix decode kernel from 6 rows (other rounding)
    "SAETTA_BONSAI_MV",     // Bonsai: the decode matvec tiling (summation order)
    "SAETTA_DSV41_CHUNK",   // DeepSeek-V4.1 prompt chunk length (half-tile matmuls: rows differ by chunking)
    "SAETTA_DSV41_PREFILL", // DeepSeek-V4.1 prompt path: chunks or decode steps
    "SAETTA_QN_OFF",
    "SAETTA_ED_F32",
    "SAETTA_GATHER",
    "SAETTA_GDN_OLD",
    "SAETTA_BATCH", // 0: no batched decode (a batch row is within TOL_BATCH_LOGITS_REL of model_step's, not equal)
};

// Read by the engine's files, and changing nothing a state holds. SAETTA_AHEAD (prefill ahead of the
// request) moves chunk boundaries only, which change no computed row (src/test/ahead.c).
static const char *const engine_env_other[] = {
    "HF_TOKEN",          "HOME",               "PATH",                "SAETTA_AHEAD",        "SAETTA_AUTOSTOP",     "SAETTA_CHUNK_COST",
    "SAETTA_CONVERSATIONS", "SAETTA_CTX", "SAETTA_DS_DUMP", "SAETTA_DSV4_FORCE",   "SAETTA_DUMP_LOGITS",  "SAETTA_IGNORE_MEMORY",
    "SAETTA_DENSE_ROUTES", "SAETTA_INK_ROUTES", "SAETTA_INPROC_LOCK_FD", "SAETTA_LORA",       "SAETTA_LOOP_STOP",   "SAETTA_MODELS",       "SAETTA_MTP_K",
    "SAETTA_REPEAT_LIMIT",

    "SAETTA_NLL",        "SAETTA_NLL_STEP",    "SAETTA_PACK",         "SAETTA_PORT",         "SAETTA_PROFILE",
    "SAETTA_QGEN_BENCH", "SAETTA_RAM_GB",      "SAETTA_SPIN",         "SAETTA_TIMING",       "SAETTA_VERIFY_DUMP",  "SAETTA_VERIFY_DUMP_FREE",
    "SAETTA_VERIFY_FREE_RUN", "SAETTA_VERIFY_LAYERS",
    "SAETTA_PREREAD",
    "SAETTA_ROOM_GB", // the memory conversations may take, an experiment (server.c room_for)
    "SAETTA_EXPERIMENTAL", // which download entries are listed (download.c)
    "SAETTA_STATE", "SAETTA_STATE_IDLE", "SAETTA_STATE_EXIT_S", // saetta serve's saves (server.c)
    "SAETTA_SERVE_SERIAL", // saetta serve's connections on the accept loop, not a thread each (server.c)
    "SAETTA_MTP_FULL",
    "SAETTA_QGEN_EXPERTS",
    "SAETTA_BONSAI_BENCH", // qgen-bench: one Bonsai part
    "SAETTA_DSV41_PACK", // qgen-bench: the DeepSeek-V4.1 pack its dense-linear rows read
    "SAETTA_DSV41_GGUF", // tests and qgen-bench: the DeepSeek-V4.1 shards the expert rows read
    "SAETTA_DSV41_FORCE", // verify: the oracle's layer inputs and experts (src/dsv41.h)
    "SAETTA_DSV41_ROUTES", // verify: the oracle's experts (src/dsv41.h)
    "SAETTA_DSV41_DEBUG", // diagnostic: one layer's intermediates at one position to a file
    "SAETTA_DSV41_PROF", // diagnostic: prefill chunks split per part and timed (same rows)
    "SAETTA_DSV41_PRUNE", // 0: no decoder-suffix pruning in prefill chunks (same bits: dsv41_prune_exact)
    "SAETTA_GEN_PREFIX", // generate: ids read before the prompt clock starts
};

#endif
