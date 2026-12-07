// Tests of the server's sampling (src/server.h).
#include <math.h>

#include "../server.h"
#include "../test.h"

TEST(server_speculative_sampling_keeps_the_sampling_distribution) {
    // a fixed draft token: accepted with its probability, else drawn from the rest; the
    // frequencies must match softmax(logits / T) for every token
    QgenPrng rng;
    qgen_prng_init(&rng, 12345);
    const float logits[5] = {1.0f, 2.5f, 0.3f, 1.8f, -0.5f};
    uint32_t cand[256];
    const float temps[2] = {1.0f, 0.6f};
    for (int ti = 0; ti < 2; ti++) {
        float temp = temps[ti];
        SampleChooser ch = {&rng, {temp, 1.0f, 20}, cand, 5};
        double want[5], z = 0;
        for (int i = 0; i < 5; i++) {
            want[i] = exp((double)logits[i] / temp);
            z += want[i];
        }
        const int trials = 400000;
        double got[5] = {0};
        for (int t = 0; t < trials; t++) got[server_sample_pick(&ch, logits, true, 3)] += 1;
        for (int i = 0; i < 5; i++) EXPECT(fabs(want[i] / z - got[i] / trials) <= 0.004);
    }
}

// std.Random.uintLessThan (Lemire) on 32 bits, for intRangeAtMost.
static uint32_t less_than(QgenPrng *r, uint32_t bound) {
    uint32_t x = (uint32_t)qgen_prng_next(r);
    uint64_t m = (uint64_t)x * bound;
    uint32_t l = (uint32_t)m;
    if (l < bound) {
        uint32_t t = (uint32_t)-bound;
        if (t >= bound) {
            t -= bound;
            if (t >= bound) t %= bound;
        }
        while (l < t) {
            x = (uint32_t)qgen_prng_next(r);
            m = (uint64_t)x * bound;
            l = (uint32_t)m;
        }
    }
    return (uint32_t)(m >> 32);
}

// A standard normal value (Box-Muller; the test only needs varied values with ties absent).
static float normal(QgenPrng *r) {
    double u = 1.0 - (double)qgen_prng_float(r), v = (double)qgen_prng_float(r);
    return (float)(sqrt(-2.0 * log(u)) * cos(2.0 * M_PI * v));
}

TEST(server_top_k_with_group_skipping_matches_the_plain_loop) {
    QgenPrng rng;
    qgen_prng_init(&rng, 7);
    static float logits[5003];
    uint32_t a[256], b[256];
    for (size_t round = 0; round < 20; round++) {
        for (size_t i = 0; i < 5003; i++)
            logits[i] = round % 3 == 0 ? (float)less_than(&rng, 10) : normal(&rng) * 3;
        size_t k = 1 + round % 25;
        size_t na = server_top_k(logits, 5003, k, a);
        // the plain loop
        size_t nb = 0;
        for (size_t i = 0; i < 5003; i++) {
            float v = logits[i];
            if (nb < k) {
                b[nb] = (uint32_t)i;
                nb += 1;
                for (size_t j = nb - 1; j > 0 && logits[b[j]] > logits[b[j - 1]]; j--) {
                    uint32_t t = b[j];
                    b[j] = b[j - 1];
                    b[j - 1] = t;
                }
            } else if (v > logits[b[k - 1]]) {
                b[k - 1] = (uint32_t)i;
                for (size_t j = k - 1; j > 0 && logits[b[j]] > logits[b[j - 1]]; j--) {
                    uint32_t t = b[j];
                    b[j] = b[j - 1];
                    b[j - 1] = t;
                }
            }
        }
        EXPECT_EQ(na, nb);
        for (size_t i = 0; i < nb; i++) EXPECT_EQ(a[i], b[i]);
    }
}

TEST(server_error_json_by_status_and_format) {
    Buf b = {0};
    server_error_json(&b, false, 400, S("NoMessages"));
    EXPECT_STR(buf_str(&b), S("{\"error\":{\"message\":\"NoMessages\",\"type\":\"invalid_request_error\"}}"));
    b.len = 0;
    server_error_json(&b, false, 500, S("AllocFailed"));
    EXPECT_STR(buf_str(&b), S("{\"error\":{\"message\":\"AllocFailed\",\"type\":\"server_error\"}}"));
    b.len = 0;
    server_error_json(&b, true, 500, S("AllocFailed"));
    EXPECT_STR(buf_str(&b), S("{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"AllocFailed\"}}"));
    b.len = 0;
    server_error_json(&b, true, 413, S("BodyTooLarge"));
    EXPECT_STR(buf_str(&b),
               S("{\"type\":\"error\",\"error\":{\"type\":\"request_too_large\",\"message\":\"BodyTooLarge\"}}"));
    buf_free(&b);
}

static Err numbers(const char *body, ReqNumbers *rn) {
    Arena a = {0};
    JValue *r;
    Err e = json_parse(&a, str(body), false, &r);
    if (!e) e = server_request_numbers(r, rn);
    arena_reset(&a);
    return e;
}

// presence_penalty and frequency_penalty: OpenAI's range, -2 to 2; Qwen4's card defaults fill
// only the fields a request leaves out, by thinking mode.
TEST(server_penalties_and_qwen4_mode_defaults) {
    ReqNumbers rn;
    EXPECT_OK(numbers("{\"presence_penalty\":1.5,\"frequency_penalty\":-0.5}", &rn));
    EXPECT(rn.presence == 1.5f && rn.frequency == -0.5f && rn.set_presence);
    EXPECT_ERR(numbers("{\"presence_penalty\":3}", &rn), "BadPenalty");
    EXPECT_ERR(numbers("{\"frequency_penalty\":\"x\"}", &rn), "BadPenalty");
    EXPECT_OK(numbers("{\"presence_penalty\":null}", &rn));
    EXPECT(rn.presence == 0 && !rn.set_presence);

    EXPECT_OK(numbers("{}", &rn));
    server_mode_sampling(&rn, CHAT_QWEN4, false);
    EXPECT(rn.sp.temperature == 0.7f && rn.sp.top_p == 0.8f && rn.sp.top_k == 20 && rn.presence == 1.5f);
    EXPECT_OK(numbers("{}", &rn));
    server_mode_sampling(&rn, CHAT_QWEN4, true);
    EXPECT(rn.sp.temperature == 1.0f && rn.sp.top_p == 0.95f && rn.presence == 0);
    // what the request sets wins; greedy takes no default penalty
    EXPECT_OK(numbers("{\"temperature\":1,\"presence_penalty\":0}", &rn));
    server_mode_sampling(&rn, CHAT_QWEN4, false);
    EXPECT(rn.sp.temperature == 1.0f && rn.sp.top_p == 0.8f && rn.presence == 0);
    EXPECT_OK(numbers("{\"temperature\":0}", &rn));
    server_mode_sampling(&rn, CHAT_QWEN4, false);
    EXPECT(rn.sp.temperature == 0 && rn.presence == 0);
    // another model's defaults are unchanged
    EXPECT_OK(numbers("{}", &rn));
    server_mode_sampling(&rn, CHAT_QWEN35, false);
    EXPECT(rn.sp.temperature == 1.0f && rn.sp.top_p == 0.95f && rn.presence == 0);
}

// max_tokens and seed are checked before their integer conversion (negative, huge, NaN or
// fractional values are 400s, not undefined casts).
TEST(server_request_numbers_are_validated) {
    ReqNumbers rn;
    EXPECT_OK(numbers("{}", &rn));
    EXPECT_EQ(rn.max_tokens, 4096);
    EXPECT(!rn.has_seed);
    EXPECT_OK(numbers("{\"max_tokens\":100,\"seed\":-1,\"temperature\":0,\"top_k\":0}", &rn));
    EXPECT_EQ(rn.max_tokens, 100);
    EXPECT(rn.has_seed && rn.seed == UINT64_MAX);
    EXPECT(rn.sp.temperature == 0.0f);
    EXPECT_EQ(rn.sp.top_k, 256);
    EXPECT_OK(numbers("{\"max_completion_tokens\":7,\"max_tokens\":9,\"seed\":1e3}", &rn));
    EXPECT_EQ(rn.max_tokens, 7);
    EXPECT_EQ(rn.seed, 1000);
    EXPECT_ERR(numbers("{\"max_tokens\":-5}", &rn), "BadMaxTokens");
    EXPECT_ERR(numbers("{\"max_tokens\":0}", &rn), "BadMaxTokens");
    EXPECT_ERR(numbers("{\"max_tokens\":1.5}", &rn), "BadMaxTokens");
    EXPECT_ERR(numbers("{\"max_tokens\":1e300}", &rn), "BadMaxTokens");
    EXPECT_ERR(numbers("{\"seed\":1e19}", &rn), "BadSeed");
    EXPECT_ERR(numbers("{\"seed\":0.5}", &rn), "BadSeed");
    EXPECT_ERR(numbers("{\"temperature\":-1}", &rn), "BadTemperature");
    EXPECT_ERR(numbers("{\"top_p\":2}", &rn), "BadTopP");
    EXPECT_OK(numbers("{}", &rn));
    EXPECT(!rn.has_budget);
    EXPECT_OK(numbers("{\"thinking_token_budget\":null}", &rn));
    EXPECT(!rn.has_budget);
    EXPECT_OK(numbers("{\"thinking_token_budget\":0}", &rn));
    EXPECT(rn.has_budget && rn.think_budget == 0);
    EXPECT_OK(numbers("{\"thinking_token_budget\":256}", &rn));
    EXPECT(rn.has_budget && rn.think_budget == 256);
    EXPECT_ERR(numbers("{\"thinking_token_budget\":-3}", &rn), "BadThinkingBudget");
    EXPECT_ERR(numbers("{\"thinking_token_budget\":1.5}", &rn), "BadThinkingBudget");
    EXPECT_ERR(numbers("{\"thinking_token_budget\":1e300}", &rn), "BadThinkingBudget");
    EXPECT_ERR(numbers("{\"thinking_token_budget\":\"12\"}", &rn), "BadThinkingBudget");
    EXPECT_ERR(numbers("{\"thinking_token_budget\":true}", &rn), "BadThinkingBudget");
}
