#include <math.h>
#include <stdlib.h>
#include <unistd.h>

#include "../test.h"
#include "../weights.h"

TEST(weights_quant_overrides) {
    EXPECT_EQ(weights_quant_for(S("language_model.model.layers.3.mlp.gate")).bits, 8);
    EXPECT_EQ(weights_quant_for(S("language_model.model.layers.3.mlp.shared_expert_gate")).bits, 8);
    EXPECT_EQ(weights_quant_for(S("language_model.model.layers.3.mlp.switch_mlp.up_proj")).bits, 4);
}

static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static float bf(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

TEST(weights_quantize_round_trip) {
    uint8_t src[2 * 128 * 2];
    for (size_t i = 0; i < 256; i++) {
        float f = ((float)(i % 128) - 40.0f) / 32.0f;
        uint16_t b = weights_to_bf16(f);
        src[i * 2] = (uint8_t)b;
        src[i * 2 + 1] = (uint8_t)(b >> 8);
    }
    static _Alignas(16) uint8_t dst[8192];
    static const uint32_t bgs[2][2] = {{4, 32}, {8, 64}};
    for (int c = 0; c < 2; c++) {
        uint32_t bits = bgs[c][0], group = bgs[c][1];
        Quantized r = weights_quantize(src, 2, 128, bits, group, dst, 0, 0);
        // every element of row 1 dequantizes to within half a step of the source
        for (uint32_t k = 0; k < 128; k++) {
            uint32_t g = k / group;
            float sc = bf(rd16(dst + r.lin.scales.offset + (1 * (128 / group) + g) * 2));
            float bi = bf(rd16(dst + r.lin.biases.offset + (1 * (128 / group) + g) * 2));
            uint32_t bit = (128 + k) * bits;
            uint32_t word;
            memcpy(&word, dst + r.lin.weight.offset + bit / 32 * 4, 4);
            uint32_t q = (word >> (bit % 32)) & ((1u << bits) - 1);
            float want = bf(rd16(src + (128 + k) * 2));
            EXPECT(fabsf((float)q * sc + bi - want) <= sc * 0.51f + 1e-6f);
        }
    }
}

// A safetensors file at dir/name: header (JSON, padded to 8) and n zero data bytes.
static void st_write(const char *dir, const char *name, const char *header, size_t n) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    size_t hl = strlen(header), pad = (8 - hl % 8) % 8, total = 8 + hl + pad + n;
    uint8_t *b = calloc(1, total);
    uint64_t h = hl + pad;
    memcpy(b, &h, 8);
    memcpy(b + 8, header, hl);
    memset(b + 8 + hl, ' ', pad);
    write_file(path, b, total);
    free(b);
}

// The MTP sidecar (weights.c add_mtp_sidecar): joined when it carries saetta download's metadata,
// left alone otherwise (Inkling's DSpark drafter has the same file name), skipped when it is not a
// safetensors file or holds a tensor outside mtp.; the pack opens in every case.
TEST(weights_mtp_sidecar) {
    char dir[] = "/tmp/saetta-sidecar-XXXXXX";
    EXPECT(mkdtemp(dir) != NULL);
    char cfg[600];
    snprintf(cfg, sizeof cfg, "%s/config.json", dir);
    const char *cj = "{\"quantization\":{\"bits\":4,\"group_size\":64}}";
    write_file(cfg, cj, strlen(cj));
    st_write(dir, "model.safetensors", "{\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[1,2],\"data_offsets\":[0,4]}}", 4);
    const char *mtp = "\"mtp.a.weight\":{\"dtype\":\"U32\",\"shape\":[1,16],\"data_offsets\":[0,64]},"
                      "\"mtp.a.scales\":{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[64,66]},"
                      "\"mtp.a.biases\":{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[66,68]}";
    char hdr[1024];
    const struct {
        const char *meta, *extra;
        bool joined;
    } cases[] = {
        {",\"__metadata__\":{\"format\":\"mlx\",\"quantization\":\"{\\\"bits\\\":4,\\\"group_size\\\":64,\\\"mtp.a\\\":{\\\"bits\\\":8,\\\"group_size\\\":64}}\"}", "", true},
        {",\"__metadata__\":{\"format\":\"pt\"}", "", false}, // someone else's file
        {"", "", false},                                      // no metadata (DSpark's)
        {",\"__metadata__\":{\"format\":\"mlx\",\"quantization\":\"{\\\"bits\\\":8,\\\"group_size\\\":64}\"}",
         ",\"other.weight\":{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[68,70]}", false}, // a tensor outside mtp.
        {",\"__metadata__\":{\"format\":\"mlx\",\"quantization\":\"{\\\"mtp.b\\\":{\\\"bits\\\":8,\\\"group_size\\\":64}}\"}", "", false}, // mtp.a unquantized
    };
    for (size_t i = 0; i < COUNT(cases); i++) {
        snprintf(hdr, sizeof hdr, "{%s%s%s}", mtp, cases[i].extra, cases[i].meta);
        st_write(dir, "mtp.safetensors", hdr, 70);
        Arena a = {0};
        Pack p;
        EXPECT(pack_open(&a, dir, &p) == OK);
        EXPECT((pack_get(&p, S("mtp.a.weight")) != NULL) == cases[i].joined);
        EXPECT_EQ(p.nfiles, cases[i].joined ? 2u : 1u);
        if (cases[i].joined) EXPECT_EQ(pack_quant_of(&p, S("mtp.a")).bits, 8u);
        EXPECT(pack_get(&p, S("model.embed_tokens.weight")) != NULL);
        pack_close(&p);
        arena_reset(&a);
    }
    // not a safetensors file: skipped
    char mp[600];
    snprintf(mp, sizeof mp, "%s/mtp.safetensors", dir);
    write_file(mp, "abcd", 4);
    Arena a = {0};
    Pack p;
    EXPECT(pack_open(&a, dir, &p) == OK);
    EXPECT_EQ(p.nfiles, 1u);
    pack_close(&p);
    arena_reset(&a);
    unlink(mp);
    unlink(cfg);
    char sp[600];
    snprintf(sp, sizeof sp, "%s/model.safetensors", dir);
    unlink(sp);
    rmdir(dir);
}
