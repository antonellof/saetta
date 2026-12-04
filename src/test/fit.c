#include "../test.h"
#include "../download.h"
#include "../fit.h"

#include <stdlib.h>
#include <string.h>

// The memory rules (fit.h) on simulated Macs (SAETTA_RAM_GB), against the download table. The body
// runs in fit_rules, so the test restores SAETTA_RAM_GB and SAETTA_IGNORE_MEMORY however it returns
// (a failed EXPECT returns at once; a 24 GB setting left behind failed later tests that load packs).
static void fit_rules(int *failed_) {
    unsetenv("SAETTA_IGNORE_MEMORY");
    static const struct {
        const char *gb, *pick;
    } cases[] = {{"16", NULL}, {"24", NULL}, {"32", "27b-4bit"}, {"36", "27b-turbo"}, {"47", "27b-turbo"}, {"48", "qwen4-35b"}, {"64", "qwen4-35b"}, {"96", "qwen4-35b"}, {"128", "qwen4-35b"}};
    for (size_t i = 0; i < COUNT(cases); i++) {
        setenv("SAETTA_RAM_GB", cases[i].gb, 1);
        const char *p = fit_default_pack();
        EXPECT((p == NULL) == (cases[i].pick == NULL));
        if (p && cases[i].pick) EXPECT(strcmp(p, cases[i].pick) == 0);
    }
    // a pack of 15 GiB of weights (27b-4bit) fits 32 GB, not 24; 105.5 GiB (full) fits 128, not 96
    // zeroed: a stack MappedFile with host set by chance is a host file, which fit_pack_bytes leaves
    // out (the test then failed only after other tests had used the stack)
    MappedFile f[1] = {0};
    Pack pk = {.files = f, .nfiles = 1};
    f[0].len = 15ull << 30;
    setenv("SAETTA_RAM_GB", "32", 1);
    EXPECT_OK(fit_check_pack(&pk));
    setenv("SAETTA_RAM_GB", "24", 1);
    EXPECT(fit_check_pack(&pk) != NULL);
    setenv("SAETTA_IGNORE_MEMORY", "1", 1);
    EXPECT_OK(fit_check_pack(&pk));
    unsetenv("SAETTA_IGNORE_MEMORY");
    f[0].len = (1055ull << 30) / 10;
    setenv("SAETTA_RAM_GB", "128", 1);
    EXPECT_OK(fit_check_pack(&pk));
    setenv("SAETTA_RAM_GB", "96", 1);
    EXPECT(fit_check_pack(&pk) != NULL);
    // each download pack's min_ram_gb agrees with the rule for its weights (sizes in GiB, 2026-11-21; the fine-tunes 2026-11-22;
    // DeepSeek-V4.1 2026-11-30;
    // Ternary Bonsai 2026-12-01: 8,595,477,990 bytes, its unused vision tower included)
    static const struct {
        const char *name;
        double gib;
    } sizes[] = {{"coder", 75.7}, {"full", 105.5}, {"27b-8bit", 27.5}, {"27b-4bit", 15.0}, {"27b-turbo", 18.6}, {"27b-turbo-8bit", 28.6},
                 {"27b-coder390", 21.8}, {"27b-coder390-8bit", 28.6}, {"27b-fable5", 18.5}, {"27b-fable5-8bit", 28.6},
                 {"27b-qwopus", 15.0}, {"27b-qwopus-8bit", 27.5}, {"bonsai-27b", 8.0},
                 {"deepseek-v41-coder", 67.2}}; // 72.1 GB, the Engram table not counted (fit_pack_bytes)
    for (size_t i = 0; i < COUNT(sizes); i++) {
        const DownloadPack *d = download_find(sizes[i].name);
        EXPECT(d != NULL);
        if (!d) continue;
        EXPECT(sizes[i].gib + FIT_RESERVE_GB <= (double)d->min_ram_gb);
    }
}
TEST(fit_rules_by_mac_memory) {
    const char *old = getenv("SAETTA_RAM_GB"), *oldi0 = getenv("SAETTA_IGNORE_MEMORY");
    char *keep = old ? strdup(old) : NULL, *oldi = oldi0 ? strdup(oldi0) : NULL;
    fit_rules(failed_);
    if (keep) {
        setenv("SAETTA_RAM_GB", keep, 1);
        free(keep);
    } else
        unsetenv("SAETTA_RAM_GB");
    if (oldi) {
        setenv("SAETTA_IGNORE_MEMORY", oldi, 1);
        free(oldi);
    } else
        unsetenv("SAETTA_IGNORE_MEMORY");
}
