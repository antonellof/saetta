// `saetta download` (see download.h).
#include "download.h"
#include "fit.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "gguf.h"
#include "hash.h"
#include "gguf_pack.h"
#include "json.h"
#include "metal/shim.h"
#include "model.h"
#include "stats.h"

// DavidAU's TURBO fine-tune of Qwen3.8-27B: config and tokenizer from the BF16 repo, weights
// from the GGUF repo (its NEO-CODER imatrix quants with the MTP layer), both Apache-2.0.
#define TURBO_REPO "DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU"
#define TURBO_REV "079b2b268c637b77f2fb4ab6a5ca1edc47d462a5"
#define TURBO_GGUF_REPO "DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF"
#define TURBO_GGUF_REV "36116c48f4e81b4c66a9c63da13a72959999a5f6"
static const char *const turbo_files[] = {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                                          "generation_config.json", "vocab.json", NULL};

// nerkyor's Coder390 (SFT + RLOO on coding over Qwen3.8-27B): config and tokenizer from the
// BF16 folder of the main repo, weights from the GGUF repo (imatrix quants with the MTP
// layer), both Apache-2.0.
#define C390_REPO "nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-MTP-DFlash2"
#define C390_REV "7eced947d7132dffbc2c0ea4db332081360afbf8"
#define C390_GGUF_REPO "nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-GGUF-NInfer"
#define C390_GGUF_REV "635a4b3d48fd634850d41ade45b4578ad9211e47"
// khazarai's Fable-5 coding distill of Qwen3.8-27B: config and tokenizer from its BF16 repo,
// weights from mradermacher's GGUF quants (with the MTP layer), both Apache-2.0.
#define FABLE_REPO "khazarai/Qwen3.8-27B-Fable-5-Coding-Distilled"
#define FABLE_REV "dbf6da43b26174c26d36c6d85adba5e29280f63e"
static const char *const hf_files[] = {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                                       "generation_config.json", NULL};

// Inkling 2 Mini's drafter: one file of the official BF16 release
static const char *const dspark_files[] = {"mtp.safetensors", NULL};
// a PEFT adapter at the repo's root (not the vLLM copy in vllm/ or the card's images)
static const char *const adapter_files[] = {"adapter_config.json", "adapter_model.safetensors", "README.md", NULL};

// Ternary Bonsai 2.5 27B: the text model's files (the vision tower sits inside model.safetensors,
// so that file whole); not the MTP sidecar, the Python runtime or the vision preprocessor config
static const char *const bonsai_files[] = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                                           "chat_template.jinja", "hadamard.json", "model.safetensors", "LICENSE",
                                           "NOTICE.txt", "README.md", NULL};

// DeepSeek-V4.1 Coder: the IQ2_XXS shards, the Engram table (the shards' missing sixth, gguf_pack.h),
// the template and the card (not the vision projector)
static const char *const dsv41_files[] = {"README.md",
                                          "chat_template.jinja",
                                          "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf",
                                          "expert-selection/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json",
                                          "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf",
                                          "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00002-of-00006.gguf",
                                          "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00003-of-00006.gguf",
                                          "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00004-of-00006.gguf",
                                          "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00005-of-00006.gguf",
                                          NULL};

const DownloadPack download_packs[DOWNLOAD_NPACKS] = {
    {.name = "coder", .title = "Qwen3.8-Flash-Next Coder", .disk_gb = 80, .min_ram_gb = 96, .repo = "mbrown-uno/Qwen3.8-Flash-Next-GSQ-RCO-Coder-MLX", .rev = "50fa68c5e9cebf53276d8eae8af594fa8b3de9e4", .note = "256 experts, pruned for code, 76 GB"},
    {.name = "full", .title = "Qwen3.8-Flash-Next", .disk_gb = 110, .min_ram_gb = 128, .repo = "mlx-community/Qwen3.8-Flash-Next-4bit-mtp", .rev = "825df623302aeebc434f44ca9122827b04f9a0f1", .note = "512 experts, the original model, 105 GB"},
    {.name = "27b-8bit", .title = "Qwen3.8-27B 8-bit", .disk_gb = 30, .min_ram_gb = 48, .repo = "mlx-community/Qwen3.8-27B-8bit", .rev = "1159008f24a3f97d7afd366fcfee9a79f3bd2b94", .note = "Qwen3.8-27B dense, 8-bit, 29 GB (for LoRA adapters)"},
    {.name = "27b-4bit", .title = "Qwen3.8-27B 4-bit", .disk_gb = 17, .min_ram_gb = 32, .repo = "mlx-community/Qwen3.8-27B-4bit", .rev = "b935172e4bb5dcd0543774a34748fb92422e3027", .note = "Qwen3.8-27B dense, 4-bit, 16 GB"},
    {.name = "27b-pi", .title = "Qwen3.8-27B pi adapter", .disk_gb = 1, .repo = "harness-hub/Qwen3.8-27B-pi-adapted", .rev = "80d05c9051dfd2ae464e1daf4329cb15524caf60", .note = "LoRA adapter for the pi agent on Qwen3.8-27B, 0.6 GB",
     .lora_name = "qwen3.8-pi", .lora_base = "Qwen/Qwen3.8-27B"},
    {.name = "27b-turbo", .title = "Qwen3.8-27B TURBO", .disk_gb = 40, .min_ram_gb = 36, .repo = TURBO_REPO, .rev = TURBO_REV, .only = turbo_files, .gguf_repo = TURBO_GGUF_REPO, .gguf_rev = TURBO_GGUF_REV,
     .gguf_file = "Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf",
     .dir = "DavidAU/Qwen3.8-27B-TURBO-NEO-CODER-MAX-MTP-Q4_K_M",
     .note = "Qwen3.8-27B TURBO Fable Cold Fusion fine-tune (DavidAU), Q4_K_M GGUF with MTP, imported, 20 GB"},
    {.name = "27b-turbo-8bit", .title = "Qwen3.8-27B TURBO 8-bit", .disk_gb = 60, .min_ram_gb = 48, .repo = TURBO_REPO, .rev = TURBO_REV, .only = turbo_files, .gguf_repo = TURBO_GGUF_REPO, .gguf_rev = TURBO_GGUF_REV,
     .gguf_file = "Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q8_0.gguf",
     .dir = "DavidAU/Qwen3.8-27B-TURBO-NEO-CODER-MAX-MTP-Q8_0",
     .note = "the same fine-tune, Q8_0 GGUF with MTP, imported, 30 GB"},
    {.name = "27b-coder390", .title = "Qwen3.8-27B Coder390", .disk_gb = 45, .min_ram_gb = 48, .repo = C390_REPO, .rev = C390_REV, .subdir = "BF16", .only = hf_files,
     .gguf_repo = C390_GGUF_REPO, .gguf_rev = C390_GGUF_REV, .gguf_subdir = "GGUF",
     .gguf_file = "Qwen3.8-27B-Coder390-EfficientThink-Q4LynnStyle-Q8MTP.gguf",
     .dir = "nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Q4LynnStyle-Q8MTP",
     .note = "Qwen3.8-27B Coder390 fine-tune (nerkyor), Q4 LynnStyle GGUF with Q8 MTP, imported, 23 GB"},
    {.name = "27b-coder390-8bit", .title = "Qwen3.8-27B Coder390 8-bit", .disk_gb = 62, .min_ram_gb = 48, .repo = C390_REPO, .rev = C390_REV, .subdir = "BF16", .only = hf_files,
     .gguf_repo = C390_GGUF_REPO, .gguf_rev = C390_GGUF_REV, .gguf_subdir = "GGUF",
     .gguf_file = "Qwen3.8-27B-Coder390-EfficientThink-Q8_0-MTP.gguf",
     .dir = "nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Q8_0-MTP",
     .note = "the same fine-tune, Q8_0 GGUF with MTP, imported, 31 GB"},
    {.name = "27b-fable5", .title = "Qwen3.8-27B Fable-5", .disk_gb = 40, .min_ram_gb = 36, .repo = FABLE_REPO, .rev = FABLE_REV, .only = hf_files,
     .gguf_repo = "mradermacher/Qwen3.8-27B-Fable-5-Coding-Distilled-i1-GGUF", .gguf_rev = "55f3b23db4b7aab28f6e68e8a49be5bc2e076a6c",
     .gguf_file = "Qwen3.8-27B-Fable-5-Coding-Distilled.i1-Q4_K_M.gguf",
     .dir = "khazarai/Qwen3.8-27B-Fable-5-Coding-Distilled-i1-Q4_K_M",
     .note = "Qwen3.8-27B Fable-5 coding distill (khazarai), imatrix Q4_K_M GGUF with MTP, imported, 20 GB"},
    {.name = "27b-fable5-8bit", .title = "Qwen3.8-27B Fable-5 8-bit", .disk_gb = 62, .min_ram_gb = 48, .repo = FABLE_REPO, .rev = FABLE_REV, .only = hf_files,
     .gguf_repo = "mradermacher/Qwen3.8-27B-Fable-5-Coding-Distilled-GGUF", .gguf_rev = "e8eeb91df17f4b8c107dbaaf3edeeff9f9bfb928",
     .gguf_file = "Qwen3.8-27B-Fable-5-Coding-Distilled.Q8_0.gguf",
     .dir = "khazarai/Qwen3.8-27B-Fable-5-Coding-Distilled-Q8_0",
     .note = "the same fine-tune, Q8_0 GGUF with MTP, imported, 31 GB"},
    // Jackrong's Qwopus3.8-27B-Coder-Flash (Apache-2.0), a coding fine-tune of Qwen3.8-27B
    // distilled from Qwen3.8-Flash-Max: mlx-community's conversions, the 27B's exact tensors
    // and quantization, no MTP head
    {.name = "27b-qwopus", .title = "Qwopus3.8-27B Coder-Flash 4-bit", .disk_gb = 17, .min_ram_gb = 32, .repo = "mlx-community/Qwopus3.8-27B-Coder-Flash-4bit",
     .rev = "15aa5286a501c8f0407c1076b5b130702e48a71d", .note = "Qwopus3.8-27B Coder-Flash fine-tune (Jackrong), dense, 4-bit, 16 GB"},
    {.name = "27b-qwopus-8bit", .title = "Qwopus3.8-27B Coder-Flash 8-bit", .disk_gb = 30, .min_ram_gb = 48, .repo = "mlx-community/Qwopus3.8-27B-Coder-Flash-8bit",
     .rev = "9f17e9c1dee159d7d13e62700a0d9ef817bd7143", .note = "the same fine-tune, 8-bit, 29 GB"},
    // Ternary Bonsai 2.5 27B (prism-ml, Apache-2.0): Qwen3.8-27B trained to ternary weights, MLX
    // affine 2-bit in a signed block Hadamard basis (src/bonsai.h); 8.6 GB with the unused vision
    // tower, so 32 GB Macs (fit.h)
    {.name = "bonsai-27b", .title = "Ternary Bonsai 2.5 27B", .disk_gb = 9, .min_ram_gb = 32, .repo = "prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit",
     .rev = "aa432fd0e17612f6684e728d4d3c42b6656bcabb", .only = bonsai_files,
     .note = "Ternary Bonsai 2.5 27B (prism-ml), Qwen3.8-27B in ternary weights, 2-bit, 8.6 GB"},
    // Inkling 2 Mini (thinkingmachines, Apache-2.0): the MLX conversion, dense affine 4-bit
    // with the official NVFP4 / MXFP8 experts; 17.3 GB of weights, so 32 GB Macs (fit.h)
    {.name = "inkling", .title = "Inkling 2 Mini", .disk_gb = 18, .min_ram_gb = 32, .repo = "mlx-community/Inkling-2-Mini-4bit",
     .rev = "9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62", .note = "Inkling 2 Mini, 26B MoE, 3.4B active, 17 GB"},
    // Inkling 2 Mini's DSpark drafter (thinkingmachines, Apache-2.0): mtp.safetensors of the official
    // release, BF16, 0.6 GB; the inkling pack loads it from this folder for speculative decoding
    {.name = "inkling-dspark", .title = "Inkling 2 Mini DSpark drafter", .disk_gb = 1, .min_ram_gb = 0,
     .repo = "thinkingmachines/Inkling-2-Mini", .rev = "b85c3cfa615fc413cc9af3379f491b963f3b586a", .only = dspark_files,
     .dir = "thinkingmachines/Inkling-2-Mini-DSpark", .note = "speculative decoding for inkling (DSpark block drafter), 0.6 GB"},
    // harness-hub's pi adapter for Inkling 2 Mini (Apache-2.0): LoRA r 32 on the attention's q, k,
    // v, o, F32, 54 MB; trained at reasoning effort high (the template's default)
    {.name = "inkling-pi", .title = "Inkling 2 Mini pi adapter", .disk_gb = 1, .repo = "harness-hub/Inkling-2-Mini-pi-adapted",
     .rev = "14b5b5ad446a7686eb9cc9f0accfc4e7e4cb0ec2", .only = adapter_files, .note = "LoRA adapter for the pi agent on Inkling 2 Mini, 54 MB",
     .lora_name = "inkling-pi", .lora_base = "thinkingmachines/Inkling-2-Mini"},
    // Ornith-1.5 (ornith-ai, MIT): the official MLX conversions, affine 4-bit group 64 (routers
    // 8-bit); 19.5 GB of weights for the 35B-A3B (32 GB Macs), 69.6 GB for the 122B with its
    // unused vision tower (96 GB, fit.h). Neither carries the MTP head.
    {.name = "ornith-35b", .title = "Ornith-1.5-35B-A3B", .disk_gb = 20, .min_ram_gb = 32, .repo = "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit",
     .rev = "19504d912fa8fc7622bf6b1de3db5d5d890b1f02", .note = "Ornith-1.5-35B-A3B, 35B MoE, 3B active, 4-bit, 20 GB"},
    {.name = "ornith-122b", .title = "Ornith-1.5-122B", .disk_gb = 70, .min_ram_gb = 96, .repo = "ornith-ai/Ornith-1.5-122B-MLX-4bit",
     .rev = "06a57aba4fbae218efc9716bcdf7d6b3035331c8", .note = "Ornith-1.5-122B, 122B MoE, 4-bit, 70 GB"},
    // Qwen4-35B-A3B (Qwen, Apache-2.0): Flash-Next's architecture at smaller sizes (src/qwen4_35b.c),
    // the mlx-community text-only 4-bit conversion (affine g64, router bf16, no vision tower): 29.2
    // GB, of which 11.5 GB the n-gram tables read by row (48 GB Macs, fit.h); its MTP head (0.5 GB,
    // dense 8-bit, experts 4-bit g64) from mlx-community's -oQ4e-mtp conversion of the same model
    {.name = "qwen4-35b", .title = "Qwen4-35B-A3B", .disk_gb = 33, .min_ram_gb = 48, .repo = "mlx-community/Qwen4-35B-A3B-4bit-text",
     .rev = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f", .note = "Qwen4-35B-A3B, 35B MoE, 3B active, 4-bit, MTP head, 30 GB",
     .mtp_repo = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", .mtp_rev = "1818a053e7a73515b84be7661dd628c4db7e375f",
     .mtp_sha256 = "1fb1c6542adaa512b1a1b18bee606b91684551a05eaea3ed73fff1b48f1b9542"},
    // DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder (ISTA-DASLab, MIT): the GGUF read in place (gguf_pack.h),
    // 192 of 384 experts, 72 GB of weights (96 GB Macs, fit.h) and the 111 GB Engram table read by row
    // from the SSD
    {.name = "deepseek-v41-coder", .title = "DeepSeek-V4.1-Flash Coder", .disk_gb = 190, .min_ram_gb = 96,
     .repo = "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF", .rev = "54229d38d588a66d1c6cff08af7b281b9326c656",
     .only = dsv41_files,
     .note = "DeepSeek-V4.1-Flash Coder, 192 experts, GGUF, 72 GB + 111 GB Engram table read from the SSD"},
};

// Idle timeout of a transfer (between bytes); a stalled connection fails and is retried.
#define IDLE_TIMEOUT_S 300.0

size_t download_npacks(void) {
    const char *x = getenv("SAETTA_EXPERIMENTAL");
    if (x && x[0] && strcmp(x, "0") != 0) return DOWNLOAD_NPACKS;
    size_t n = DOWNLOAD_NPACKS;
    while (n > 0 && download_packs[n - 1].experimental) n--;
    return n;
}

bool download_dir_has_pack(Arena *a, const char *dir) {
    if (file_exists(path_join(a, dir, "config.json"))) return true;
    const char *arch;
    uint64_t hidden;
    return gguf_pack_arch(a, dir, &arch, &hidden) == OK;
}

const DownloadPack *download_find(const char *name) {
    for (size_t i = 0; i < download_npacks(); i++)
        if (strcmp(download_packs[i].name, name) == 0) return &download_packs[i];
    return NULL;
}

Err download_models_dir(Arena *a, char **out) {
    const char *m = getenv("SAETTA_MODELS");
    if (m && m[0]) {
        *out = arena_strdup(a, m);
        return OK;
    }
    const char *home = getenv("HOME");
    if (!home) return "NoHome";
    *out = path_join(a, home, "Models");
    return OK;
}

Err download_pack_dir(Arena *a, const DownloadPack *p, char **out) {
    char *d;
    TRY(download_models_dir(a, &d));
    *out = path_join(a, d, p->dir ? p->dir : p->repo);
    return OK;
}

// (experimental entries, listed with SAETTA_EXPERIMENTAL=1, are not named here; there is none now)
const char *download_usage(void) {
    return "usage: saetta download [coder|full|all|27b-8bit|27b-4bit|27b-pi|27b-turbo|27b-turbo-8bit|27b-coder390|27b-coder390-8bit|27b-fable5|27b-fable5-8bit|27b-qwopus|27b-qwopus-8bit|bonsai-27b|inkling|inkling-dspark|inkling-pi|ornith-35b|ornith-122b|qwen4-35b|deepseek-v41-coder] [--jobs N] [--json]; saetta download --list   (--json: progress as JSON lines on stdout; --list: the models as JSON. Default: qwen4-35b with 48 GB of memory or more, 27b-turbo with 36, 27b-4bit with 32; all = coder and "
           "full; into $SAETTA_MODELS, default ~/Models)\n";
}

typedef struct {
    const char *path;  // relative to the repo
    const char *local; // relative to the pack folder (path without the pack's subdir)
    uint64_t size;
    const char *sha256; // LFS files, else NULL
    const char *git_oid; // git blob SHA-1 otherwise
} Item;

typedef struct {
    const DownloadPack *pack;
    const char *root;
    const char *token;
    const Item *items;
    size_t n_items;
    _Atomic size_t next;
    _Atomic uint64_t done_bytes;
    _Atomic uint32_t failed;
    _Atomic uint32_t files_done;
} Shared;

// An HTTP transport error message, returned as the Err (per thread, valid until the next).
static _Thread_local char http_err[256];

static Err http_error(const char *msg) {
    snprintf(http_err, sizeof http_err, "%s", msg[0] ? msg : "HttpFailed");
    return http_err;
}

static const char *hf_token(Arena *a) {
    const char *t = getenv("HF_TOKEN");
    if (t && t[0]) return t;
    const char *home = getenv("HOME");
    if (!home) return NULL;
    char *path = path_join(a, path_join(a, path_join(a, home, ".cache"), "huggingface"), "token");
    char *text;
    size_t len;
    if (read_file(path, 4096, &text, &len)) return NULL;
    Str s = str_trim(str_n(text, len));
    char *r = s.len > 0 ? str_z(a, s) : NULL;
    free(text);
    return r;
}

static double gb(uint64_t b) { return (double)b / 1e9; }

// --json: progress as JSON lines on stdout (Saetta.app), beside the text on stderr.
static bool json_events;
static const char *json_pack = "";

static void ev(const char *kind, const char *extra_fmt, ...) __attribute__((format(printf, 2, 3)));
static void ev(const char *kind, const char *extra_fmt, ...) {
    if (!json_events) return;
    Buf b = {0};
    buf_printf(&b, "{\"event\":\"%s\",\"pack\":", kind);
    json_write_string(&b, str(json_pack));
    if (extra_fmt && extra_fmt[0]) {
        va_list ap;
        va_start(ap, extra_fmt);
        buf_addc(&b, ',');
        buf_vprintf(&b, extra_fmt, ap);
        va_end(ap);
    }
    buf_adds(&b, "}\n");
    fwrite(b.ptr, 1, b.len, stdout);
    fflush(stdout);
    buf_free(&b);
}

static void ev_str(const char *kind, const char *key, const char *val) {
    if (!json_events) return;
    Buf v = {0};
    json_write_string(&v, str(val ? val : ""));
    buf_addc(&v, 0);
    ev(kind, "\"%s\":%s", key, v.ptr);
    buf_free(&v);
}

static void fixed(char *out, double x, int prec) { fmt_fixed(out, 64, x, prec); }

static void progress(Shared *sh, uint64_t need, uint64_t t0, bool final) {
    uint64_t done = atomic_load_explicit(&sh->done_bytes, memory_order_acquire);
    double s = (double)(now_ns() - t0) / 1e9;
    double rate = s > 0 ? (double)done / s : 0;
    double left = rate > 0 ? (double)(need > done ? need - done : 0) / rate : 0;
    char a[64], b[64], c[64];
    fixed(a, gb(done), 1);
    fixed(b, gb(need), 1);
    fixed(c, rate / 1e6, 0);
    ev("progress", "\"done\":%llu,\"need\":%llu,\"rate\":%.0f,\"files_done\":%u,\"files\":%zu,\"eta_s\":%.0f",
       (unsigned long long)done, (unsigned long long)need, rate, atomic_load_explicit(&sh->files_done, memory_order_acquire),
       sh->n_items, left);
    dbg("\r  %s / %s GB  %s MB/s  %u/%zu files  ETA %llum%02llus   %s", a, b, c,
        atomic_load_explicit(&sh->files_done, memory_order_acquire), sh->n_items,
        (unsigned long long)(left / 60), (unsigned long long)fmod(left, 60), final ? "\n" : "");
}

static int sink_buf(void *ctx, int status, const void *p, size_t n) {
    buf_add(ctx, p, n);
    return 0;
}

// The revision's files, from https://huggingface.co/api/models/<repo>/tree/<rev>?recursive=true
static Err list_files(Arena *a, const DownloadPack *p, const char *token, Item **out, size_t *n_out) {
    char *url = arena_printf(a, "https://huggingface.co/api/models/%s/tree/%s?recursive=true", p->repo, p->rev);
    sx_header h[3] = {{"accept-encoding", "identity"}, {"user-agent", "saetta"}, {0}};
    size_t nh = 2;
    if (token) h[nh++] = (sx_header){"authorization", arena_printf(a, "Bearer %s", token)};
    Buf body = {0};
    int status = 0;
    char err[256] = "";
    if (sx_http("GET", url, h, nh, NULL, 0, IDLE_TIMEOUT_S, sink_buf, &body, &status, err, sizeof err) != 0) {
        buf_free(&body);
        return http_error(err);
    }
    if (status != 200) {
        dbg("saetta download: listing %s failed: HTTP %d\n", p->repo, status);
        buf_free(&body);
        return "ListFailed";
    }
    Str text = str_n(arena_dup(a, body.ptr ? body.ptr : "", body.len), body.len);
    buf_free(&body);
    JValue *v;
    TRY(json_parse(a, text, true, &v));
    if (!json_is(v, J_ARRAY)) return "BadListing";
    VEC(Item) items = {0};
    for (size_t i = 0; i < v->arr.len; i++) {
        JValue *e = v->arr.items[i];
        if (!json_is(e, J_OBJECT)) continue;
        JValue *ty = json_get(e, "type");
        if (!ty) continue;
        if (!json_is(ty, J_STRING) || !str_eqz(ty->s, "file")) continue;
        JValue *path = json_get(e, "path"), *size = json_get(e, "size"), *oid = json_get(e, "oid");
        if (!json_is(path, J_STRING) || !json_is(size, J_INTEGER) || !json_is(oid, J_STRING)) continue;
        const char *sha = NULL;
        JValue *l = json_get(e, "lfs");
        if (json_is(l, J_OBJECT)) {
            JValue *o = json_get(l, "oid");
            if (json_is(o, J_STRING)) sha = o->s.ptr;
        }
        // a path must stay inside the pack folder
        if (str_find(path->s, S(".."), 0) >= 0 || (path->s.len > 0 && path->s.ptr[0] == '/')) {
            vec_free(&items);
            return "BadListing";
        }
        // a subdir's files land at the pack folder's root; the others are not fetched
        Str local = path->s;
        if (p->subdir) {
            Str pre = str(p->subdir);
            if (local.len <= pre.len + 1 || memcmp(local.ptr, pre.ptr, pre.len) != 0 || local.ptr[pre.len] != '/') continue;
            local = str_n(local.ptr + pre.len + 1, local.len - pre.len - 1);
        }
        if (p->only) {
            bool keep = false;
            for (const char *const *f = p->only; *f && !keep; f++) keep = str_eqz(local, *f);
            if (!keep) continue;
        }
        vec_push(&items, ((Item){.path = path->s.ptr, .local = local.ptr, .size = (uint64_t)size->i, .sha256 = sha, .git_oid = oid->s.ptr}));
    }
    if (items.len == 0) {
        vec_free(&items);
        return "BadListing";
    }
    *out = arena_dup(a, items.ptr, items.len * sizeof(Item));
    *n_out = items.len;
    vec_free(&items);
    return OK;
}

typedef struct {
    bool is_sha256;
    Sha256 s256;
    Sha1 s1;
} Hasher;

static void hasher_init(Hasher *h, const Item *it) {
    h->is_sha256 = it->sha256 != NULL;
    if (h->is_sha256) {
        sha256_init(&h->s256);
    } else {
        sha1_init(&h->s1);
        char hdr[64];
        int n = snprintf(hdr, sizeof hdr, "blob %llu", (unsigned long long)it->size);
        sha1_update(&h->s1, hdr, (size_t)n + 1); // with the NUL
    }
}

static void hasher_update(Hasher *h, const void *p, size_t n) {
    if (h->is_sha256) sha256_update(&h->s256, p, n);
    else sha1_update(&h->s1, p, n);
}

static Err pwrite_all(int fd, const void *p, size_t n, off_t off) {
    const char *c = p;
    while (n) {
        ssize_t w = pwrite(fd, c, n, off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return err_errno(errno);
        }
        c += w;
        n -= (size_t)w;
        off += w;
    }
    return OK;
}

// Body sink of one file transfer.
typedef struct {
    Shared *sh;
    const Item *it;
    Hasher *h;
    int fd;
    uint64_t off;
    uint64_t *counted;
    bool started;
    bool full; // the expected size is in: the rest of the body is not read (as Zig)
    Err err;
} Fetch;

// The status check done once the response head is in.
static Err on_status(Fetch *f, int status) {
    if (status == 206) {
        if (f->off == 0) return "UnexpectedPartial";
    } else if (status == 200) {
        if (f->off > 0) {
            // the server ignored the range: start over
            atomic_fetch_sub_explicit(&f->sh->done_bytes, *f->counted, memory_order_acq_rel);
            *f->counted = 0;
            f->off = 0;
            hasher_init(f->h, f->it);
            if (ftruncate(f->fd, 0) != 0) return err_errno(errno);
        }
    } else return "HttpStatus";
    return OK;
}

static int sink_file(void *ctx, int status, const void *p, size_t n) {
    Fetch *f = ctx;
    if (!f->started) {
        f->started = true;
        f->err = on_status(f, status);
        if (f->err) return 1;
    }
    if (n == 0) return 0;
    // Zig read while off < size: bytes past the expected size are never written or hashed
    if (n > f->it->size - f->off) n = (size_t)(f->it->size - f->off);
    f->err = pwrite_all(f->fd, p, n, (off_t)f->off);
    if (f->err) return 1;
    hasher_update(f->h, p, n);
    f->off += n;
    *f->counted += n;
    atomic_fetch_add_explicit(&f->sh->done_bytes, n, memory_order_acq_rel);
    if (f->off == f->it->size) {
        f->full = true;
        return 1; // stop the transfer
    }
    return 0;
}

static Err fetch_body(Shared *sh, const Item *it, int fd, Hasher *h, uint64_t *off, uint64_t *counted) {
    char url[1024], range[64], auth[256];
    if ((size_t)snprintf(url, sizeof url, "https://huggingface.co/%s/resolve/%s/%s", sh->pack->repo, sh->pack->rev, it->path) >= sizeof url)
        return "NoSpaceLeft";
    snprintf(range, sizeof range, "bytes=%llu-", (unsigned long long)*off);
    sx_header hd[4] = {{"accept-encoding", "identity"}, {"user-agent", "saetta"}, {0}, {0}};
    size_t nh = 2;
    if (*off > 0) hd[nh++] = (sx_header){"range", range};
    if (sh->token) {
        if ((size_t)snprintf(auth, sizeof auth, "Bearer %s", sh->token) >= sizeof auth) return "NoSpaceLeft";
        hd[nh++] = (sx_header){"authorization", auth};
    }
    Fetch f = {.sh = sh, .it = it, .h = h, .fd = fd, .off = *off, .counted = counted};
    int status = 0;
    char err[256] = "";
    int rc = sx_http("GET", url, hd, nh, NULL, 0, IDLE_TIMEOUT_S, sink_file, &f, &status, err, sizeof err);
    *off = f.off;
    if (f.err) return f.err;
    if (rc != 0 && !f.full) return f.started ? "ReadFailed" : http_error(err);
    if (!f.started) TRY(on_status(&f, status)); // an empty body
    *off = f.off;
    if (*off != it->size) return "ShortBody";
    return OK;
}

static Err fetch_one(Shared *sh, const Item *it) {
    char dest[512], part[512];
    if ((size_t)snprintf(dest, sizeof dest, "%s/%s", sh->root, it->local) >= sizeof dest) return "NoSpaceLeft";
    if ((size_t)snprintf(part, sizeof part, "%s.part", dest) >= sizeof part) return "NoSpaceLeft";
    char *slash = strrchr(dest, '/');
    if (slash && slash != dest) {
        *slash = 0;
        Err e = mkdir_p(dest);
        *slash = '/';
        TRY(e);
    }
    int fd = open(part, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
    if (fd < 0) return err_errno(errno);
    Err e = OK;
    uint8_t *chunk = NULL;
    uint64_t counted = 0; // bytes of this file added to done_bytes
    struct stat st;
    if (fstat(fd, &st) != 0) {
        e = err_errno(errno);
        goto out;
    }
    uint64_t off = (uint64_t)st.st_size;
    if (off > it->size) {
        // a longer .part than the file: start over from an empty one
        off = 0;
        if (ftruncate(fd, 0) != 0) {
            e = err_errno(errno);
            goto out;
        }
    }

    Hasher h;
    hasher_init(&h, it);
    const size_t chunk_len = 4 << 20;
    chunk = xmalloc(chunk_len);
    // rehash what a previous run already wrote
    uint64_t pos = 0;
    while (pos < off) {
        size_t want = (size_t)MIN((uint64_t)chunk_len, off - pos);
        size_t got = 0;
        while (got < want) {
            ssize_t r = pread(fd, chunk + got, want - got, (off_t)(pos + got));
            if (r < 0 && errno == EINTR) continue;
            if (r < 0) {
                e = err_errno(errno);
                goto out;
            }
            if (r == 0) break;
            got += (size_t)r;
        }
        if (got == 0) break;
        hasher_update(&h, chunk, got);
        pos += got;
    }
    off = pos;
    atomic_fetch_add_explicit(&sh->done_bytes, off, memory_order_acq_rel);
    counted = off;

    if (off < it->size) {
        e = fetch_body(sh, it, fd, &h, &off, &counted);
        if (e) goto fail;
    }

    // verify, then move into place
    char got_hex[2 * SHA256_LEN + 1];
    if (h.is_sha256) {
        uint8_t d[SHA256_LEN];
        sha256_final(&h.s256, d);
        hash_hex(d, sizeof d, got_hex);
    } else {
        uint8_t d[SHA1_LEN];
        sha1_final(&h.s1, d);
        hash_hex(d, sizeof d, got_hex);
    }
    const char *want_hex = it->sha256 ? it->sha256 : it->git_oid;
    if (strlen(got_hex) != strlen(want_hex) || strcasecmp(got_hex, want_hex) != 0) {
        unlink(part);
        e = "HashMismatch";
        goto fail;
    }
    if (rename(part, dest) != 0) {
        e = err_errno(errno);
        goto fail;
    }
    goto out;
fail:
    atomic_fetch_sub_explicit(&sh->done_bytes, counted, memory_order_acq_rel);
out:
    free(chunk);
    close(fd);
    return e;
}

static void *worker(void *p) {
    Shared *sh = p;
    for (;;) {
        size_t k = atomic_fetch_add_explicit(&sh->next, 1, memory_order_acq_rel);
        if (k >= sh->n_items) return NULL;
        const Item *it = &sh->items[k];
        for (uint32_t attempt = 0;; attempt++) {
            Err e = fetch_one(sh, it);
            if (!e) {
                atomic_fetch_add_explicit(&sh->files_done, 1, memory_order_acq_rel);
                break;
            }
            if (strcmp(e, "HashMismatch") == 0 || attempt >= 5) {
                dbg("\n  %s: %s\n", it->path, e);
                atomic_fetch_add_explicit(&sh->failed, 1, memory_order_acq_rel);
                break;
            }
            sleep(2u << attempt);
        }
    }
}

// std.mem.sort (stable): largest first.
static void sort_by_size_desc(Item *v, size_t n) {
    for (size_t i = 1; i < n; i++) {
        Item x = v[i];
        size_t j = i;
        while (j > 0 && x.size > v[j - 1].size) {
            v[j] = v[j - 1];
            j--;
        }
        v[j] = x;
    }
}

// Fetches the files of p->repo at p->rev (those in p->only, if set) into root.
static Err fetch_repo(Arena *a, const DownloadPack *p, const char *root, const char *token, size_t jobs) {
    Item *all;
    size_t n_all;
    TRY(list_files(a, p, token, &all, &n_all));

    // keep files already present at their full size
    Item *todo = ARENA_ARRAY(a, Item, n_all);
    size_t n_todo = 0;
    uint64_t total = 0, have = 0;
    for (size_t i = 0; i < n_all; i++) {
        const Item *it = &all[i];
        total += it->size;
        char *dest = path_join(a, root, it->local);
        struct stat st;
        if (stat(dest, &st) != 0) {
            todo[n_todo++] = *it;
            continue;
        }
        if ((uint64_t)st.st_size == it->size) have += it->size;
        else todo[n_todo++] = *it;
    }
    char x[64], y[64];
    if (n_todo == 0) {
        fixed(x, gb(total), 1);
        dbg("  all %zu files present (%s GB)\n", n_all, x);
        ev("present", "\"files\":%zu,\"bytes\":%llu", n_all, (unsigned long long)total);
        return OK;
    }
    // largest first, so the long transfers overlap
    sort_by_size_desc(todo, n_todo);
    uint64_t need = 0;
    for (size_t i = 0; i < n_todo; i++) need += todo[i].size;
    fixed(x, gb(need), 1);
    fixed(y, gb(have), 1);
    dbg("  %zu of %zu files to fetch, %s GB (%s GB present)\n", n_todo, n_all, x, y);

    Shared sh = {.pack = p, .root = root, .token = token, .items = todo, .n_items = n_todo};
    size_t n = MIN(jobs, n_todo);
    pthread_t *threads = ARENA_ARRAY(a, pthread_t, n);
    for (size_t i = 0; i < n; i++) {
        int rc = pthread_create(&threads[i], NULL, worker, &sh);
        if (rc != 0) die("saetta download: cannot start a thread: %s\n", err_errno(rc));
    }

    uint64_t t0 = now_ns();
    while (atomic_load_explicit(&sh.files_done, memory_order_acquire) + atomic_load_explicit(&sh.failed, memory_order_acquire) < n_todo) {
        sleep(1);
        progress(&sh, need, t0, false);
    }
    for (size_t i = 0; i < n; i++) pthread_join(threads[i], NULL);
    progress(&sh, need, t0, true);
    uint32_t failed = atomic_load_explicit(&sh.failed, memory_order_acquire);
    if (failed > 0) {
        dbg("saetta download: %u file(s) failed; run the same command again to resume\n", failed);
        return "DownloadFailed";
    }
    dbg("  done: %s\n", root);
    return OK;
}

// ---- an MTP head from another repo (DownloadPack.mtp_repo) ----

// SHA-256 of the file at path, as hex. Errors: errno names.
static Err file_sha256_hex(const char *path, char hex[2 * SHA256_LEN + 1]) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return err_errno(errno);
    Sha256 sh;
    sha256_init(&sh);
    uint8_t *buf = malloc(8u << 20);
    if (!buf) {
        close(fd);
        return "AllocFailed";
    }
    ssize_t r;
    while ((r = read(fd, buf, 8u << 20)) > 0) sha256_update(&sh, buf, (size_t)r);
    Err e = r < 0 ? err_errno(errno) : OK;
    free(buf);
    close(fd);
    uint8_t dig[SHA256_LEN];
    sha256_final(&sh, dig);
    for (size_t i = 0; i < SHA256_LEN; i++) snprintf(hex + 2 * i, 3, "%02x", dig[i]);
    return e;
}

// GET url (bytes [from, to) when to > from) into body; a status other than 200/206 is an error.
static Err http_get(Arena *a, const char *url, const char *token, uint64_t from, uint64_t to, Buf *body) {
    sx_header h[4] = {{"accept-encoding", "identity"}, {"user-agent", "saetta"}, {0}, {0}};
    size_t nh = 2;
    if (to > from) h[nh++] = (sx_header){"range", arena_printf(a, "bytes=%llu-%llu", (unsigned long long)from, (unsigned long long)(to - 1))};
    if (token) h[nh++] = (sx_header){"authorization", arena_printf(a, "Bearer %s", token)};
    int status = 0;
    char err[256] = "";
    for (int attempt = 0;; attempt++) {
        body->len = 0;
        if (sx_http("GET", url, h, nh, NULL, 0, IDLE_TIMEOUT_S, sink_buf, body, &status, err, sizeof err) == 0) break;
        if (attempt == 3) return http_error(err);
        usleep(1000000u << attempt);
    }
    if (status != 200 && status != 206) {
        dbg("saetta download: %s: HTTP %d\n", url, status);
        return "HttpStatus";
    }
    if (to > from && body->len != to - from) return "ShortBody";
    return OK;
}

typedef struct {
    const char *name, *dtype;
    const JValue *shape;
    const char *file; // the shard
    uint64_t at, len; // absolute offset in the shard, bytes
} MtpTensor;

static int mtp_cmp(const void *x, const void *y) { return strcmp(((const MtpTensor *)x)->name, ((const MtpTensor *)y)->name); }

static Err json_of(Arena *a, const Buf *b, JValue **out) {
    return json_parse(a, str_n(arena_dup(a, b->ptr ? b->ptr : "", b->len), b->len), true, out);
}

// Writes <root>/mtp.safetensors: p->mtp_repo's mtp.* tensors in name order, with the
// quantization of their modules (its config.json's) as header metadata, then checks the file
// against p->mtp_sha256. Kept when present.
static Err fetch_mtp(Arena *a, const DownloadPack *p, const char *root, const char *token) {
    const char *dest = path_join(a, root, "mtp.safetensors");
    if (file_exists(dest)) {
        // kept when it is the pinned file; replaced otherwise (an older pin, a damaged copy)
        char have[2 * SHA256_LEN + 1];
        if (!p->mtp_sha256 || (!file_sha256_hex(dest, have) && !strcmp(have, p->mtp_sha256))) {
            dbg("  MTP head present: %s\n", dest);
            return OK;
        }
        dbg("  MTP head at %s is not the pinned one: fetching it again\n", dest);
    }
    dbg("  MTP head: %s at %.7s (its mtp.* tensors only)\n", p->mtp_repo, p->mtp_rev);
    const char *base = arena_printf(a, "https://huggingface.co/%s/resolve/%s/", p->mtp_repo, p->mtp_rev);
    Buf b = {0};
    JValue *idx, *cfg;
    Err e = http_get(a, arena_printf(a, "%smodel.safetensors.index.json", base), token, 0, 0, &b);
    if (!e) e = json_of(a, &b, &idx);
    if (!e) e = http_get(a, arena_printf(a, "%sconfig.json", base), token, 0, 0, &b);
    if (!e) e = json_of(a, &b, &cfg);
    const JValue *wm = e ? NULL : json_get(idx, "weight_map");
    if (!e && !json_is(wm, J_OBJECT)) e = "BadIndex";
    VEC(MtpTensor) ts = {0};
    // each shard holding mtp.* tensors: its header, once
    for (size_t i = 0; !e && i < wm->obj.len; i++) {
        const JMember *m = &wm->obj.items[i];
        if (!str_starts(m->key, S("mtp.")) || !json_is(m->val, J_STRING)) continue;
        bool seen = false;
        for (size_t k = 0; k < ts.len && !seen; k++) seen = str_eqz(m->val->s, ts.ptr[k].file);
        if (seen) continue;
        const char *file = m->val->s.ptr, *url = arena_printf(a, "%s%s", base, file);
        uint64_t hl;
        JValue *h;
        if ((e = http_get(a, url, token, 0, 8, &b))) break;
        memcpy(&hl, b.ptr, 8);
        if (hl == 0 || hl > (64u << 20)) e = "BadHeader";
        if (!e) e = http_get(a, url, token, 8, 8 + hl, &b);
        if (!e) e = json_of(a, &b, &h);
        if (!e && !json_is(h, J_OBJECT)) e = "BadHeader";
        for (size_t k = 0; !e && k < h->obj.len; k++) {
            const JMember *t = &h->obj.items[k];
            const JValue *f = json_get(wm, str_z(a, t->key));
            if (!str_starts(t->key, S("mtp.")) || !json_is(f, J_STRING) || !str_eqz(f->s, file)) continue;
            const JValue *dt = json_get(t->val, "dtype"), *sh = json_get(t->val, "shape"), *of = json_get(t->val, "data_offsets");
            // written back into a JSON header unescaped: plain names and dtypes only; a tensor
            // that is not empty and lies inside the shard
            bool plain = true;
            for (size_t c = 0; c < t->key.len; c++) plain = plain && t->key.ptr[c] > 0x20 && t->key.ptr[c] != '"' && t->key.ptr[c] != '\\';
            if (!plain || !json_is(dt, J_STRING) || !json_is(sh, J_ARRAY) || !json_is(of, J_ARRAY) || of->arr.len != 2 ||
                !json_is(of->arr.items[0], J_INTEGER) || !json_is(of->arr.items[1], J_INTEGER) || of->arr.items[0]->i < 0 ||
                of->arr.items[1]->i <= of->arr.items[0]->i || strpbrk(dt->s.ptr, "\"\\") != NULL) {
                e = "BadHeader";
                break;
            }
            vec_push(&ts, ((MtpTensor){.name = str_z(a, t->key), .dtype = dt->s.ptr, .shape = sh, .file = file,
                                       .at = 8 + hl + (uint64_t)of->arr.items[0]->i,
                                       .len = (uint64_t)(of->arr.items[1]->i - of->arr.items[0]->i)}));
        }
    }
    if (!e && ts.len == 0) e = "NoMtpHead";
    if (e) {
        buf_free(&b);
        vec_free(&ts);
        return e;
    }
    qsort(ts.ptr, ts.len, sizeof *ts.ptr, mtp_cmp);
    // the quantization of its modules: config.json's default and each mtp module's own entry
    const JValue *q = json_get(cfg, "quantization");
    Buf qj = {0};
    uint32_t db = 4, dg = 64;
    if (json_is(q, J_OBJECT)) {
        const JValue *x = json_get(q, "bits"), *y = json_get(q, "group_size");
        if (json_is(x, J_INTEGER)) db = (uint32_t)x->i;
        if (json_is(y, J_INTEGER)) dg = (uint32_t)y->i;
    }
    buf_printf(&qj, "{\\\"bits\\\":%u,\\\"group_size\\\":%u", db, dg);
    for (size_t i = 0; i < ts.len; i++) {
        Str n = str(ts.ptr[i].name);
        if (!str_ends(n, S(".scales"))) continue;
        const char *mod = arena_strndup(a, n.ptr, n.len - 7);
        const JValue *en = json_is(q, J_OBJECT) ? json_get(q, mod) : NULL;
        if (!en && json_is(q, J_OBJECT)) en = json_get(q, arena_printf(a, "language_model.%s", mod));
        const JValue *x = json_get(en, "bits"), *y = json_get(en, "group_size");
        if (json_is(x, J_INTEGER) && json_is(y, J_INTEGER))
            buf_printf(&qj, ",\\\"%s\\\":{\\\"bits\\\":%lld,\\\"group_size\\\":%lld}", mod, (long long)x->i, (long long)y->i);
    }
    buf_adds(&qj, "}");
    // the header: tensors in name order, back to back
    Buf hd = {0};
    buf_adds(&hd, "{");
    uint64_t off = 0;
    for (size_t i = 0; i < ts.len; i++) {
        const MtpTensor *t = &ts.ptr[i];
        buf_printf(&hd, "\"%s\":{\"dtype\":\"%s\",\"shape\":[", t->name, t->dtype);
        for (size_t k = 0; k < t->shape->arr.len; k++)
            buf_printf(&hd, "%s%lld", k ? "," : "", json_is(t->shape->arr.items[k], J_INTEGER) ? (long long)t->shape->arr.items[k]->i : 0ll);
        buf_printf(&hd, "],\"data_offsets\":[%llu,%llu]},", (unsigned long long)off, (unsigned long long)(off + t->len));
        off += t->len;
    }
    buf_printf(&hd, "\"__metadata__\":{\"format\":\"mlx\",\"source\":\"%s@%s\",\"quantization\":\"%.*s\"}}", p->mtp_repo, p->mtp_rev,
               (int)qj.len, qj.ptr);
    buf_free(&qj);
    while (hd.len % 8) buf_addc(&hd, ' ');
    const char *part = path_join(a, root, "mtp.safetensors.part");
    int fd = open(part, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
    if (fd < 0) e = err_errno(errno);
    Sha256 sh;
    sha256_init(&sh);
    uint64_t hl = hd.len, at = 0;
    if (!e) e = pwrite_all(fd, &hl, 8, 0);
    if (!e) e = pwrite_all(fd, hd.ptr, hd.len, 8);
    sha256_update(&sh, &hl, 8);
    sha256_update(&sh, hd.ptr, hd.len);
    at = 8 + hd.len;
    buf_free(&hd);
    char x[64], y[64];
    fixed(y, gb(off), 2);
    for (size_t i = 0; !e && i < ts.len; i++) {
        const MtpTensor *t = &ts.ptr[i];
        e = http_get(a, arena_printf(a, "%s%s", base, t->file), token, t->at, t->at + t->len, &b);
        if (!e) e = pwrite_all(fd, b.ptr, b.len, (off_t)at);
        if (!e) sha256_update(&sh, b.ptr, b.len);
        at += t->len;
        fixed(x, gb(at), 2);
        dbg("\r  %s / %s GB  %zu/%zu tensors", x, y, i + 1, ts.len);
    }
    dbg("\n");
    if (fd >= 0 && close(fd) != 0 && !e) e = err_errno(errno);
    buf_free(&b);
    vec_free(&ts);
    uint8_t dig[SHA256_LEN];
    sha256_final(&sh, dig);
    char hex[2 * SHA256_LEN + 1];
    for (size_t i = 0; i < SHA256_LEN; i++) snprintf(hex + 2 * i, 3, "%02x", dig[i]);
    if (!e && p->mtp_sha256 && strcmp(hex, p->mtp_sha256) != 0) {
        dbg("saetta download: the MTP head's SHA-256 is %s, expected %s\n", hex, p->mtp_sha256);
        e = "HashMismatch";
    }
    if (!e && rename(part, dest) != 0) e = err_errno(errno);
    if (e) {
        unlink(part);
        return e;
    }
    dbg("  done: %s (sha256 %s)\n", dest, hex);
    return OK;
}

static Err one(Arena *a, const DownloadPack *p, const char *token, size_t jobs) {
    char *root;
    TRY(download_pack_dir(a, p, &root));
    dbg("saetta download: %s (%s)\n  %s at %.7s\n  into %s\n", p->name, p->note, p->repo, p->rev, root);
    json_pack = p->name;
    ev_str("start", "dir", root);
    // an imported pack is complete once model.safetensors exists (gguf_import renames it into
    // place last); its config.json differs from the repo's, so the repo is not fetched again
    const char *st = path_join(a, root, "model.safetensors");
    if (p->gguf_file && file_exists(st)) {
        dbg("  imported pack present: %s\n", st);
        return OK;
    }
    TRY(fetch_repo(a, p, root, token, jobs));
    if (p->mtp_repo) {
        // the pack runs without its head (prompt lookup only): a failure here is a warning
        Err me = fetch_mtp(a, p, root, token);
        if (me) dbg("saetta download: warning: the MTP head was not fetched (%s); the model runs without it. Run the same command again to retry.\n", me);
    }
    if (!p->gguf_file) return OK;
    DownloadPack g = {.name = p->name, .repo = p->gguf_repo, .rev = p->gguf_rev, .subdir = p->gguf_subdir,
                      .only = (const char *const[]){p->gguf_file, NULL}};
    dbg("  %s at %.7s: %s%s%s\n", g.repo, g.rev, p->gguf_subdir ? p->gguf_subdir : "", p->gguf_subdir ? "/" : "", p->gguf_file);
    TRY(fetch_repo(a, &g, root, token, jobs));
    const char *gf = path_join(a, root, p->gguf_file);
    dbg("  importing the GGUF into a saetta pack\n");
    ev("import", NULL);
    TRY(gguf_import(gf, root, root));
    if (unlink(gf) != 0) dbg("  could not delete %s: %s\n", gf, strerror(errno));
    else dbg("  deleted the GGUF (%s)\n", p->gguf_file);
    return OK;
}

static Err run_in(Arena *a, const char *const *args, size_t n) {
    // no name: the pack this Mac's memory suits (fit.h)
    const char *which = NULL;
    size_t jobs = 4;
    for (size_t i = 0; i < n; i++) {
        if (strcmp(args[i], "--jobs") == 0 && i + 1 < n) {
            i += 1;
            uint64_t j;
            TRY(parse_u64(str(args[i]), &j));
            jobs = (size_t)CLAMP(j, 1, 16);
        } else if (strcmp(args[i], "--json") == 0) {
            json_events = true;
        } else which = args[i];
    }
    if (!which) which = fit_default_pack();
    if (!which) {
        dbg("saetta download: this Mac has %llu GB of memory.\n", (unsigned long long)(fit_ram_bytes() >> 30));
        fit_suggest(fit_ram_bytes());
        return "NotEnoughMemory";
    }
    const char *token = hf_token(a);
    const uint64_t ram = fit_ram_bytes();
    const char *ig = getenv("SAETTA_IGNORE_MEMORY");
    const bool ignore = ig && strcmp(ig, "0") != 0;
    if (strcmp(which, "all") == 0) {
        size_t got = 0;
        for (size_t i = 0; i < DOWNLOAD_NFLASH; i++) {
            const DownloadPack *p = &download_packs[i];
            if (ram && !ignore && ((uint64_t)p->min_ram_gb << 30) > ram) {
                dbg("saetta download: %s skipped: it needs a Mac with %u GB of memory or more; this one has %llu GB.\n", p->name,
                    p->min_ram_gb, (unsigned long long)(ram >> 30));
                continue;
            }
            TRY(one(a, p, token, jobs));
            got++;
        }
        return got ? OK : "NotEnoughMemory";
    }
    const DownloadPack *p = download_find(which);
    if (!p) {
        dbg("saetta download: unknown pack '%s'\n%s", which, download_usage());
        return "UnknownPack";
    }
    // a pack that cannot run here is not downloaded (SAETTA_IGNORE_MEMORY=1 fetches it anyway)
    if (ram && p->min_ram_gb && ((uint64_t)p->min_ram_gb << 30) > ram && !ignore) {
        dbg("saetta download: %s needs a Mac with %u GB of memory or more; this one has %llu GB.\n", p->name, p->min_ram_gb,
            (unsigned long long)(ram >> 30));
        fit_suggest(ram);
        return "NotEnoughMemory";
    }
    return one(a, p, token, jobs);
}

Err download_run(const char *const *args, size_t n) {
    Arena a = {0};
    Err e = run_in(&a, args, n);
    if (e) ev_str("error", "error", e);
    else ev("done", NULL);
    arena_reset(&a);
    return e;
}

// ---- LoRA adapters ---------------------------------------------------------------------------------

static Err lora_push(Arena *a, const char *spec, DownloadLoras *out) {
    char *list = arena_strdup(a, spec);
    bool any = false;
    for (char *tok = strtok(list, ","); tok; tok = strtok(NULL, ",")) {
        const char *eq = strchr(tok, '=');
        if (!eq || eq == tok || !eq[1]) {
            dbg("saetta: --lora-modules wants name=path, got %s\n", tok);
            return "BadLoraModule";
        }
        if (out->n == out->cap) {
            size_t cap = out->cap ? out->cap * 2 : 4;
            const char **v = ARENA_ARRAY(a, const char *, cap);
            if (out->n) memcpy(v, out->v, out->n * sizeof *v);
            out->v = v;
            out->cap = cap;
        }
        out->v[out->n++] = tok;
        any = true;
    }
    if (!any) {
        dbg("saetta: --lora-modules wants name=path, got \"%s\"\n", spec);
        return "BadLoraModule";
    }
    return OK;
}

Err download_lora_add(Arena *a, const char *spec, DownloadLoras *out) { return lora_push(a, spec, out); }

Err download_lora_args(Arena *a, const char *const *args, size_t n, size_t *i, DownloadLoras *out) {
    size_t k = *i;
    for (; k + 1 < n && args[k + 1][0] != '-'; k++) TRY(lora_push(a, args[k + 1], out));
    if (k == *i) {
        dbg("saetta: --lora-modules wants name=path [name=path ...]\n");
        return "NoLoraModules";
    }
    *i = k;
    return OK;
}

Err download_lora_dir(Arena *a, const char *path, char **out) {
    struct stat st;
    if (stat(path, &st) == 0) {
        *out = arena_strdup(a, path);
        return OK;
    }
    const DownloadPack *dp = download_find(path);
    if (dp) return download_pack_dir(a, dp, out);
    char *md;
    TRY(download_models_dir(a, &md));
    *out = path_join(a, md, path);
    return OK;
}

static const char *last_part(const char *p) {
    size_t n = strlen(p);
    while (n > 1 && p[n - 1] == '/') n--;
    size_t b = n;
    while (b > 0 && p[b - 1] != '/') b--;
    static _Thread_local char buf[256];
    snprintf(buf, sizeof buf, "%.*s", (int)(n - b), p + b);
    return buf;
}

const char *download_lora_name(Arena *a, const char *path) {
    const DownloadPack *dp = download_find(path);
    if (dp && dp->lora_name) return dp->lora_name;
    char *s = arena_strdup(a, last_part(path));
    for (char *c = s; *c; c++) *c = (char)tolower((unsigned char)*c);
    return s;
}

static JValue *lora_config(Arena *a, const char *dir) {
    char *text;
    size_t len;
    if (read_file(path_join(a, dir, "adapter_config.json"), 1u << 20, &text, &len)) return NULL;
    JValue *cfg;
    Err e = json_parse(a, str_n(text, len), true, &cfg);
    free(text);
    return e || cfg->kind != J_OBJECT ? NULL : cfg;
}

const char *download_lora_base(Arena *a, const char *dir) {
    const JValue *b = json_get(lora_config(a, dir), "base_model_name_or_path");
    return b && b->kind == J_STRING && b->s.len ? arena_strndup(a, b->s.ptr, b->s.len) : NULL;
}

bool download_lora_base_fits(const char *base, const char *model_id) {
    if (!base) return true;
    if (!model_id) return false;
    char low[256];
    snprintf(low, sizeof low, "%s", last_part(base));
    for (char *c = low; *c; c++) *c = (char)tolower((unsigned char)*c);
    return strstr(low, model_id) != NULL;
}

// The projections run-time LoRA applies (dense.c lora_targets).
static const char *const lora_modules[] = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};

const char *download_lora_check(Arena *a, const char *dir, const char *model_id) {
    if (!file_exists(path_join(a, dir, "adapter_config.json")))
        return arena_printf(a, "no adapter at %s (no adapter_config.json)", dir);
    JValue *cfg = lora_config(a, dir);
    if (!cfg) return arena_printf(a, "%s/adapter_config.json does not parse", dir);
    const char *base = download_lora_base(a, dir);
    if (!download_lora_base_fits(base, model_id))
        return arena_printf(a, "it was trained on %s, and this model is %s", base, model_id ? model_id : "another one");
    const JValue *p = json_get(cfg, "peft_type");
    if (p && !(p->kind == J_STRING && str_eq(p->s, S("LORA")))) return "it is not a LoRA adapter (peft_type)";
    const JValue *jd = json_get(cfg, "use_dora"), *jb = json_get(cfg, "bias"), *js = json_get(cfg, "modules_to_save");
    if (jd && jd->kind == J_BOOL && jd->b) return "DoRA is not supported";
    if (jb && jb->kind == J_STRING && !str_eq(jb->s, S("none"))) return "LoRA with bias is not supported";
    if (js && js->kind == J_ARRAY && js->arr.len > 0) return "modules_to_save is not supported";
    const JValue *rp = json_get(cfg, "rank_pattern"), *ap = json_get(cfg, "alpha_pattern");
    if ((rp && rp->kind == J_OBJECT && rp->obj.len) || (ap && ap->kind == J_OBJECT && ap->obj.len))
        return "rank_pattern and alpha_pattern are not supported";
    const JValue *r = json_get(cfg, "r"), *al = json_get(cfg, "lora_alpha");
    if (!r || r->kind != J_INTEGER || !al || (al->kind != J_INTEGER && al->kind != J_FLOAT))
        return "its adapter_config.json has no rank (r) or lora_alpha";
    // LORA_MAX_R (lora.h)
    if (r->i <= 0 || r->i % 8 != 0 || r->i > 128)
        return arena_printf(a, "its rank %lld is not supported (a multiple of 8, at most 128)", (long long)r->i);
    const JValue *t = json_get(cfg, "target_modules");
    for (size_t i = 0; t && t->kind == J_ARRAY && i < t->arr.len; i++) {
        const JValue *m = t->arr.items[i];
        if (m->kind != J_STRING) continue;
        bool ok = false;
        for (size_t k = 0; k < COUNT(lora_modules) && !ok; k++) {
            Str nm = m->s;
            ptrdiff_t dot = -1;
            for (size_t c = 0; c < nm.len; c++)
                if (nm.ptr[c] == '.') dot = (ptrdiff_t)c;
            if (dot >= 0) nm = str_sub(nm, (size_t)dot + 1, nm.len);
            ok = str_eq(nm, str(lora_modules[k]));
        }
        if (!ok)
            return arena_printf(a, "it targets %.*s (supported: the attention and MLP projections, q/k/v/o and gate/up/down_proj)",
                                (int)m->s.len, m->s.ptr);
    }
    return NULL;
}

void download_model_of(Arena *a, const char *dir, const char **id, const char **name) {
    const ModelInfo *mi = model_info_dir(a, dir);
    *id = mi ? mi->id : NULL;
    *name = mi ? mi->name : NULL;
}

static const char *last_pack_path(Arena *a) {
    const char *home = getenv("HOME");
    return home ? path_join(a, path_join(a, home, ".saetta"), "last-pack") : NULL;
}

void download_note_last(Arena *a, const char *dir) {
    const char *p = last_pack_path(a);
    if (!p || !dir || !dir[0]) return;
    (void)mkdir_p(path_join(a, getenv("HOME"), ".saetta"));
    (void)write_file(p, dir, strlen(dir));
}

const DownloadPack *download_preferred(Arena *a, bool *any_out) {
    const uint64_t ram = fit_ram_bytes();
    const DownloadPack *first = NULL, *q4 = NULL, *last = NULL;
    bool any = false;
    // the last pack loaded, as its folder
    char *lp = NULL;
    size_t ll = 0;
    const char *lpath = last_pack_path(a);
    if (lpath && read_file(lpath, 4096, &lp, &ll)) lp = NULL;
    Str lastdir = lp ? str_trim(str_n(lp, ll)) : (Str){0};
    for (size_t i = 0; i < download_npacks(); i++) {
        const DownloadPack *p = &download_packs[i];
        if (p->min_ram_gb == 0) continue; // adapters, Inkling's drafter
        char *dir;
        if (download_pack_dir(a, p, &dir) || !download_dir_has_pack(a, dir)) continue;
        any = true;
        if (ram && ((uint64_t)p->min_ram_gb << 30) > ram) continue;
        if (!first) first = p;
        if (!strcmp(p->name, "qwen4-35b")) q4 = p;
        if (lastdir.len && str_eqz(lastdir, dir)) last = p;
    }
    free(lp);
    if (any_out) *any_out = any;
    return last ? last : q4 ? q4 : first;
}

uint32_t download_default_ctx(Arena *a, const char *dir) {
    // the models with a 1M context (Qwen4-35B-A3B, Inkling 2 Mini, DeepSeek-V4.1-Flash) ask for all
    // of it; the 256K ones keep SESSION_CTX_START
    const ModelInfo *mi = dir ? model_info_dir(a, dir) : NULL;
    return (uint32_t)(mi && mi->max_positions > SESSION_CTX_QWEN_MAX ? MIN(mi->max_positions, (size_t)UINT32_MAX) : SESSION_CTX_START);
}

const char *download_lora_error(Err e) {
    if (!e) return NULL;
    if (!strcmp(e, "LoraUnsupported")) return "this model does not take LoRA adapters (Qwen3.8-27B does)";
    if (!strcmp(e, "TooManyAdapters")) return "too many adapters";
    if (!strcmp(e, "BadAdapterConfig")) return "its adapter_config.json is not a supported LoRA";
    if (!strcmp(e, "LoraTargetUnsupported")) return "it targets a layer this model does not have";
    if (!strcmp(e, "LoraShapeMismatch")) return "its tensors do not match this model's shapes (trained on another base?)";
    if (!strcmp(e, "LoraUnmatchedTensor")) return "it has a tensor without its pair, or one this model does not take";
    if (!strcmp(e, "MapFailed")) return "its adapter_model.safetensors cannot be read";
    return NULL;
}

static int adapter_cmp(const void *x, const void *y) {
    return strcmp(((const DownloadAdapter *)x)->dir, ((const DownloadAdapter *)y)->dir);
}

size_t download_adapters(Arena *a, DownloadAdapter **out) {
    size_t cap = 8, n = 0;
    DownloadAdapter *v = ARENA_ARRAY(a, DownloadAdapter, cap);
    for (size_t i = 0; i < download_npacks(); i++) {
        const DownloadPack *p = &download_packs[i];
        if (p->min_ram_gb || !p->lora_name) continue; // models, and Inkling's drafter (no LoRA)
        char *dir;
        if (download_pack_dir(a, p, &dir)) continue;
        bool have = file_exists(path_join(a, dir, "adapter_config.json"));
        if (n == cap) {
            DownloadAdapter *w = ARENA_ARRAY(a, DownloadAdapter, cap * 2);
            memcpy(w, v, n * sizeof *v);
            v = w;
            cap *= 2;
        }
        v[n++] = (DownloadAdapter){.key = p->name, .name = download_lora_name(a, p->name), .title = p->title ? p->title : p->name,
                                   .dir = dir, .base = have && download_lora_base(a, dir) ? download_lora_base(a, dir) : p->lora_base,
                                   .dl = p, .have = have, .disk_gb = p->disk_gb};
    }
    // the others: <models>/<org>/<repo>/adapter_config.json
    char *md;
    if (download_models_dir(a, &md)) goto done;
    DIR *d = opendir(md);
    for (struct dirent *e; d && (e = readdir(d));) {
        if (e->d_name[0] == '.') continue;
        char *org = path_join(a, md, e->d_name);
        DIR *od = opendir(org);
        for (struct dirent *f; od && (f = readdir(od));) {
            if (f->d_name[0] == '.') continue;
            char *dir = path_join(a, org, f->d_name);
            if (!file_exists(path_join(a, dir, "adapter_config.json"))) continue;
            bool known = false;
            for (size_t k = 0; k < n && !known; k++) known = !strcmp(v[k].dir, dir);
            if (known) continue;
            if (n == cap) {
                DownloadAdapter *w = ARENA_ARRAY(a, DownloadAdapter, cap * 2);
                memcpy(w, v, n * sizeof *v);
                v = w;
                cap *= 2;
            }
            v[n++] = (DownloadAdapter){.key = dir, .name = download_lora_name(a, dir), .title = arena_strdup(a, f->d_name),
                                       .dir = dir, .base = download_lora_base(a, dir), .have = true};
        }
        if (od) closedir(od);
    }
    if (d) closedir(d);
    // the found ones in folder order (readdir's is the file system's)
    size_t listed = 0;
    while (listed < n && v[listed].dl) listed++;
    if (n > listed) qsort(v + listed, n - listed, sizeof *v, adapter_cmp);
done:
    *out = v;
    return n;
}
