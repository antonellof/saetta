// Guided start (see wizard.h).
#include "wizard.h"

#include <dirent.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <termios.h>
#include <unistd.h>

#include "download.h"
#include "json.h"
#include "fit.h"
#include "launch.h"
#include "model.h"

// ---- terminal --------------------------------------------------------------------------------

static struct termios saved;
static volatile sig_atomic_t raw_on;

static void raw_off(void) {
    if (raw_on) {
        tcsetattr(0, TCSAFLUSH, &saved);
        raw_on = 0;
    }
    fputs("\x1b[?25h\x1b[?7h", stdout); // cursor and line wrap back
    fflush(stdout);
}

static void on_signal(int sig) {
    if (raw_on) {
        tcsetattr(0, TCSAFLUSH, &saved);
        raw_on = 0;
    }
    (void)!write(1, "\x1b[?25h\x1b[?7h\n", 13);
    signal(sig, SIG_DFL);
    raise(sig);
}

static void raw_enter(void) {
    struct termios t = saved;
    t.c_lflag &= ~(tcflag_t)(ICANON | ECHO);
    t.c_cc[VMIN] = 1;
    t.c_cc[VTIME] = 0;
    tcsetattr(0, TCSAFLUSH, &t);
    raw_on = 1;
    // hide the cursor and stop line wrap while a menu is up: a wrapped row would break the
    // cursor-up redraw
    fputs("\x1b[?25l\x1b[?7l", stdout);
    fflush(stdout);
}

enum { K_UP, K_DOWN, K_ENTER, K_QUIT, K_YES, K_NO, K_OTHER };

static int read_key(void) {
    unsigned char c;
    if (read(0, &c, 1) != 1) return K_QUIT;
    switch (c) {
    case '\r':
    case '\n': return K_ENTER;
    case 'q':
    case 'Q': return K_QUIT;
    case 'k': return K_UP;
    case 'j': return K_DOWN;
    case 'y':
    case 'Y': return K_YES;
    case 'n':
    case 'N': return K_NO;
    case 27: {
        // an arrow is ESC [ A / B; a lone ESC quits
        struct pollfd p = {.fd = 0, .events = POLLIN};
        unsigned char s[2];
        if (poll(&p, 1, 50) <= 0 || read(0, &s[0], 1) != 1) return K_QUIT;
        if (poll(&p, 1, 50) <= 0 || read(0, &s[1], 1) != 1) return K_OTHER;
        if (s[0] == '[' && s[1] == 'A') return K_UP;
        if (s[0] == '[' && s[1] == 'B') return K_DOWN;
        return K_OTHER;
    }
    default: return K_OTHER;
    }
}

typedef struct {
    const char *label, *status, *detail; // status: a short column ("downloaded", "needs 96 GB")
    bool off;                            // shown dimmed, not selectable
    bool head;                           // a section title (label only), not selectable
} Item;

// The label and status columns: the longest of the menu shown, plus two spaces (menu sets them).
static size_t label_w = 16, status_w = 24;

static size_t term_cols(void) {
    struct winsize w;
    if (ioctl(1, TIOCGWINSZ, &w) == 0 && w.ws_col >= 20) return w.ws_col;
    return 80;
}

// One row, never wider than the terminal (the redraw counts one row per item): label
// (label_w), status (status_w), then as much of the detail as fits.
static void draw_item(const Item *it, bool sel) {
    const size_t cols = term_cols() - 1, lw = label_w, sw = status_w;
    if (it->head) {
        printf("\r\x1b[2K  \x1b[1;2m%.*s\x1b[0m\n", (int)(cols > 2 ? cols - 2 : 0), it->label);
        return;
    }
    char row[512];
    int n = snprintf(row, sizeof row, "%-*s%-*s%s", (int)lw, it->label, (int)sw, it->status, it->detail);
    size_t len = n < 0 ? 0 : (size_t)n < sizeof row ? (size_t)n : sizeof row - 1;
    size_t room = cols > 4 ? cols - 4 : 0;
    if (len > room) len = room;
    // the label bright, the rest dim; a dimmed row all dim
    size_t cut = len < lw ? len : lw;
    if (it->off)
        printf("\r\x1b[2K    \x1b[2m%.*s\x1b[0m\n", (int)len, row);
    else if (sel)
        printf("\r\x1b[2K  \x1b[1;36m> %.*s\x1b[0m\x1b[2m%.*s\x1b[0m\n", (int)cut, row, (int)(len - cut), row + cut);
    else
        printf("\r\x1b[2K    %.*s\x1b[2m%.*s\x1b[0m\n", (int)cut, row, (int)(len - cut), row + cut);
}

static size_t term_rows(void) {
    struct winsize w;
    if (ioctl(1, TIOCGWINSZ, &w) == 0 && w.ws_row >= 3) return w.ws_row;
    return 24;
}

// Items top .. top + shown - 1, then the footer line (with "more" marks when the list scrolls).
static void draw_window(const Item *it, size_t n, size_t top, size_t shown, size_t cur) {
    for (size_t i = top; i < top + shown; i++) draw_item(&it[i], i == cur);
    const bool up = top > 0, down = top + shown < n;
    printf("\r\x1b[2K\x1b[2m  up/down to move, enter to choose, q to quit%s\x1b[0m\n",
           up && down ? "  (more above and below)" : up ? "  (more above)" : down ? "  (more below)" : "");
}

// The index chosen, -1 when the user quit. The list scrolls inside the rows the terminal has, so
// every redraw moves the cursor up exactly the rows it drew.
static int menu(const char *title, const Item *it, size_t n, size_t def) {
    label_w = status_w = 0;
    for (size_t i = 0; i < n; i++)
        if (!it[i].head) {
            if (strlen(it[i].label) > label_w) label_w = strlen(it[i].label);
            if (strlen(it[i].status) > status_w) status_w = strlen(it[i].status);
        }
    label_w = label_w + 2 > 40 ? 40 : label_w + 2;
    status_w = status_w + 2 > 40 ? 40 : status_w + 2;
    size_t cur = def < n ? def : 0;
    while (cur < n && it[cur].off) cur++;
    if (cur == n) return -1;
    printf("\n\x1b[1m%s\x1b[0m\n", title);
    // rows for the items: the terminal less the title and the footer, at least one
    const size_t rows = term_rows(), shown = n < (rows > 3 ? rows - 3 : 1) ? n : (rows > 3 ? rows - 3 : 1);
    size_t top = cur >= shown ? cur - shown + 1 : 0;
    draw_window(it, n, top, shown, cur);
    fflush(stdout);
    raw_enter();
    int ret = -1;
    for (;;) {
        int k = read_key();
        if (k == K_ENTER) {
            ret = (int)cur;
            break;
        }
        if (k == K_QUIT) break;
        size_t nc = cur;
        if (k == K_UP)
            do nc = nc == 0 ? cur : nc - 1;
            while (nc != cur && it[nc].off);
        else if (k == K_DOWN)
            do nc = nc + 1 >= n ? cur : nc + 1;
            while (nc != cur && it[nc].off);
        if (nc == cur) continue;
        cur = nc;
        if (cur < top) top = cur;
        if (cur >= top + shown) top = cur - shown + 1;
        if (shown > 1 && top > 0 && top == cur && it[top - 1].head) top--; // keep the section title in view
        printf("\x1b[%zuA", shown + 1); // back to the first row drawn
        draw_window(it, n, top, shown, cur);
        fflush(stdout);
    }
    raw_off();
    return ret;
}

// y / n, Enter takes the default.
static bool ask(const char *q, bool def) {
    printf("\n%s %s ", q, def ? "[Y/n]" : "[y/N]");
    fflush(stdout);
    raw_enter();
    bool r = def;
    for (;;) {
        int k = read_key();
        if (k == K_YES) r = true;
        else if (k == K_NO || k == K_QUIT) r = false;
        else if (k != K_ENTER) continue;
        break;
    }
    raw_off();
    printf("%s\n", r ? "yes" : "no");
    return r;
}

// ---- this Mac --------------------------------------------------------------------------------

static void chip_name(char *b, size_t cap) {
    size_t len = cap;
    if (sysctlbyname("machdep.cpu.brand_string", b, &len, NULL, 0) != 0) snprintf(b, cap, "Apple Silicon");
}

// Free bytes on the volume holding `dir` (or its nearest existing parent).
static uint64_t free_disk(const char *dir) {
    char p[1024];
    snprintf(p, sizeof p, "%s", dir);
    struct statfs s;
    while (statfs(p, &s) != 0) {
        char *sl = strrchr(p, '/');
        if (!sl || sl == p) return 0;
        *sl = 0;
    }
    return (uint64_t)s.f_bavail * (uint64_t)s.f_bsize;
}

static bool exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

// A pack folder that looks complete: its config and its weights (one file or an index).
static bool downloaded(Arena *a, const DownloadPack *p) {
    char *dir;
    if (download_pack_dir(a, p, &dir)) return false;
    if (!exists(path_join(a, dir, "config.json"))) return download_dir_has_pack(a, dir); // a GGUF pack's shards
    return exists(path_join(a, dir, "model.safetensors")) || exists(path_join(a, dir, "model.safetensors.index.json"));
}

// Whether `name` runs from PATH.
// Saetta Code is part of this binary
static bool builtin_agent(const char *name) { return strcmp(name, "code") == 0; }

static bool on_path(Arena *a, const char *name) {
    const char *path = getenv("PATH");
    if (!path) return false;
    const char *s = path;
    while (*s) {
        const char *e = strchr(s, ':');
        size_t n = e ? (size_t)(e - s) : strlen(s);
        if (n) {
            char *dir = arena_printf(a, "%.*s", (int)n, s);
            if (access(path_join(a, dir, name), X_OK) == 0) return true;
        }
        if (!e) break;
        s = e + 1;
    }
    return false;
}

// ---- the steps -------------------------------------------------------------------------------

// The download table's models (adapters and drafters left out), best first: Qwen4-35B-A3B, the
// Flash-Next packs, the other MoE models, then the 27B packs with each 8-bit beside its 4-bit.
// A pack of the table not named here is listed after these, in table order, with its note.
static const struct {
    const char *name, *what;
} models[] = {
    {"qwen4-35b", "Qwen4-35B-A3B, 3B active, 1M context, MTP drafts"},
    {"coder", "Qwen3.8-Flash-Next Coder, fastest for coding agents"},
    {"full", "Qwen3.8-Flash-Next, all 512 experts"},
    {"ornith-122b", "Ornith-1.5-122B, MoE, 4-bit"},
    {"ornith-35b", "Ornith-1.5-35B-A3B, 3B active, 4-bit"},
    {"inkling", "Inkling 2 Mini, 26B MoE, 3.4B active, 1M context"},
    {"deepseek-v41-coder", "DeepSeek-V4.1-Flash Coder, 192 experts, Engram table read from the SSD"},
    {"27b-turbo", "Qwen3.8-27B TURBO fine-tune, shorter thinking, MTP drafts"},
    {"27b-turbo-8bit", "Qwen3.8-27B TURBO fine-tune, 8-bit"},
    {"27b-coder390", "Qwen3.8-27B Coder390 fine-tune, SFT + RL on code, MTP drafts"},
    {"27b-coder390-8bit", "Qwen3.8-27B Coder390 fine-tune, 8-bit"},
    {"27b-fable5", "Qwen3.8-27B Fable-5 coding distill, MTP drafts"},
    {"27b-fable5-8bit", "Qwen3.8-27B Fable-5 coding distill, 8-bit"},
    {"27b-qwopus", "Qwopus3.8-27B Coder-Flash, coding fine-tune distilled from Qwen3.8-Flash-Max"},
    {"27b-qwopus-8bit", "Qwopus3.8-27B Coder-Flash, 8-bit"},
    {"27b-4bit", "Qwen3.8-27B, 4-bit"},
    {"27b-8bit", "Qwen3.8-27B, 8-bit, takes LoRA adapters"},
    {"bonsai-27b", "Ternary Bonsai 2.5 27B, Qwen3.8-27B in ternary weights, the smallest"},
};

// One model the menu lists: a pack of the download table, or a folder of the models folder that
// holds a pack saetta runs (an import, a conversion) and is not one of the table's.
typedef struct {
    const char *label, *what, *dir;
    const DownloadPack *dl; // NULL: a folder found on disk, started with --pack <dir>
    unsigned ram_gb, disk_gb;
    bool have, fits, room;
} Entry;

typedef struct {
    Entry *v;
    size_t n, cap;
} Entries;

static void entries_add(Arena *a, Entries *ms, Entry m) {
    if (ms->n == ms->cap) {
        size_t cap = ms->cap ? ms->cap * 2 : 32;
        Entry *w = ARENA_ARRAY(a, Entry, cap);
        if (ms->n) memcpy(w, ms->v, ms->n * sizeof *w);
        ms->v = w;
        ms->cap = cap;
    }
    ms->v[ms->n++] = m;
}

static void add_table_pack(Arena *a, Entries *ms, const DownloadPack *p, const char *what, uint64_t ram, uint64_t disk) {
    for (size_t i = 0; i < ms->n; i++)
        if (ms->v[i].dl == p) return;
    char *dir = NULL;
    (void)download_pack_dir(a, p, &dir);
    const bool have = downloaded(a, p);
    entries_add(a, ms, (Entry){.label = p->name, .what = what ? what : p->note ? p->note : p->title, .dir = dir, .dl = p,
                              .ram_gb = p->min_ram_gb, .disk_gb = p->disk_gb, .have = have,
                              .fits = ram == 0 || ((uint64_t)p->min_ram_gb << 30) <= ram,
                              .room = have || (uint64_t)p->disk_gb * 1000000000ull <= disk});
}

// Bytes of the weight files directly in dir (.safetensors, .gguf).
static uint64_t weight_bytes(Arena *a, const char *dir) {
    uint64_t n = 0;
    DIR *d = opendir(dir);
    for (struct dirent *e; d && (e = readdir(d));) {
        const size_t l = strlen(e->d_name);
        const bool w = (l > 12 && !strcmp(e->d_name + l - 12, ".safetensors")) || (l > 5 && !strcmp(e->d_name + l - 5, ".gguf"));
        struct stat st;
        if (w && stat(path_join(a, dir, e->d_name), &st) == 0) n += (uint64_t)st.st_size;
    }
    if (d) closedir(d);
    return n;
}

// The folders <models>/<org>/<repo> that hold a pack of a model saetta runs and that the table
// does not name (download_dir_has_pack, model_info_dir), in name order.
static int entry_cmp(const void *x, const void *y) { return strcmp(((const Entry *)x)->dir, ((const Entry *)y)->dir); }

static void add_found_packs(Arena *a, Entries *ms, uint64_t ram) {
    char *md;
    if (download_models_dir(a, &md)) return;
    const size_t first = ms->n;
    DIR *d = opendir(md);
    for (struct dirent *e; d && (e = readdir(d));) {
        if (e->d_name[0] == '.') continue;
        char *org = path_join(a, md, e->d_name);
        DIR *od = opendir(org);
        for (struct dirent *f; od && (f = readdir(od));) {
            if (f->d_name[0] == '.') continue;
            char *dir = path_join(a, org, f->d_name);
            bool known = false;
            for (size_t i = 0; i < download_npacks() && !known; i++) {
                char *pd;
                known = !download_pack_dir(a, &download_packs[i], &pd) && !strcmp(pd, dir);
            }
            if (known || !download_dir_has_pack(a, dir)) continue;
            const ModelInfo *mi = model_info_dir(a, dir);
            if (!mi) continue; // a model saetta does not run
            const uint64_t gib = 1ull << 30, w = weight_bytes(a, dir);
            const unsigned need = (unsigned)((w + (uint64_t)FIT_RESERVE_GB * gib + gib - 1) / gib);
            entries_add(a, ms, (Entry){.label = arena_strdup(a, f->d_name), .what = arena_printf(a, "%s, %s", mi->name, dir),
                                      .dir = dir, .ram_gb = need, .have = true, .room = true,
                                      .fits = ram == 0 || ((uint64_t)need << 30) <= ram});
        }
        if (od) closedir(od);
    }
    if (d) closedir(d);
    if (ms->n > first) qsort(ms->v + first, ms->n - first, sizeof *ms->v, entry_cmp);
}

// The last pack started (~/.saetta/last-pack, download_note_last) and agent (~/.saetta/last-agent).
static const char *saetta_file(Arena *a, const char *name) {
    const char *home = getenv("HOME");
    return home ? path_join(a, path_join(a, home, ".saetta"), name) : NULL;
}

static const char *read_last(Arena *a, const char *name) {
    const char *p = saetta_file(a, name);
    char *b = NULL;
    size_t n = 0;
    if (!p || read_file(p, 4096, &b, &n)) return NULL;
    Str t = str_trim(str_n(b, n));
    const char *r = t.len ? arena_printf(a, "%.*s", (int)t.len, t.ptr) : NULL;
    free(b);
    return r;
}

static void note_last_agent(Arena *a, const char *cmd) {
    const char *home = getenv("HOME"), *p = saetta_file(a, "last-agent");
    if (!home || !p) return;
    (void)mkdir_p(path_join(a, home, ".saetta"));
    (void)write_file(p, cmd, strlen(cmd));
}

// `saetta download --list`: one JSON line with this Mac and every model the guided start lists,
// in its order (the table's best first, then packs found on disk):
// {"chip","ram_bytes","models_dir","free_disk_bytes","recommended","last_pack","last_agent",
//  "models":[{name,title,dir,download,ctx,ram_gb,disk_gb,downloaded,fits,room,recommended,last}]}
// ctx: the context saetta start asks for with a downloaded pack (download_default_ctx, which reads
// its config; 0 for one not downloaded); the server lowers it to this Mac's memory. The models
// come in build order (the guided start's best first, then packs found on disk); the menu's
// three groups follow from downloaded, fits and room.
static void jstr_kv(Buf *b, const char *k, const char *v) {
    buf_printf(b, "\"%s\":", k);
    if (v) json_write_string(b, str(v));
    else buf_adds(b, "null");
}

Err wizard_list_json(FILE *out) {
    Arena a = {0};
    char chip[128];
    chip_name(chip, sizeof chip);
    const uint64_t ram = fit_ram_bytes();
    char *mdir = NULL;
    if (download_models_dir(&a, &mdir)) mdir = arena_printf(&a, "%s", getenv("HOME") ? getenv("HOME") : "/");
    const uint64_t disk = free_disk(mdir);
    Entries ms = {0};
    for (size_t i = 0; i < COUNT(models); i++) {
        const DownloadPack *p = download_find(models[i].name);
        if (p && p->min_ram_gb) add_table_pack(&a, &ms, p, models[i].what, ram, disk);
    }
    for (size_t i = 0; i < download_npacks(); i++)
        if (download_packs[i].min_ram_gb) add_table_pack(&a, &ms, &download_packs[i], NULL, ram, disk);
    add_found_packs(&a, &ms, ram);
    const char *rec = fit_default_pack(), *last = read_last(&a, "last-pack");
    Buf b = {0};
    buf_adds(&b, "{");
    jstr_kv(&b, "chip", chip);
    buf_printf(&b, ",\"ram_bytes\":%llu,", (unsigned long long)ram);
    jstr_kv(&b, "models_dir", mdir);
    buf_printf(&b, ",\"free_disk_bytes\":%llu,", (unsigned long long)disk);
    jstr_kv(&b, "recommended", rec);
    buf_addc(&b, ',');
    jstr_kv(&b, "last_pack", last);
    buf_addc(&b, ',');
    jstr_kv(&b, "last_agent", read_last(&a, "last-agent"));
    buf_adds(&b, ",\"models\":[");
    for (size_t i = 0; i < ms.n; i++) {
        const Entry *m = &ms.v[i];
        buf_adds(&b, i ? ",{" : "{");
        jstr_kv(&b, "name", m->label);
        buf_addc(&b, ',');
        jstr_kv(&b, "title", m->what);
        buf_addc(&b, ',');
        jstr_kv(&b, "dir", m->dir);
        buf_addc(&b, ',');
        jstr_kv(&b, "download", m->dl ? m->dl->name : NULL);
        buf_printf(&b, ",\"ctx\":%u", m->have && m->dir ? download_default_ctx(&a, m->dir) : 0);
        buf_printf(&b, ",\"ram_gb\":%u,\"disk_gb\":%u,\"downloaded\":%s,\"fits\":%s,\"room\":%s,\"recommended\":%s,\"last\":%s}",
                   m->ram_gb, m->disk_gb, m->have ? "true" : "false", m->fits ? "true" : "false", m->room ? "true" : "false",
                   rec && m->dl && !strcmp(rec, m->dl->name) ? "true" : "false",
                   last && m->dir && !strcmp(last, m->dir) ? "true" : "false");
    }
    buf_adds(&b, "]}\n");
    fwrite(b.ptr, 1, b.len, out);
    buf_free(&b);
    arena_reset(&a);
    return OK;
}

static const struct {
    const char *cmd, *label;
} agents[] = {{"code", "Saetta Code"}, {"claude", "Claude Code"}, {"pi", "pi"}, {"opencode", "opencode"}};

Err wizard_run(int *code) {
    *code = 1;
    if (!isatty(0) || !isatty(1)) return "NotATerminal";
    if (tcgetattr(0, &saved) != 0) return "NotATerminal";
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    Arena a = {0};

    // this Mac
    char chip[128];
    chip_name(chip, sizeof chip);
    const uint64_t gib = 1ull << 30, ram = fit_ram_bytes();
    char *mdir = NULL;
    if (download_models_dir(&a, &mdir)) mdir = arena_printf(&a, "%s", getenv("HOME") ? getenv("HOME") : "/");
    const uint64_t disk = free_disk(mdir);
    printf("\x1b[1msaetta\x1b[0m: local coding models for this Mac\n\n");
    printf("  %s, %llu GB memory, %llu GB free disk\n", chip, (unsigned long long)(ram / gib),
           (unsigned long long)(disk / 1000000000ull));

    // the models: the table's, best first, then the packs found in the models folder
    Entries ms = {0};
    for (size_t i = 0; i < COUNT(models); i++) {
        const DownloadPack *p = download_find(models[i].name);
        if (p && p->min_ram_gb) add_table_pack(&a, &ms, p, models[i].what, ram, disk);
    }
    for (size_t i = 0; i < download_npacks(); i++)
        if (download_packs[i].min_ram_gb) add_table_pack(&a, &ms, &download_packs[i], NULL, ram, disk);
    add_found_packs(&a, &ms, ram);

    // three sections: on this Mac (the last one started first), to download, does not fit
    const char *rec = fit_default_pack(), *last = read_last(&a, "last-pack");
    Item *mi = ARENA_ARRAY(&a, Item, ms.n + 3);
    size_t *at = ARENA_ARRAY(&a, size_t, ms.n + 3); // the Entry of each row (ms.n: a title)
    size_t n = 0, def = SIZE_MAX, recrow = SIZE_MAX;
    for (int sec = 0; sec < 3; sec++) {
        const size_t start = n;
        for (int pass = 0; pass < 2; pass++)
            for (size_t i = 0; i < ms.n; i++) {
                const Entry *m = &ms.v[i];
                const bool islast = last && m->dir && !strcmp(last, m->dir);
                const int s = !m->fits || !m->room ? 2 : m->have ? 0 : 1;
                // on this Mac, the last one started comes first
                if (s != sec || (sec == 0 && (pass == 0) != islast) || (sec != 0 && pass == 1)) continue;
                if (n == start) {
                    static const char *const titles[] = {"On this Mac", "Download", "Does not fit this Mac"};
                    at[n] = ms.n;
                    mi[n++] = (Item){.label = titles[sec], .status = "", .detail = "", .off = true, .head = true};
                }
                const bool isrec = rec && m->dl && !strcmp(rec, m->dl->name);
                const char *status;
                if (!m->fits)
                    status = arena_printf(&a, "%sneeds %u GB memory", m->have ? "downloaded, " : "", m->ram_gb);
                else if (!m->room)
                    status = arena_printf(&a, "needs %u GB free disk", m->disk_gb);
                else if (m->have)
                    status = arena_printf(&a, "%s%s", islast ? "last used" : m->dl ? "downloaded" : "local folder",
                                          isrec ? ", recommended" : "");
                else
                    status = arena_printf(&a, "%u GB%s", m->disk_gb, isrec ? ", recommended" : "");
                if (sec < 2 && islast) def = n;
                if (sec < 2 && isrec) recrow = n;
                at[n] = i;
                mi[n++] = (Item){m->label, status, m->what, sec == 2, false};
            }
    }
    // the cursor: the last pack started, else the recommended one, else the first that runs
    if (def == SIZE_MAX) def = recrow;
    if (def == SIZE_MAX)
        for (size_t r = 0; r < n && def == SIZE_MAX; r++)
            if (!mi[r].off) def = r;
    if (def == SIZE_MAX) {
        printf("\n");
        fit_suggest(ram);
        printf("Nothing to run here: no saetta model fits this Mac's memory and free disk.\n");
        arena_reset(&a);
        return OK;
    }
    int r = menu("Choose a model", mi, n, def);
    if (r < 0) {
        *code = 0;
        arena_reset(&a);
        return OK;
    }
    const Entry *m = &ms.v[at[r]];
    const DownloadPack *pk = m->dl;
    // what saetta start takes: the download name, or the folder of a pack found on disk
    const char *pack = pk ? pk->name : m->dir;
    if (pk && !m->have) {
        if (!ask(arena_printf(&a, "Download %s now (about %u GB, resumable)?", pk->name, pk->disk_gb), true)) {
            printf("Later: saetta download %s\n", pk->name);
            *code = 0;
            arena_reset(&a);
            return OK;
        }
    }
    if (pk) {
        // also completes a partial download; a finished one is left as it is
        const char *dargs[] = {pk->name};
        Err de = download_run(dargs, 1);
        if (de) {
            printf("saetta: download failed (%s); run saetta download %s to resume\n", de, pk->name);
            arena_reset(&a);
            return OK;
        }
    }
    // the agent: the cursor on the last one started when it is still installed, else Saetta Code
    const char *lastag = read_last(&a, "last-agent");
    for (;;) {
        Item ai[COUNT(agents)];
        size_t adef = COUNT(agents), own_i = 0;
        for (size_t i = 0; i < COUNT(agents); i++) {
            const bool own = builtin_agent(agents[i].cmd), inst = own || on_path(&a, agents[i].cmd);
            const bool was = lastag && !strcmp(lastag, agents[i].cmd) && inst;
            const char *st = own ? "built in, recommended" : inst ? "installed" : "not installed";
            ai[i] = (Item){agents[i].label, was ? arena_printf(&a, "last used, %s", st) : st, inst ? "" : "choose it to install", false, false};
            if (own) own_i = i;
            if (was) adef = i;
        }
        int g = menu("Choose a coding agent", ai, COUNT(agents), adef == COUNT(agents) ? own_i : adef);
        if (g < 0) {
            printf("Later: saetta start <claude|pi|opencode|code> --pack %s\n", pack);
            *code = 0;
            arena_reset(&a);
            return OK;
        }
        if (!builtin_agent(agents[g].cmd) && !on_path(&a, agents[g].cmd)) {
            const char *cmd = launch_install_command(agents[g].cmd);
            printf("\n%s is not installed. Its official installer:\n\n    %s\n", agents[g].label, cmd);
            if (!ask("Run it now?", false)) continue;
            int rc = system(cmd);
            if (rc != 0 || !on_path(&a, agents[g].cmd)) {
                printf("\n%s is not on PATH yet%s. Open a new terminal (or add its folder to PATH) and run saetta again.\n",
                       agents[g].label, rc != 0 ? " (the installer failed)" : "");
                arena_reset(&a);
                return OK;
            }
        }
        note_last_agent(&a, agents[g].cmd);
        printf("\nStarting %s on %s (next time: saetta start %s --pack %s)\n\n", agents[g].label, m->label, agents[g].cmd, pack);
        fflush(stdout);
        const char *largs[] = {agents[g].cmd, "--pack", pack};
        Err le = launch_run(largs, COUNT(largs), code);
        arena_reset(&a);
        return le;
    }
}
