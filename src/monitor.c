// `saetta monitor` (see monitor.h).
#include "monitor.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#include "instance.h"
#include "json.h"
#include "metal/shim.h"
#include "stats.h"

extern char **environ;

// colors (truecolor): saetta purple and orange, from the logo
#define PURPLE "\x1b[38;2;167;112;255m"
#define ORANGE "\x1b[38;2;242;140;40m"
#define GREEN "\x1b[38;2;80;220;150m"
#define RED "\x1b[38;2;240;90;90m"
#define DIM "\x1b[38;2;120;120;140m"
#define WHITE "\x1b[38;2;230;230;240m"
#define BOLD "\x1b[1m"
#define RESET "\x1b[0m"
#define BADGE "\x1b[48;2;138;63;252m\x1b[38;2;255;255;255m\x1b[1m"

typedef MonitorHist Hist;
typedef MonitorSys Sys;

static void hist_push(Hist *h, double x) {
    if (h->n == COUNT(h->v)) {
        memmove(h->v, h->v + 1, (COUNT(h->v) - 1) * sizeof(double));
        h->n -= 1;
    }
    h->v[h->n++] = x;
}

typedef struct {
    size_t w, h;
} Size;

static Err write_all(const char *s, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(1, s + off, len - off);
        if (n <= 0) return "WriteFailed";
        off += (size_t)n;
    }
    return OK;
}

static Size size(void) {
    struct winsize ws = {0};
    if (ioctl(1, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) return (Size){ws.ws_col, ws.ws_row};
    return (Size){120, 40};
}

// std.process.run: stdout captured up to limit (more is an error); stdin and stderr closed
// to /dev/null.
static bool run_capture(const char *const *argv, size_t limit, Buf *out) {
    int p[2];
    if (pipe(p) != 0) return false;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, p[1], 1);
    posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addclose(&fa, p[0]);
    posix_spawn_file_actions_addclose(&fa, p[1]);
    pid_t pid;
    int rc = posix_spawn(&pid, argv[0], &fa, NULL, (char *const *)argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(p[1]);
    if (rc != 0) {
        close(p[0]);
        return false;
    }
    bool ok = true;
    char b[16384];
    for (;;) {
        ssize_t n = read(p[0], b, sizeof b);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        if (out->len + (size_t)n > limit) {
            ok = false;
            kill(pid, SIGKILL);
            break;
        }
        buf_add(out, b, (size_t)n);
    }
    close(p[0]);
    int st;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    return ok;
}

static size_t digits_len(Str v) {
    size_t e = 0;
    while (e < v.len && isdigit((unsigned char)v.ptr[e])) e++;
    return e;
}

MonitorSys monitor_sample(void) {
    Sys s = {.thermal = sx_thermal_state()};
    // GPU: "Device Utilization %"=N in the IOAccelerator's PerformanceStatistics
    Buf r = {0};
    const char *ioreg[] = {"/usr/sbin/ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator", NULL};
    if (run_capture(ioreg, 1 << 20, &r)) {
        Str t = buf_str(&r);
        Str key = S("\"Device Utilization %\"=");
        ptrdiff_t i = str_find(t, key, 0);
        if (i >= 0) {
            Str v = str_sub(t, (size_t)i + key.len, t.len);
            size_t e = digits_len(v);
            if (e > 0) { // parseFloat of digits only: empty is an error
                char tmp[64];
                snprintf(tmp, sizeof tmp, "%.*s", (int)MIN(e, sizeof tmp - 1), v.ptr);
                s.gpu_util = strtod(tmp, NULL);
                s.has_gpu = true;
            }
        }
    }
    buf_free(&r);
    uint64_t total = 0;
    size_t len = sizeof total;
    if (sysctlbyname("hw.memsize", &total, &len, NULL, 0) == 0) s.ram_total = total;
    // used memory as Activity Monitor counts it: app (active) + wired + compressed
    Buf vm = {0};
    const char *vm_stat[] = {"/usr/bin/vm_stat", NULL};
    if (run_capture(vm_stat, 1 << 16, &vm)) {
        Str t = buf_str(&vm);
        uint64_t page = 16384;
        ptrdiff_t i = str_find(t, S("page size of "), 0);
        if (i >= 0) {
            Str v = str_sub(t, (size_t)i + 13, t.len);
            uint64_t x;
            if (!parse_u64(str_n(v.ptr, digits_len(v)), &x)) page = x;
        }
        static const char *keys[] = {"Pages active:", "Pages wired down:", "Pages occupied by compressor:"};
        uint64_t used = 0;
        for (size_t k = 0; k < COUNT(keys); k++) {
            Str key = str(keys[k]);
            ptrdiff_t j = str_find(t, key, 0);
            if (j < 0) continue;
            Str v = str_sub(t, (size_t)j + key.len, t.len);
            while (v.len > 0 && v.ptr[0] == ' ') v = str_sub(v, 1, v.len);
            uint64_t x;
            if (parse_u64(str_n(v.ptr, digits_len(v)), &x)) x = 0;
            used += x * page;
        }
        s.ram_used = used;
    }
    buf_free(&vm);
    struct xsw_usage sw;
    len = sizeof sw;
    if (sysctlbyname("vm.swapusage", &sw, &len, NULL, 0) == 0) s.swap_used = sw.xsu_used;
    return s;
}

static const JValue *get(const JValue *v, const char *k) { return json_get(v, k); }

static double num(const JValue *v, const char *k) {
    const JValue *x = get(v, k);
    if (!x) return 0;
    if (x->kind == J_INTEGER) return (double)x->i;
    if (x->kind == J_FLOAT) return x->f;
    return 0;
}

static const char *jstr(const JValue *v, const char *k) {
    const char *s = json_str(get(v, k));
    return s ? s : "";
}

// Memory in GB as macOS reports it (binary: 128 GB of RAM is 128).
static double gb(double b) { return b / (1024.0 * 1024.0 * 1024.0); }

// Zig "{d:.N}" into the arena.
static const char *fx(Arena *a, double x, int prec) {
    char b[400];
    fmt_fixed(b, sizeof b, x, prec);
    return arena_strdup(a, b);
}

// "19.5K" style token counts.
static const char *kfmt(Arena *a, double x) {
    if (x >= 1e6) return arena_printf(a, "%sM", fx(a, x / 1e6, 1));
    if (x >= 1e4) return arena_printf(a, "%sK", fx(a, x / 1e3, 1));
    return fx(a, x, 0);
}

// Printable width of s (ANSI sequences skipped, UTF-8 counted by code point).
static size_t vis(Str s) {
    size_t n = 0, i = 0;
    while (i < s.len) {
        if (s.ptr[i] == 0x1b) {
            while (i < s.len && !isalpha((unsigned char)s.ptr[i])) i++;
            i += 1;
            continue;
        }
        if (((unsigned char)s.ptr[i] & 0xC0) != 0x80) n += 1;
        i += 1;
    }
    return n;
}

// Plain text cut to at most w code points.
static Str fit(Str s, size_t w) {
    size_t n = 0;
    for (size_t i = 0; i < s.len; i++) {
        if (((unsigned char)s.ptr[i] & 0xC0) != 0x80) {
            if (n == w) return str_n(s.ptr, i);
            n += 1;
        }
    }
    return s;
}

static void pad(Buf *o, Str s, size_t w) {
    buf_addstr(o, s);
    size_t v = vis(s);
    for (size_t k = v; k < w; k++) buf_addc(o, ' ');
}

static const char *bar(Arena *a, double frac, size_t w, const char *color) {
    Buf o = {0};
    double f = fmax(0, fmin(frac, 1));
    size_t full = (size_t)round(f * (double)w);
    buf_adds(&o, color);
    for (size_t k = 0; k < full; k++) buf_adds(&o, "█");
    buf_adds(&o, DIM);
    for (size_t k = full; k < w; k++) buf_adds(&o, "░");
    buf_adds(&o, RESET);
    char *r = arena_strndup(a, o.ptr, o.len);
    buf_free(&o);
    return r;
}

// HH:MM:SS local time of a unix timestamp.
static const char *clock_str(Arena *a, int64_t t) {
    time_t tt = (time_t)t;
    struct tm tm;
    if (!localtime_r(&tt, &tm)) return "--:--:--";
    return arena_printf(a, "%02u:%02u:%02u", (unsigned)tm.tm_hour, (unsigned)tm.tm_min, (unsigned)tm.tm_sec);
}

// The frame: a header line, a row of three panels (decode and prefill speed, each a large
// figure over its history, and the machine), the tabs (requests, conversations, hardware, log)
// and a status line. Its layout follows Basalt's web UI (github.com/jesdga95/basalt at 843ad4a,
// MIT, Jesús Gulfo: docs/img/frontend.gif); no code is taken from it.

#define GREY "\x1b[38;2;90;92;108m"
#define UNDER "\x1b[4m"

// s cut to at most w visible columns, escapes kept (a cut string ends with RESET).
static const char *fit_ansi(Arena *a, const char *s, size_t w) {
    Str t = str(s);
    if (vis(t) <= w) return s;
    Buf o = {0};
    size_t n = 0, i = 0;
    while (i < t.len) {
        if (t.ptr[i] == 0x1b) {
            size_t j = i;
            while (j < t.len && !isalpha((unsigned char)t.ptr[j])) j++;
            j = MIN(j + 1, t.len);
            buf_add(&o, t.ptr + i, j - i);
            i = j;
            continue;
        }
        if (((unsigned char)t.ptr[i] & 0xC0) != 0x80) {
            if (n == w) break;
            n += 1;
        }
        buf_addc(&o, t.ptr[i++]);
    }
    buf_adds(&o, RESET);
    char *r = arena_strndup(a, o.ptr, o.len);
    buf_free(&o);
    return r;
}

// A column of lines, w columns wide, drawn beside others by join.
#define COL_MAX 64
typedef struct {
    const char *ln[COL_MAX];
    size_t n, w;
} Col;

static void col_add(Col *c, const char *s) {
    if (c->n < COL_MAX) c->ln[c->n++] = s;
}

// Columns side by side from column 1, gap spaces apart, each cut and padded to its width.
static void join(Arena *a, Buf *o, Col *cols, size_t n, size_t gap) {
    size_t rows = 0;
    for (size_t i = 0; i < n; i++) rows = MAX(rows, cols[i].n);
    for (size_t r = 0; r < rows; r++) {
        Buf line = {0};
        buf_addc(&line, ' ');
        for (size_t i = 0; i < n; i++) {
            if (i > 0)
                for (size_t k = 0; k < gap; k++) buf_addc(&line, ' ');
            const char *s = r < cols[i].n && cols[i].ln[r] ? cols[i].ln[r] : "";
            pad(&line, str(fit_ansi(a, s, cols[i].w)), i + 1 < n ? cols[i].w : 0);
        }
        while (line.len > 0 && line.ptr[line.len - 1] == ' ') line.len -= 1;
        buf_addstr(o, buf_str(&line));
        buf_addc(o, '\n');
        buf_free(&line);
    }
}

// "label ........ value" in w columns: the label dim, the value white.
static const char *kv(Arena *a, const char *label, const char *value, size_t w) {
    size_t lw = vis(str(label)), vw = vis(str(value));
    size_t gap = w > lw + vw ? w - lw - vw : 1;
    return arena_printf(a, "%s%s%s%*s%s%s%s", DIM, label, RESET, (int)gap, "", WHITE, value, RESET);
}

// A section's title: dim capitals, as Basalt's.
static const char *head(Arena *a, const char *title, const char *note) {
    return note && *note ? arena_printf(a, "%s%s%s  %s%s%s", WHITE, title, RESET, DIM, note, RESET)
                         : arena_printf(a, "%s%s%s", WHITE, title, RESET);
}

// 1,234,567
static const char *commas(Arena *a, double x) {
    char d[32];
    snprintf(d, sizeof d, "%.0f", fmax(0, round(x)));
    size_t n = strlen(d);
    char out[48];
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        if (i > 0 && (n - i) % 3 == 0) out[k++] = ',';
        out[k++] = d[i];
    }
    out[k] = 0;
    return arena_strdup(a, out);
}

// 1, 2 or 5 times a power of ten, at least x: a chart's top.
static double nice_top(double x) {
    if (x <= 0) return 1;
    double p = pow(10, floor(log10(x)));
    for (int k = 0; k < 3; k++) {
        double m = (double[]){1, 2, 5}[k] * p;
        if (m >= x - 1e-9) return m;
    }
    return 10 * p;
}

// The large figures: a 3x5 font drawn with half blocks, three lines tall.
static const char FONT_CH[] = "0123456789.-";
static const uint8_t FONT[][5] = {
    {7, 5, 5, 5, 7}, {2, 6, 2, 2, 7}, {7, 1, 7, 4, 7}, {7, 1, 7, 1, 7}, {5, 5, 7, 1, 1}, {7, 4, 7, 1, 7},
    {7, 4, 7, 5, 7}, {7, 1, 1, 1, 1}, {7, 5, 7, 5, 7}, {7, 5, 7, 1, 7}, {0, 0, 0, 0, 1}, {0, 0, 7, 0, 0},
};

static void big(Arena *a, const char *s, const char *color, const char *unit, Col *c) {
    Buf b[3] = {0};
    for (int r = 0; r < 3; r++) buf_printf(&b[r], "%s%s", BOLD, color);
    for (const char *p = s; *p; p++) {
        const char *at = strchr(FONT_CH, *p);
        if (p != s)
            for (int r = 0; r < 3; r++) buf_addc(&b[r], ' ');
        if (!at) {
            for (int r = 0; r < 3; r++) buf_adds(&b[r], "  ");
            continue;
        }
        size_t g = (size_t)(at - FONT_CH);
        int gw = *p == '.' ? 1 : 3;
        for (int r = 0; r < 3; r++)
            for (int x = 0; x < gw; x++) {
                int top = (FONT[g][2 * r] >> (gw - 1 - x)) & 1;
                int bot = 2 * r + 1 < 5 ? (FONT[g][2 * r + 1] >> (gw - 1 - x)) & 1 : 0;
                buf_adds(&b[r], top && bot ? "█" : top ? "▀" : bot ? "▄" : " ");
            }
    }
    for (int r = 0; r < 3; r++) {
        buf_adds(&b[r], RESET);
        if (r == 2 && unit) buf_printf(&b[r], " %s%s%s", DIM, unit, RESET);
        col_add(c, arena_strndup(a, b[r].ptr, b[r].len));
        buf_free(&b[r]);
    }
}

// An area chart of the last 2w samples (braille, two samples a column), rows lines tall,
// scaled to top; the oldest samples on the left, a baseline across the whole width.
static void area(Arena *a, const Hist *h, size_t w, size_t rows, double top, const char *color, Col *c) {
    size_t n = 2 * w;
    for (size_t r = 0; r < rows; r++) {
        Buf o = {0};
        buf_adds(&o, color);
        for (size_t x = 0; x < w; x++) {
            unsigned bits = 0;
            for (size_t side = 0; side < 2; side++) {
                size_t s = 2 * x + side;
                double v = s + h->n < n ? 0 : h->v[s + h->n - n]; // before the first sample: the baseline
                size_t dots = top > 0 ? (size_t)round(fmin(fmax(v / top, 0), 1) * (double)(rows * 4)) : 0;
                dots = MAX(dots, 1);
                for (size_t k = 0; k < 4; k++)
                    if (r * 4 + k >= rows * 4 - dots)
                        bits |= side ? (k == 3 ? 0x80u : 0x08u << k) : (k == 3 ? 0x40u : 1u << k);
            }
            if (!bits) {
                buf_addc(&o, ' ');
                continue;
            }
            unsigned cp = 0x2800 + bits;
            buf_addc(&o, (char)0xE2);
            buf_addc(&o, (char)(0x80 | ((cp >> 6) & 0x3F)));
            buf_addc(&o, (char)(0x80 | (cp & 0x3F)));
        }
        buf_adds(&o, RESET);
        col_add(c, arena_strndup(a, o.ptr, o.len));
        buf_free(&o);
    }
}

static const JValue *recent_last(const JValue *m) {
    const JValue *rec = get(m, "recent");
    return json_is(rec, J_ARRAY) && rec->arr.len > 0 ? rec->arr.items[rec->arr.len - 1] : NULL;
}

// A finished request's speeds: output tokens a second of decode, prompt tokens read a second.
static double decode_rate(const JValue *r) {
    double ms = num(r, "decode_ms");
    return ms > 0 ? num(r, "output") * 1000 / ms : 0;
}
static double read_tokens(const JValue *r) { return fmax(0, num(r, "prompt") - num(r, "reused")); }
static double prefill_rate(const JValue *r) {
    double ms = num(r, "prefill_ms");
    return ms > 0 && read_tokens(r) >= 16 ? read_tokens(r) * 1000 / ms : 0;
}

// The prompt being read: tokens a second since the request started (0 in another state).
static double live_prefill(const JValue *m) {
    if (!m || strcmp(jstr(m, "state"), "reading")) return 0;
    double el = num(m, "elapsed_s"), done = num(m, "prompt_done") - num(m, "reused");
    return el > 0.05 && done > 0 ? done / el : 0;
}

// The newest request with a prompt read worth timing.
static const JValue *last_read(const JValue *m) {
    const JValue *rec = get(m, "recent");
    if (!json_is(rec, J_ARRAY)) return NULL;
    for (size_t k = rec->arr.len; k-- > 0;)
        if (prefill_rate(rec->arr.items[k]) > 0) return rec->arr.items[k];
    return NULL;
}

static const char *ago(Arena *a, double s) {
    if (s < 60) return arena_printf(a, "%s s ago", fx(a, fmax(s, 0), 0));
    if (s < 3600) return arena_printf(a, "%s min ago", fx(a, s / 60, 0));
    return arena_printf(a, "%s h ago", fx(a, s / 3600, 1));
}

static const char *duration(Arena *a, double s) {
    if (s < 60) return arena_printf(a, "%s s", fx(a, s, s < 10 ? 1 : 0));
    if (s < 3600) return arena_printf(a, "%s min", fx(a, s / 60, 0));
    return arena_printf(a, "%s h %s min", fx(a, floor(s / 3600), 0), fx(a, fmod(s, 3600) / 60, 0));
}

// The current conversation's tokens: the larger of the two checkpoints.
static double context_tokens(const JValue *m) {
    double conv = 0;
    const JValue *ck = get(m, "ck");
    if (json_is(ck, J_ARRAY))
        for (size_t i = 0; i < ck->arr.len; i++)
            if (ck->arr.items[i]->kind == J_INTEGER) conv = fmax(conv, (double)ck->arr.items[i]->i);
    return conv;
}

static const char *const THERMAL[] = {"nominal", "fair", "serious", "critical"};

// The hero row: decode and prefill (a large figure over its history) and the machine.
static void hero(Arena *a, Buf *o, const MonitorFrame *f, size_t w, size_t rows) {
    const JValue *m = f->m;
    const char *state = m ? jstr(m, "state") : "";
    bool generating = !strcmp(state, "generating"), reading = !strcmp(state, "reading");
    const JValue *last = recent_last(m);
    size_t ncol = w >= 100 ? 3 : w >= 64 ? 2 : 1, gap = 4;
    size_t cw = (w - 2 - gap * (ncol - 1)) / ncol;
    Col cols[3] = {{.w = cw}, {.w = cw}, {.w = w - 2 - (cw + gap) * (ncol - 1)}};

    // decode
    Col *c = &cols[0];
    double dec = generating ? num(m, "tok_s") : decode_rate(last);
    double top = 0;
    for (size_t i = 0; i < f->hist->tok.n; i++) top = fmax(top, f->hist->tok.v[i]);
    top = nice_top(fmax(top, dec));
    col_add(c, head(a, "DECODE", generating ? "now" : last ? "last request" : ""));
    big(a, fx(a, dec, 1), generating ? ORANGE : dec > 0 ? WHITE : GREY, "tok/s", c);
    if (generating) {
        double g = num(m, "gen"), passes = num(m, "passes");
        col_add(c, arena_printf(a, "%s%s / %s tok%s%s", DIM, fx(a, g, 0), fx(a, num(m, "max_tokens"), 0),
                                passes > 0 ? arena_printf(a, " · %s a pass", fx(a, g / passes, 2)) : "", RESET));
    } else if (last)
        col_add(c, arena_printf(a, "%s%s tok in %s · %s a pass%s", DIM, fx(a, num(last, "output"), 0),
                                duration(a, num(last, "decode_ms") / 1000),
                                fx(a, num(last, "passes") > 0 ? num(last, "output") / num(last, "passes") : 0, 2), RESET));
    else col_add(c, arena_printf(a, "%s%s%s", DIM, m ? "no requests yet" : "no server", RESET));
    col_add(c, arena_printf(a, "%*s%s%s%s", (int)(cw > 6 ? cw - 6 : 0), "", DIM, arena_printf(a, "%6s", kfmt(a, top)), RESET));
    area(a, &f->hist->tok, cw, rows, top, ORANGE, c);

    // prefill
    if (ncol >= 2) {
        c = &cols[1];
        const JValue *lr = last_read(m);
        double pre = reading ? live_prefill(m) : prefill_rate(lr);
        double ptop = 0;
        for (size_t i = 0; i < f->hist->pre.n; i++) ptop = fmax(ptop, f->hist->pre.v[i]);
        ptop = nice_top(fmax(ptop, pre));
        col_add(c, head(a, "PREFILL", reading ? "reading now" : lr ? "last read" : ""));
        big(a, fx(a, pre, 0), reading ? PURPLE : pre > 0 ? WHITE : GREY, "tok/s", c);
        if (reading) {
            double tot = num(m, "prompt_total"), done = num(m, "prompt_done"), re = num(m, "reused");
            col_add(c, arena_printf(a, "%s%s / %s tokens · %s%% cached%s", DIM, kfmt(a, done), kfmt(a, tot),
                                    fx(a, tot > 0 ? 100 * re / tot : 0, 0), RESET));
        } else if (lr) {
            double p = num(lr, "prompt");
            col_add(c, arena_printf(a, "%s%s tok read in %s · %s%% cached%s", DIM, kfmt(a, read_tokens(lr)),
                                    duration(a, num(lr, "prefill_ms") / 1000), fx(a, p > 0 ? 100 * num(lr, "reused") / p : 0, 0), RESET));
        } else col_add(c, arena_printf(a, "%s%s%s", DIM, last ? "every prompt so far was cached" : "", RESET));
        col_add(c, arena_printf(a, "%*s%s%6s%s", (int)(cw > 6 ? cw - 6 : 0), "", DIM, kfmt(a, ptop), RESET));
        area(a, &f->hist->pre, cw, rows, ptop, WHITE, c);
    }

    // the machine
    if (ncol == 3) {
        c = &cols[2];
        size_t mw = c->w;
        const Sys *s = &f->sys;
        size_t th = (size_t)CLAMP(s->thermal, 0, 3);
        col_add(c, head(a, "MACHINE", arena_printf(a, "thermal %s", THERMAL[th])));
        double galloc = num(m, "gpu_allocated"), gws = num(m, "gpu_working_set");
        double ram_used = (double)s->ram_used, ram_total = (double)s->ram_total;
        size_t bw = mw > 26 ? mw - 26 : 4;
        col_add(c, arena_printf(a, "%s %s", kv(a, "GPU load", s->has_gpu ? arena_printf(a, "%s %%", fx(a, s->gpu_util, 0)) : "n/a", 25),
                                bar(a, s->gpu_util / 100, bw, PURPLE)));
        col_add(c, arena_printf(a, "%s %s",
                                kv(a, "GPU memory", m ? arena_printf(a, "%s / %s GB", fx(a, gb(galloc), 1), fx(a, gb(gws), 0)) : "-", 25),
                                bar(a, gws > 0 ? galloc / gws : 0, bw, PURPLE)));
        col_add(c, arena_printf(a, "%s %s",
                                kv(a, "System RAM", arena_printf(a, "%s / %s GB", fx(a, gb(ram_used), 1), fx(a, gb(ram_total), 0)), 25),
                                bar(a, ram_total > 0 ? ram_used / ram_total : 0, bw, s->swap_used > 1ull << 30 ? ORANGE : GREEN)));
        col_add(c, kv(a, "Swap", arena_printf(a, "%s GB", fx(a, gb((double)s->swap_used), 1)), 25));
        col_add(c, arena_printf(a, "%*s%s%6s%s", (int)(mw > 6 ? mw - 6 : 0), "", DIM, "100 %", RESET));
        area(a, &f->hist->gpu, mw, rows, 100, PURPLE, c);
        col_add(c, arena_printf(a, "%sGPU load, the last %zu s%s", DIM, MIN(mw, COUNT(f->hist->gpu.v) / 2), RESET));
    }
    join(a, o, cols, ncol, gap);
}

// Recent requests, newest first, as many as room lines hold (title and header included).
static void requests_table(Arena *a, const JValue *m, size_t room, Col *c) {
    col_add(c, head(a, "RECENT REQUESTS", ""));
    col_add(c, arena_printf(a, "%s%-9s%-10s%8s%8s%7s%8s%9s  %s%s", DIM, "Time", "API", "Prompt", "Cached", "Output", "Rate",
                            "Duration", "Finish", RESET));
    const JValue *rec = get(m, "recent");
    if (!json_is(rec, J_ARRAY) || rec->arr.len == 0) {
        col_add(c, arena_printf(a, "%sno requests yet%s", DIM, RESET));
        return;
    }
    for (size_t k = rec->arr.len, shown = 0; k > 0 && shown + 2 < room; shown++) {
        const JValue *r = rec->arr.items[--k];
        const char *fin = jstr(r, "finish");
        const char *fc = !strcmp(fin, "tool_calls") ? ORANGE : !strcmp(fin, "length") ? RED : GREEN;
        double p = num(r, "prompt");
        col_add(c, arena_printf(a, "%s%-9s%s%-10s%8s%8s%7s%8s%9s  %s%s%s", WHITE, clock_str(a, (int64_t)num(r, "end")), RESET,
                                jstr(r, "api"), kfmt(a, p), arena_printf(a, "%s%%", fx(a, p > 0 ? 100 * num(r, "reused") / p : 0, 0)),
                                fx(a, num(r, "output"), 0), fx(a, decode_rate(r), 1),
                                duration(a, (num(r, "prefill_ms") + num(r, "decode_ms")) / 1000), fc, fin, RESET));
    }
}

// Tokens per request: stacked columns, the prompt read (grey) under the output (orange).
static void request_bars(Arena *a, const JValue *m, size_t w, size_t rows, Col *c) {
    const JValue *rec = get(m, "recent");
    size_t n = json_is(rec, J_ARRAY) ? rec->arr.len : 0;
    size_t k = MIN(n, (w + 1) / 3);
    col_add(c, head(a, "PER REQUEST", arena_printf(a, "last %zu", k)));
    col_add(c, arena_printf(a, "%s■%s %sread%s  %s■%s %sgenerated%s", GREY, RESET, DIM, RESET, ORANGE, RESET, DIM, RESET));
    double mx = 0;
    for (size_t i = n - k; i < n; i++) mx = fmax(mx, read_tokens(rec->arr.items[i]) + num(rec->arr.items[i], "output"));
    static const char *const eighth[] = {" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
    size_t h8 = rows * 8;
    for (size_t r = 0; r < rows; r++) {
        Buf o = {0};
        size_t lo = (rows - 1 - r) * 8;
        for (size_t i = n - k; i < n; i++) {
            const JValue *q = rec->arr.items[i];
            double rd = read_tokens(q), out = num(q, "output");
            size_t r8 = mx > 0 ? (size_t)round(rd / mx * (double)h8) : 0;
            size_t t8 = mx > 0 ? (size_t)round((rd + out) / mx * (double)h8) : 0;
            if (out > 0 && t8 <= r8) t8 = r8 + 1;
            size_t fill = t8 > lo ? MIN(t8 - lo, 8) : 0;
            if (i > n - k) buf_addc(&o, ' ');
            if (!fill) {
                buf_adds(&o, "  ");
                continue;
            }
            const char *color = (double)lo + (double)fill / 2 < (double)r8 ? GREY : ORANGE;
            buf_printf(&o, "%s%s%s%s", color, eighth[fill], eighth[fill], RESET);
        }
        col_add(c, arena_strndup(a, o.ptr ? o.ptr : "", o.len));
        buf_free(&o);
    }
    size_t span = 3 * k - 1;
    if (span >= 14) col_add(c, arena_printf(a, "%sOldest%*s%s", DIM, (int)(span - 6), "Latest", RESET));
    else if (k > 0) col_add(c, arena_printf(a, "%stokens, newest right%s", DIM, RESET));
}

static void last_and_best(Arena *a, const JValue *m, size_t w, Col *c) {
    const JValue *r = recent_last(m);
    col_add(c, head(a, "LAST REQUEST", ""));
    if (!r) col_add(c, arena_printf(a, "%snone yet%s", DIM, RESET));
    else {
        double p = num(r, "prompt");
        col_add(c, kv(a, "Prompt", arena_printf(a, "%s tok in %s", kfmt(a, p), duration(a, num(r, "prefill_ms") / 1000)), w));
        col_add(c, kv(a, "Prefix cache hit", arena_printf(a, "%s %%", fx(a, p > 0 ? 100 * num(r, "reused") / p : 0, 0)), w));
        col_add(c, kv(a, "Decode", arena_printf(a, "%s tok/s", fx(a, decode_rate(r), 1)), w));
        col_add(c, kv(a, "Output", arena_printf(a, "%s tok · %s", fx(a, num(r, "output"), 0), jstr(r, "finish")), w));
    }
    const JValue *rec = get(m, "recent");
    size_t n = json_is(rec, J_ARRAY) ? rec->arr.len : 0;
    double bd = 0, bp = 0;
    for (size_t i = 0; i < n; i++) {
        bd = fmax(bd, decode_rate(rec->arr.items[i]));
        bp = fmax(bp, prefill_rate(rec->arr.items[i]));
    }
    col_add(c, "");
    col_add(c, head(a, "BEST", arena_printf(a, "of the last %zu", n)));
    col_add(c, kv(a, "Decode", n ? arena_printf(a, "%s tok/s", fx(a, bd, 1)) : "-", w));
    col_add(c, kv(a, "Prefill", bp > 0 ? arena_printf(a, "%s tok/s", commas(a, bp)) : "-", w));
}

static void totals(Arena *a, const JValue *m, size_t w, Col *c) {
    double pt = num(m, "prompt_tokens"), rt = num(m, "reused_tokens"), ot = num(m, "output_tokens"), op = num(m, "output_passes");
    col_add(c, head(a, "TOTALS", ""));
    col_add(c, kv(a, "Requests served", commas(a, num(m, "requests")), w));
    col_add(c, kv(a, "Tokens written", commas(a, ot), w));
    col_add(c, kv(a, "Prompt tokens", commas(a, pt), w));
    col_add(c, kv(a, "From cache", pt > 0 ? arena_printf(a, "%s (%s %%)", commas(a, rt), fx(a, 100 * rt / pt, 0)) : "0", w));
    col_add(c, kv(a, "Tokens a pass", op > 0 ? fx(a, ot / op, 2) : "-", w));
    col_add(c, kv(a, "Conversations kept", fx(a, num(m, "convs"), 0), w));
    col_add(c, kv(a, "Uptime", m ? duration(a, num(m, "now") - num(m, "started")) : "-", w));
}

static void requests_tab(Arena *a, Buf *o, const JValue *m, size_t w, size_t room) {
    Col cols[4] = {{.w = 72}};
    size_t n = 1, gap = 4;
    if (w >= 150) {
        size_t rest = w - 2 - 72 - 3 * gap;
        size_t bw = MIN(rest / 3, 32);
        cols[1].w = bw;
        cols[2].w = (rest - bw) / 2;
        cols[3].w = rest - bw - cols[2].w;
        request_bars(a, m, bw, room > 5 ? MIN(room - 4, 8) : 1, &cols[1]);
        last_and_best(a, m, cols[2].w, &cols[2]);
        totals(a, m, cols[3].w, &cols[3]);
        n = 4;
    } else if (w >= 106) {
        cols[1].w = w - 2 - 72 - gap;
        last_and_best(a, m, cols[1].w, &cols[1]);
        col_add(&cols[1], "");
        totals(a, m, cols[1].w, &cols[1]);
        n = 2;
    } else cols[0].w = w - 2;
    requests_table(a, m, room, &cols[0]);
    for (size_t i = 0; i < n; i++) cols[i].n = MIN(cols[i].n, room);
    join(a, o, cols, n, gap);
}

// The conversations the server keeps, as cards: tokens kept for the next turn and last use.
static void conversations_tab(Arena *a, Buf *o, const JValue *m, size_t w, size_t room) {
    const JValue *cv = get(m, "conversations");
    if (!json_is(cv, J_ARRAY) || cv->arr.len == 0) {
        buf_printf(o, " %sno conversations kept yet%s\n", DIM, RESET);
        return;
    }
    size_t per = w >= 150 ? 3 : w >= 100 ? 2 : 1, gap = 4;
    size_t cw = (w - 2 - gap * (per - 1)) / per;
    double now = num(m, "now");
    size_t shown = 0;
    for (size_t i = 0; i < cv->arr.len && shown + 5 <= room; i += per, shown += 5) {
        Col cols[3] = {{.w = cw}, {.w = cw}, {.w = cw}};
        size_t k = 0;
        for (; k < per && i + k < cv->arr.len; k++) {
            const JValue *conv = cv->arr.items[i + k];
            const JValue *av = get(conv, "active");
            bool act = av && av->kind == J_BOOL && av->b;
            double t = num(conv, "tokens"), cap = num(conv, "cap");
            Col *c = &cols[k];
            col_add(c, arena_printf(a, "%s%sConversation %zu%s  %s%s%s", BOLD, WHITE, i + k + 1, RESET, act ? GREEN : DIM,
                                    act ? "● active" : "idle", RESET));
            col_add(c, kv(a, "Context", arena_printf(a, "%s / %s · %s %%", kfmt(a, t), kfmt(a, cap), fx(a, cap > 0 ? 100 * t / cap : 0, 0)), cw));
            col_add(c, bar(a, cap > 0 ? t / cap : 0, cw, act ? ORANGE : PURPLE));
            col_add(c, kv(a, "Last used", num(conv, "last") > 0 ? ago(a, now - num(conv, "last")) : "-", cw));
        }
        join(a, o, cols, k, gap);
        buf_addc(o, '\n');
    }
    if (shown / 5 * per < cv->arr.len)
        buf_printf(o, " %s%zu more (a taller window shows them)%s\n", DIM, cv->arr.len - shown / 5 * per, RESET);
}

static void hardware_tab(Arena *a, Buf *o, const MonitorFrame *f, size_t w, size_t room) {
    const JValue *m = f->m;
    const Sys *s = &f->sys;
    size_t gap = 4, cw = w >= 100 ? (w - 2 - gap) / 2 : w - 2;
    Col cols[2] = {{.w = cw}, {.w = w >= 100 ? w - 2 - gap - cw : cw}};
    Col *c = &cols[0];
    size_t th = (size_t)CLAMP(s->thermal, 0, 3);
    col_add(c, head(a, "GPU", s->has_gpu ? arena_printf(a, "%s %% now · thermal %s", fx(a, s->gpu_util, 0), THERMAL[th])
                                         : arena_printf(a, "thermal %s", THERMAL[th])));
    size_t rows = room > 4 ? MIN(room - 3, 10) : 1;
    area(a, &f->hist->gpu, cw, rows, 100, PURPLE, c);
    col_add(c, arena_printf(a, "%sload over the last %zu s, 0 to 100 %%%s", DIM, MIN(cw, COUNT(f->hist->gpu.v) / 2), RESET));

    c = w >= 100 ? &cols[1] : &cols[0];
    size_t kw = c->w > 30 ? c->w - 30 : c->w, bw = c->w > kw + 1 ? c->w - kw - 1 : 4;
    if (c == &cols[0]) col_add(c, "");
    double galloc = num(m, "gpu_allocated"), gws = num(m, "gpu_working_set");
    double ram_used = (double)s->ram_used, ram_total = (double)s->ram_total;
    double pt = num(m, "prompt_tokens"), rt = num(m, "reused_tokens"), ctx = num(m, "ctx"), conv = context_tokens(m);
    double ot = num(m, "output_tokens"), op = num(m, "output_passes");
    col_add(c, head(a, "MEMORY", ""));
    col_add(c, arena_printf(a, "%s %s", kv(a, "GPU memory", m ? arena_printf(a, "%s / %s GB", fx(a, gb(galloc), 1), fx(a, gb(gws), 0)) : "-", kw),
                            bar(a, gws > 0 ? galloc / gws : 0, bw, PURPLE)));
    col_add(c, arena_printf(a, "%s %s", kv(a, "System RAM", arena_printf(a, "%s / %s GB", fx(a, gb(ram_used), 1), fx(a, gb(ram_total), 0)), kw),
                            bar(a, ram_total > 0 ? ram_used / ram_total : 0, bw, s->swap_used > 1ull << 30 ? ORANGE : GREEN)));
    col_add(c, kv(a, "Swap", arena_printf(a, "%s GB", fx(a, gb((double)s->swap_used), 1)), kw));
    col_add(c, "");
    col_add(c, head(a, "ENGINE", m ? jstr(m, "pack") : ""));
    col_add(c, arena_printf(a, "%s %s", kv(a, "Prompt cache", pt > 0 ? arena_printf(a, "%s %% reused", fx(a, 100 * rt / pt, 1)) : "-", kw),
                            bar(a, pt > 0 ? rt / pt : 0, bw, GREEN)));
    col_add(c, arena_printf(a, "%s %s", kv(a, "Context", m ? arena_printf(a, "%s / %s", kfmt(a, conv), kfmt(a, ctx)) : "-", kw),
                            bar(a, ctx > 0 ? conv / ctx : 0, bw, PURPLE)));
    col_add(c, kv(a, "Speculation (MTP)", op > 0 ? arena_printf(a, "%s tokens a pass", fx(a, ot / op, 2)) : "-", kw));
    Buf who = {0};
    for (size_t i = 0; i < f->n_sessions; i++) {
        if (i > 0) buf_adds(&who, ", ");
        buf_adds(&who, f->sessions[i].agent);
    }
    col_add(c, kv(a, "Sessions", f->n_sessions ? arena_printf(a, "%zu: %.*s", f->n_sessions, (int)who.len, who.ptr) : "none", kw));
    buf_free(&who);
    for (size_t i = 0; i < 2; i++) cols[i].n = MIN(cols[i].n, room);
    join(a, o, cols, w >= 100 ? 2 : 1, gap);
}

// The tail of the server log (~/Library/Logs/saetta/serve-<port>.log).
static void log_tab(Arena *a, Buf *o, const JValue *m, size_t room, size_t w, bool inproc) {
    if (inproc) {
        buf_printf(o, " %sthe model runs in this process: no server log%s\n", DIM, RESET);
        return;
    }
    uint16_t port = (uint16_t)num(m, "port");
    const char *home = getenv("HOME");
    char *path = arena_printf(a, "%s/Library/Logs/saetta/serve-%u.log", home ? home : "", port > 0 ? port : 8080);
    buf_printf(o, " %s%s%s\n", DIM, path, RESET);
    char *text;
    size_t len;
    if (read_file(path, 4 << 20, &text, &len)) {
        buf_printf(o, " %sno log file (a server started by hand logs to its terminal)%s\n", DIM, RESET);
        return;
    }
    VecStr lines = {0};
    size_t s = 0;
    for (size_t i = 0; i <= len; i++) {
        if (i == len || text[i] == '\n') {
            if (i > s) vec_push(&lines, str_n(text + s, i - s));
            s = i + 1;
        }
    }
    size_t keep = room > 1 ? room - 1 : 1;
    size_t first = lines.len > keep ? lines.len - keep : 0;
    for (size_t i = first; i < lines.len; i++) {
        Str ln = fit(lines.ptr[i], w > 2 ? w - 2 : 0);
        bool warn = str_find(ln, S("error"), 0) >= 0 || str_find(ln, S("warning"), 0) >= 0;
        buf_printf(o, " %s%.*s%s\n", warn ? ORANGE : "", (int)ln.len, ln.ptr, warn ? RESET : "");
    }
    vec_free(&lines);
    free(text);
}

JValue *monitor_read_snapshot(Arena *a, const char *path) {
    // server snapshot; stale or missing means no server
    JValue *m = NULL;
    char *text;
    size_t len;
    if (!read_file(path, 1 << 20, &text, &len)) {
        Str t = str_n(arena_dup(a, text, len + 1), len);
        free(text);
        if (t.len > 0 && json_parse(a, t, true, &m)) m = NULL;
    }
    int32_t pid = (int32_t)num(m, "pid");
    bool up = m && pid > 0 && kill(pid, 0) == 0 && instance_running(NULL);
    return up ? m : NULL; // the last server's numbers are stale
}

void monitor_push(MonitorHists *h, const JValue *m, const MonitorSys *sys) {
    // a request that started and ended between two samples still shows: its own speeds
    double reqs = m ? num(m, "requests") : 0;
    bool ended = m && reqs != h->seen_requests && h->seen_requests >= 0 && h->tok.n > 0;
    h->seen_requests = reqs;
    const JValue *last = ended ? recent_last(m) : NULL;
    double tok = m ? num(m, "tok_s") : 0, pre = live_prefill(m);
    if (last && tok == 0) tok = decode_rate(last);
    if (last && pre == 0) pre = prefill_rate(last);
    hist_push(&h->tok, tok);
    hist_push(&h->pre, pre);
    hist_push(&h->gpu, sys->has_gpu ? sys->gpu_util : 0);
}

MonitorView monitor_next_view(MonitorView v, bool back) {
    return (MonitorView)(((int)v + (back ? MONITOR_VIEWS - 1 : 1)) % MONITOR_VIEWS);
}

void monitor_frame(Arena *a, Buf *o, const MonitorFrame *f) {
    if (f->unavailable) {
        buf_printf(o, " %s saetta %s \n\n %s%s%s\n %s%s%s\n\n %s%s%s\n", BADGE, RESET, WHITE, f->unavailable, RESET, DIM,
                   f->unavailable_hint ? f->unavailable_hint : "", RESET, DIM, f->keys, RESET);
        return;
    }
    size_t w = MAX(f->w, 60), h = MAX(f->h, 24);
    const JValue *m = f->m;
    const char *state = m ? jstr(m, "state") : "";

    // header: brand, model and pack; the state and the address on the right
    Buf left = {0}, right = {0};
    buf_printf(&left, " %s saetta %s ", BADGE, RESET);
    if (m) buf_printf(&left, " %s/%s  %s%s%s  %s%s%s", DIM, RESET, BOLD, jstr(m, "model"), RESET, DIM, jstr(m, "pack"), RESET);
    else buf_printf(&left, " %s%s%s  %s%s%s", WHITE, f->offline, RESET, DIM, f->offline_hint ? f->offline_hint : "", RESET);
    if (m) {
        const char *st = !strcmp(state, "generating") ? ORANGE "Generating" : !strcmp(state, "reading") ? PURPLE "Reading prompt"
                                                                                                         : DIM "Idle";
        const char *where = f->inproc ? "in this process" : arena_printf(a, "127.0.0.1:%s", fx(a, num(m, "port"), 0));
        buf_printf(&right, "%s%s%s  %s%s%s", BOLD, st, RESET, DIM, where, RESET);
    }
    size_t lv = vis(buf_str(&left)), rv = vis(buf_str(&right));
    if (rv && lv + rv + 3 <= w) buf_printf(o, "%s%*s%s", buf_str(&left).ptr, (int)(w - lv - rv - 1), "", buf_str(&right).ptr);
    else buf_adds(o, fit_ansi(a, buf_str(&left).ptr, w));
    buf_adds(o, "\n\n");
    buf_free(&left);
    buf_free(&right);

    // the hero row
    size_t rows = h >= 44 ? 8 : h >= 36 ? 6 : h >= 30 ? 4 : 2;
    hero(a, o, f, w, rows);
    buf_addc(o, '\n');

    // the tabs
    const JValue *cv = get(m, "conversations");
    static const char *const names[MONITOR_VIEWS] = {"Requests", "Conversations", "Hardware", "Log"};
    const char *counts[MONITOR_VIEWS] = {m ? fx(a, num(m, "requests"), 0) : "",
                                         json_is(cv, J_ARRAY) ? arena_printf(a, "%zu", cv->arr.len) : "", "", ""};
    buf_addc(o, ' ');
    for (size_t k = 0; k < MONITOR_VIEWS; k++) {
        bool on = (size_t)f->view == k;
        buf_printf(o, "%s%s%s%s", on ? BOLD UNDER : "", on ? WHITE : DIM, names[k], RESET);
        if (*counts[k]) buf_printf(o, " %s%s%s", on ? ORANGE : DIM, counts[k], RESET);
        buf_adds(o, "    ");
    }
    buf_printf(o, "\n %s", GREY);
    for (size_t k = 0; k + 2 < w; k++) buf_adds(o, "─");
    buf_printf(o, "%s\n", RESET);

    // the tab's panel: what the hero row, the tabs and the status lines leave
    // header 2, hero 6 + rows (+1: the machine's caption), a blank, tabs 2, status 3
    size_t used = 14 + rows + (w >= 100 ? 1 : 0);
    size_t room = h > used + 3 ? h - used : 3;
    switch (f->view) {
    case MONITOR_REQUESTS: requests_tab(a, o, m, w, room); break;
    case MONITOR_CONVERSATIONS: conversations_tab(a, o, m, w, room); break;
    case MONITOR_HARDWARE: hardware_tab(a, o, f, w, room); break;
    case MONITOR_LOG: log_tab(a, o, m, room, w, f->inproc); break;
    default: break;
    }
    if (!m && f->waiting) buf_printf(o, " %s%s%s\n", DIM, f->waiting, RESET);

    // the status line, then the keys
    buf_addc(o, '\n');
    if (m) {
        const char *now = clock_str(a, (int64_t)num(m, "now"));
        const char *what = !strcmp(state, "generating")
                               ? arena_printf(a, "generating %s/%s at %s tok/s", fx(a, num(m, "gen"), 0), fx(a, num(m, "max_tokens"), 0),
                                              fx(a, num(m, "tok_s"), 1))
                           : !strcmp(state, "reading")
                               ? arena_printf(a, "reading %s/%s", kfmt(a, num(m, "prompt_done")), kfmt(a, num(m, "prompt_total")))
                               : "idle";
        const char *l = arena_printf(a, " %s%s%s  %s%s live | %s%s", WHITE, now, RESET, DIM, f->inproc ? "engine" : "server", what, RESET);
        const char *r = arena_printf(a, "%s%s requests served · %s tokens written%s", DIM, commas(a, num(m, "requests")),
                                     commas(a, num(m, "output_tokens")), RESET);
        size_t a1 = vis(str(l)), a2 = vis(str(r));
        if (a1 + a2 + 3 <= w) buf_printf(o, "%s%*s%s\n", l, (int)(w - a1 - a2 - 1), "", r);
        else buf_printf(o, "%s\n", fit_ansi(a, l, w));
    }
    buf_printf(o, " %s\n", fit_ansi(a, arena_printf(a, "%s%s%s", DIM, f->keys, RESET), w - 1));
}

// The monitor's own frame: the snapshot at path, the sessions registered on this Mac.
static void frame(Arena *a, Buf *o, const char *path, MonitorHists *hist, Size sz, MonitorView view) {
    Sys sys = monitor_sample();
    const JValue *m = monitor_read_snapshot(a, path);
    monitor_push(hist, m, &sys);
    Client *sessions;
    size_t n_sessions = instance_clients(a, &sessions);
    MonitorFrame f = {
        .m = m, .sys = sys, .hist = hist, .w = sz.w, .h = sz.h, .view = view, .sessions = sessions,
        .n_sessions = n_sessions, .offline = "no saetta server is running",
        .offline_hint = "start one with: saetta start claude", .waiting = "waiting for a server...",
        .keys = "tab next  ·  r requests  ·  c conversations  ·  h hardware  ·  l log  ·  space freeze  ·  q quit (the server keeps running)",
    };
    monitor_frame(a, o, &f);
}

static Err live_loop(const char *path, MonitorHists *hist, int *code) {
    bool frozen = false;
    MonitorView view = MONITOR_REQUESTS;
    for (;;) {
        if (!frozen) {
            Arena a = {0};
            Buf body = {0};
            frame(&a, &body, path, hist, size(), view);
            // redrawn in place: clear the rest of each line, then everything below
            Buf out = {0};
            buf_adds(&out, "\x1b[H");
            for (size_t i = 0; i < body.len; i++) {
                if (body.ptr[i] == '\n') buf_adds(&out, "\x1b[K");
                buf_addc(&out, body.ptr[i]);
            }
            buf_adds(&out, "\x1b[J");
            Err e = write_all(out.ptr, out.len);
            buf_free(&out);
            buf_free(&body);
            arena_reset(&a);
            TRY(e);
        }
        // wait up to 500 ms for a key
        struct pollfd fds = {.fd = 0, .events = POLLIN, .revents = 0};
        if (poll(&fds, 1, 500) > 0) {
            char b[8];
            ssize_t n = read(0, b, sizeof b);
            if (n <= 0) {
                *code = 0;
                return OK;
            }
            for (ssize_t i = 0; i < n; i++) {
                switch (b[i]) {
                case 'q': case 'Q': case 3: case 27: *code = 0; return OK;
                case ' ': frozen = !frozen; break;
                case 'r': view = MONITOR_REQUESTS; break;
                case 'c': view = MONITOR_CONVERSATIONS; break;
                case 'l': view = MONITOR_LOG; break;
                case 'h': view = MONITOR_HARDWARE; break;
                case '\t': view = monitor_next_view(view, false); break;
                default: break;
                }
            }
        }
    }
}

Err monitor_run(const char *const *args, size_t n, int *code) {
    bool once = false;
    MonitorView view_once = MONITOR_REQUESTS;
    for (size_t i = 0; i < n; i++) {
        if (strcmp(args[i], "--once") == 0) once = true;
        else if (strcmp(args[i], "--conversations") == 0) view_once = MONITOR_CONVERSATIONS;
        else if (strcmp(args[i], "--log") == 0) view_once = MONITOR_LOG;
        else if (strcmp(args[i], "--hardware") == 0) view_once = MONITOR_HARDWARE;
        else {
            dbg("usage: saetta monitor [--once [--conversations | --hardware | --log]]\n");
            *code = 64;
            return OK;
        }
    }
    const char *home = getenv("HOME");
    if (!home) return "NoHome";
    Arena pa = {0};
    const char *path = path_join(&pa, path_join(&pa, path_join(&pa, home, ".saetta"), "run"), "metrics.json");

    MonitorHists hist = {0};
    Err e = OK;
    if (once) {
        Arena a = {0};
        Buf out = {0};
        frame(&a, &out, path, &hist, size(), view_once);
        e = write_all(out.ptr ? out.ptr : "", out.len);
        buf_free(&out);
        arena_reset(&a);
        arena_reset(&pa);
        if (!e) *code = 0;
        return e;
    }

    // full screen: alternate buffer, hidden cursor, keys unbuffered
    struct termios saved;
    bool tty = tcgetattr(0, &saved) == 0;
    if (tty) {
        struct termios raw = saved;
        raw.c_lflag &= ~(tcflag_t)(ICANON | ECHO);
        tcsetattr(0, TCSANOW, &raw);
    }
    e = write_all("\x1b[?1049h\x1b[?25l", 14);
    if (!e) {
        e = live_loop(path, &hist, code);
        (void)write_all("\x1b[?25h\x1b[?1049l", 14);
    }
    if (tty) tcsetattr(0, TCSANOW, &saved);
    arena_reset(&pa);
    return e;
}
