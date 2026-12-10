// Tests for src/monitor.c's frame: every tab of a server's snapshot drawn within the terminal's
// size. SAETTA_TEST_MONITOR_PRINT=1 prints the frames (to look at them).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../monitor.h"
#include "../test.h"

static const char SNAPSHOT[] =
    "{\"pid\":1,\"port\":8080,\"model\":\"qwen4-35b-a3b\",\"pack\":\"Qwen4-35B-A3B-4bit-text\",\"ctx\":1048576,"
    "\"started\":1796900000,\"now\":1796900543,\"gpu_allocated\":43338514432,\"gpu_working_set\":115448725504,"
    "\"state\":\"generating\",\"api\":\"openai\",\"prompt_total\":62975,\"prompt_done\":62975,\"reused\":62974,"
    "\"gen\":412,\"passes\":120,\"max_tokens\":2048,\"elapsed_s\":4.2,\"tok_s\":118.4,\"requests\":15,"
    "\"prompt_tokens\":551055,\"reused_tokens\":453408,\"output_tokens\":13170,\"output_passes\":3500,"
    "\"ck\":[62974,63062],\"convs\":2,"
    "\"recent\":["
    "{\"end\":1796900410,\"api\":\"openai\",\"prompt\":29232,\"reused\":0,\"output\":85,\"passes\":22,\"prefill_ms\":7491,\"decode_ms\":853,\"finish\":\"tool_calls\"},"
    "{\"end\":1796900450,\"api\":\"anthropic\",\"prompt\":31200,\"reused\":29231,\"output\":640,\"passes\":170,\"prefill_ms\":610,\"decode_ms\":5400,\"finish\":\"stop\"},"
    "{\"end\":1796900500,\"api\":\"openai\",\"prompt\":62975,\"reused\":31200,\"output\":2048,\"passes\":540,\"prefill_ms\":9100,\"decode_ms\":17900,\"finish\":\"length\"},"
    "{\"end\":1796900530,\"api\":\"openai\",\"prompt\":62975,\"reused\":62974,\"output\":87,\"passes\":23,\"prefill_ms\":9,\"decode_ms\":368,\"finish\":\"tool_calls\"}],"
    "\"conversations\":[{\"tokens\":63062,\"cap\":1048576,\"last\":1796900540,\"active\":true},"
    "{\"tokens\":29317,\"cap\":1048576,\"last\":1796900410,\"active\":false}]}";

// The widest line of a frame, in terminal columns (escapes skipped), and its line count.
static void measure(Str s, size_t *widest, size_t *lines) {
    *widest = 0;
    *lines = 0;
    size_t col = 0;
    for (size_t i = 0; i < s.len; i++) {
        unsigned char ch = (unsigned char)s.ptr[i];
        if (ch == 0x1b) {
            while (i < s.len && !((s.ptr[i] >= 'a' && s.ptr[i] <= 'z') || (s.ptr[i] >= 'A' && s.ptr[i] <= 'Z'))) i++;
            continue;
        }
        if (ch == '\n') {
            *widest = MAX(*widest, col);
            *lines += 1;
            col = 0;
        } else if ((ch & 0xC0) != 0x80) col += 1;
    }
}

TEST(monitor_frame_fits) {
    Arena a = {0};
    JValue *m;
    EXPECT(!json_parse(&a, str(SNAPSHOT), true, &m));
    MonitorHists hist = {0};
    MonitorSys sys = {.has_gpu = true, .gpu_util = 92, .ram_total = 128ull << 30, .ram_used = 54ull << 30, .swap_used = 1ull << 29};
    for (int i = 0; i < 200; i++) {
        hist.tok.v[hist.tok.n++] = i > 120 ? 100 + 20 * sin(i / 5.0) : i > 60 && i < 80 ? 140 : 0;
        hist.pre.v[hist.pre.n++] = i > 100 && i < 118 ? 3400 + 40 * i : 0;
        hist.gpu.v[hist.gpu.n++] = i > 60 ? 90 : 3;
    }
    bool print = getenv("SAETTA_TEST_MONITOR_PRINT") != NULL;
    static const size_t sizes[][2] = {{160, 46}, {120, 40}, {90, 30}, {60, 24}};
    for (size_t s = 0; s < COUNT(sizes); s++)
        for (int v = 0; v < MONITOR_VIEWS; v++) {
            if (v == MONITOR_LOG) continue; // reads this Mac's log file
            Buf o = {0};
            MonitorFrame f = {.m = m, .sys = sys, .hist = &hist, .w = sizes[s][0], .h = sizes[s][1], .view = (MonitorView)v,
                              .inproc = false, .keys = "tab next  ·  q quit"};
            monitor_frame(&a, &o, &f);
            size_t widest, lines;
            measure(buf_str(&o), &widest, &lines);
            if (print) printf("--- %zux%zu view %d: widest %zu, %zu lines\n%.*s", sizes[s][0], sizes[s][1], v, widest, lines,
                              (int)o.len, o.ptr);
            EXPECT(widest <= sizes[s][0]);
            EXPECT(lines <= sizes[s][1]);
            buf_free(&o);
        }
    EXPECT(monitor_next_view(MONITOR_LOG, false) == MONITOR_REQUESTS);
    EXPECT(monitor_next_view(MONITOR_REQUESTS, true) == MONITOR_LOG);
    arena_reset(&a);
}
