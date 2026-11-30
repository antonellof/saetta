// Tests of the streamed reply split (src/split.h): what goes out early never changes and
// never includes a byte a later token could take back.
#include "../split.h"
#include "../test.h"

typedef struct {
    Buf reasoning, content;
} Sent;

// Appends piece to the splitter and collects what split_poll lets out.
static void feed(Splitter *sp, Sent *out, Str piece) {
    buf_addstr(&sp->text, piece);
    SplitPoll d = split_poll(sp, false);
    buf_addstr(&out->reasoning, d.reasoning);
    buf_addstr(&out->content, d.content);
}

static void finish(Splitter *sp, Sent *out) {
    SplitPoll d = split_poll(sp, true);
    buf_addstr(&out->reasoning, d.reasoning);
    buf_addstr(&out->content, d.content);
}

static void sent_free(Sent *s, Splitter *sp) {
    buf_free(&s->reasoning);
    buf_free(&s->content);
    buf_free(&sp->text);
}

// Every way of cutting the text in three pieces streams the same reasoning and content as
// the whole text at once.
TEST(split_reasoning_and_answer_across_chunk_boundaries) {
    Str text = S("\n  Let me think: caf\xc3\xa9 \xe2\x9c\x93.\n</think>\n\nThe answer is 42 \xf0\x9f\x98\x80.  \n");
    for (size_t i = 0; i <= text.len; i++)
        for (size_t j = i; j <= text.len; j++) {
            Splitter sp = {.thinking = true};
            Sent s = {0};
            feed(&sp, &s, str_sub(text, 0, i));
            feed(&sp, &s, str_sub(text, i, j));
            feed(&sp, &s, str_sub(text, j, text.len));
            finish(&sp, &s);
            if (!str_eq(buf_str(&s.content), S("The answer is 42 \xf0\x9f\x98\x80.")))
                dbg("cut at %zu, %zu: \"%.*s\"\n", i, j, (int)s.content.len, s.content.ptr);
            EXPECT_STR(buf_str(&s.reasoning), S("Let me think: caf\xc3\xa9 \xe2\x9c\x93."));
            EXPECT_STR(buf_str(&s.content), S("The answer is 42 \xf0\x9f\x98\x80."));
            sent_free(&s, &sp);
        }
}

TEST(split_holds_back_a_partial_think_close) {
    Splitter sp = {.thinking = true};
    Sent s = {0};
    feed(&sp, &s, S("abc</thi"));
    EXPECT_STR(buf_str(&s.reasoning), S("abc"));
    feed(&sp, &s, S("nk>x"));
    EXPECT_STR(buf_str(&s.reasoning), S("abc"));
    finish(&sp, &s);
    EXPECT_STR(buf_str(&s.content), S("x"));
    sent_free(&s, &sp);
}

TEST(split_holds_back_a_tool_call_start) {
    Splitter sp = {0};
    Sent s = {0};
    feed(&sp, &s, S("Sure.\n<tool_"));
    EXPECT_STR(buf_str(&s.content), S("Sure."));
    feed(&sp, &s, S("call>\n<function=f>\n"));
    EXPECT_STR(buf_str(&s.content), S("Sure."));
    finish(&sp, &s);
    EXPECT_STR(buf_str(&s.content), S("Sure."));
    // a tail that turns out not to be a tag goes out
    Splitter sp2 = {0};
    Sent s2 = {0};
    feed(&sp2, &s2, S("a <tool"));
    EXPECT_STR(buf_str(&s2.content), S("a"));
    feed(&sp2, &s2, S("box>!"));
    EXPECT_STR(buf_str(&s2.content), S("a <toolbox>!"));
    sent_free(&s, &sp);
    sent_free(&s2, &sp2);
}

TEST(split_holds_back_a_partial_utf8_character) {
    Splitter sp = {0};
    Sent s = {0};
    feed(&sp, &s, S("caf\xc3"));
    EXPECT_STR(buf_str(&s.content), S("caf"));
    feed(&sp, &s, S("\xa9 \xf0\x9f"));
    EXPECT_STR(buf_str(&s.content), S("caf\xc3\xa9"));
    feed(&sp, &s, S("\x98"));
    EXPECT_STR(buf_str(&s.content), S("caf\xc3\xa9"));
    feed(&sp, &s, S("\x80!"));
    EXPECT_STR(buf_str(&s.content), S("caf\xc3\xa9 \xf0\x9f\x98\x80!"));
    // a reply that ends inside a character sends its bytes at the final flush (the JSON
    // writer turns them into U+FFFD)
    feed(&sp, &s, S(" \xe2\x9c"));
    EXPECT_STR(buf_str(&s.content), S("caf\xc3\xa9 \xf0\x9f\x98\x80!"));
    finish(&sp, &s);
    EXPECT_STR(buf_str(&s.content), S("caf\xc3\xa9 \xf0\x9f\x98\x80! \xe2\x9c"));
    sent_free(&s, &sp);
}

TEST(split_holds_back_a_stop_string_prefix) {
    const Str stops[2] = {S("STOP"), S("\nUser:")};
    Splitter sp = {.stops = stops, .n_stops = 2};
    Sent s = {0};
    feed(&sp, &s, S("hello ST"));
    EXPECT_STR(buf_str(&s.content), S("hello"));
    EXPECT(split_cut_stop(&sp) == NULL);
    feed(&sp, &s, S("ART and\nUs"));
    EXPECT_STR(buf_str(&s.content), S("hello START and"));
    // the full stop string arrives: the text is cut where it begins, nothing of it was sent
    buf_adds(&sp.text, "er: hi");
    const Str *st = split_cut_stop(&sp);
    EXPECT(st == &stops[1]);
    EXPECT_STR(buf_str(&sp.text), S("hello START and"));
    finish(&sp, &s);
    EXPECT_STR(buf_str(&s.content), S("hello START and"));
    sent_free(&s, &sp);
}

// The stop string arrives split across tokens at every position: the streamed content is
// the text before it, and no byte of it goes out early.
TEST(split_stop_string_across_chunk_boundaries) {
    const Str stops[1] = {S("<|end|>")};
    Str text = S("one two<|end|>three");
    for (size_t i = 1; i < text.len; i++) {
        Splitter sp = {.stops = stops, .n_stops = 1};
        Sent s = {0};
        const Str *hit = NULL;
        for (size_t k = 0; k < text.len && !hit; k += i) {
            // as the server's decode loop: append the token, cut at a stop string, then poll
            buf_addstr(&sp.text, str_sub(text, k, MIN(k + i, text.len)));
            hit = split_cut_stop(&sp);
            feed(&sp, &s, S(""));
            EXPECT(str_find(buf_str(&s.content), S("<"), 0) < 0);
        }
        EXPECT(hit != NULL);
        finish(&sp, &s);
        EXPECT_STR(buf_str(&s.content), S("one two"));
        sent_free(&s, &sp);
    }
}

TEST(split_stable_prefix) {
    const Str stops[1] = {S("abcd")};
    EXPECT_EQ(split_stable(S("x abc"), S("</think>"), stops, 1), 1);
    EXPECT_EQ(split_stable(S("x ab"), S("</think>"), NULL, 0), 4);
    EXPECT_EQ(split_stable(S("x </"), S("</think>"), stops, 1), 1);
    EXPECT_EQ(split_stable(S("x \xe2\x9c"), S("</think>"), NULL, 0), 1);
    EXPECT_EQ(split_stable(S("x \xe2\x9c\x93"), S("</think>"), NULL, 0), 5);
}

// Stop strings that begin with whitespace (which the streamed content leaves out at its
// start): across every chunk boundary the stream sends exactly the non-streamed answer.
TEST(split_whitespace_leading_stop_strings) {
    const Str stops[2] = {S("\nObservation"), S("  END")};
    static const char *const texts[] = {"\nObservation: x", "Hi.\nObservation: x", "\n\nHi  ENDING", "  END", "a\nObs b"};
    static const char *const want[] = {"", "Hi.", "\n\nHi", "", "a\nObs b"};
    for (size_t t = 0; t < COUNT(texts); t++) {
        Str text = str(texts[t]);
        for (size_t i = 1; i <= text.len; i++) {
            Splitter sp = {.stops = stops, .n_stops = 2};
            Sent s = {0};
            for (size_t k = 0; k < text.len; k += i) {
                buf_addstr(&sp.text, str_sub(text, k, MIN(k + i, text.len)));
                if (split_cut_stop(&sp)) break;
                feed(&sp, &s, S(""));
            }
            finish(&sp, &s);
            // the non-streamed answer: the cut text, trimmed
            Str whole = str_trim(buf_str(&sp.text));
            EXPECT_STR(buf_str(&s.content), whole);
            Str w = str_trim(str(want[t]));
            EXPECT_STR(buf_str(&s.content), w);
            sent_free(&s, &sp);
        }
    }
}

// ---- Inkling 2 ----------------------------------------------------------------------------

static size_t arena_bytes(const Arena *a) { return arena_size(a); }

// A reply of blocks with markers cut at every byte: the streamed reasoning and content equal
// the whole-text parse, the calls come out once at the end.
TEST(split_inkling_streams_the_whole_parse) {
    Str text = S("<|message_model|>model<|content_thinking|>think \xc3\xa9 first<|end_message|><|message_model|>model"
                 "<|content_text|>The answer: 42 \xf0\x9f\x98\x80<|end_message|><|message_model|>bash<|content_invoke_tool_json|>"
                 "{\"name\":\"bash\",\"args\":{\"command\":\"ls <|end_message|>\"}}<|end_message|>");
    Arena a = {0};
    InkParsed whole = toolcall_inkling(&a, text, true);
    for (size_t i = 0; i <= text.len; i++) {
        Splitter sp = {.inkling = true, .arena = &a};
        Sent s = {0};
        // pieces of 1 to 7 bytes, the pattern shifted by i
        for (size_t k = 0, n = 0; k < text.len; k += n) {
            n = 1 + (k + i) % 7;
            feed(&sp, &s, str_sub(text, k, MIN(text.len, k + n)));
        }
        finish(&sp, &s);
        split_finish(&sp);
        EXPECT_STR(buf_str(&s.reasoning), str_trim(whole.reasoning));
        EXPECT_STR(buf_str(&s.content), str_trim(whole.content));
        EXPECT_EQ(sp.ink.n_calls, 1);
        EXPECT_STR(sp.ink.calls[0].arguments, whole.calls[0].arguments);
        buf_free(&s.reasoning);
        buf_free(&s.content);
        split_free(&sp);
    }
    arena_reset(&a);
}

// A 32K-token reply streamed token by token: the arena does not grow with it (the scan
// allocates per tool call only) and each poll looks at the new bytes.
TEST(split_inkling_long_reply_bounded_arena) {
    Arena a = {0};
    Splitter sp = {.inkling = true, .arena = &a};
    Str stop = S("STOP-NEVER");
    sp.stops = &stop;
    sp.n_stops = 1;
    Sent s = {0};
    feed(&sp, &s, S("<|message_model|>model<|content_thinking|>"));
    for (int i = 0; i < 16384; i++) feed(&sp, &s, S(" word"));
    feed(&sp, &s, S("<|end_message|><|message_model|>model<|content_text|>"));
    const size_t used = arena_bytes(&a);
    for (int i = 0; i < 16384; i++) {
        buf_addstr(&sp.text, S(" tok"));
        EXPECT(split_cut_stop(&sp) == NULL);
        SplitPoll d = split_poll(&sp, false);
        buf_addstr(&s.content, d.content);
    }
    EXPECT(arena_bytes(&a) == used);
    finish(&sp, &s);
    EXPECT_EQ(s.reasoning.len, 16384 * 5 - 1);
    EXPECT_EQ(s.content.len, 16384 * 4 - 1);
    sent_free(&s, &sp);
    split_free(&sp);
    arena_reset(&a);
}

// A stop string in the answer cuts it there; the same string in the reasoning does not.
TEST(split_inkling_stop_in_answer_only) {
    Arena a = {0};
    Splitter sp = {.inkling = true, .arena = &a};
    Str stop = S("END");
    sp.stops = &stop;
    sp.n_stops = 1;
    Sent s = {0};
    const char *pieces[] = {"<|message_model|>model<|content_thinking|>", "no END here", "<|end_message|>", "<|message_model|>model",
                            "<|content_text|>", "done E", "ND and more"};
    const Str *hit = NULL;
    for (size_t i = 0; i < COUNT(pieces) && !hit; i++) {
        buf_addstr(&sp.text, str(pieces[i]));
        hit = split_cut_stop(&sp);
        SplitPoll d = split_poll(&sp, false);
        buf_addstr(&s.reasoning, d.reasoning);
        buf_addstr(&s.content, d.content);
    }
    EXPECT(hit == &stop);
    finish(&sp, &s);
    EXPECT_STR(buf_str(&s.reasoning), S("no END here"));
    EXPECT_STR(buf_str(&s.content), S("done"));
    sent_free(&s, &sp);
    split_free(&sp);
    arena_reset(&a);
}

// DeepSeek-V4.1: the reasoning ends at </think>, or at a DSML calls block that opens first; the
// content stops at the calls block; nothing of a partial opener goes out early.
TEST(split_dsml_reply_across_chunk_boundaries) {
    static const char *const texts[] = {
        "Look at the file.</think>Reading it.\n\n<\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>\n<\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke name=\"read\">",
        "Look at the file.\n\n<\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>\n<\xef\xbd\x9c" "DSML\xef\xbd\x9c invoke name=\"read\">",
    };
    static const char *const content[] = {"Reading it.", ""};
    for (size_t c = 0; c < COUNT(texts); c++) {
        Str text = str(texts[c]);
        for (size_t i = 0; i <= text.len; i += 3)
            for (size_t j = i; j <= text.len; j += 5) {
                Splitter sp = {.thinking = true, .dsml = true};
                Sent s = {0};
                feed(&sp, &s, str_sub(text, 0, i));
                feed(&sp, &s, str_sub(text, i, j));
                feed(&sp, &s, str_sub(text, j, text.len));
                finish(&sp, &s);
                EXPECT_STR(buf_str(&s.reasoning), S("Look at the file."));
                EXPECT_STR(buf_str(&s.content), str(content[c]));
                EXPECT(str_find(split_answer(&sp), S("<\xef\xbd\x9c" "DSML\xef\xbd\x9c calls>"), 0) >= 0);
                sent_free(&s, &sp);
            }
    }
}
