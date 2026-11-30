#include <stdlib.h>

#include "../test.h"
#include "../tokenizer.h"

TEST(pre_tokenizer_splits_like_the_qwen_regex) {
    static const struct {
        const char *in;
        const char *out[10];
    } cases[] = {
        {"Hello world", {"Hello", " world"}},
        {"x  = 100;\n\n  y", {"x", " ", " =", " ", "1", "0", "0", ";\n\n", " ", " y"}},
        {"don't", {"don", "'t"}},
        {"a\n  \n b", {"a", "\n  \n", " b"}},
        {"end   ", {"end", "   "}},
    };
    for (size_t c = 0; c < COUNT(cases); c++) {
        Str in = str(cases[c].in);
        size_t want = 0;
        while (want < 10 && cases[c].out[want]) want++;
        size_t got = 0, p = 0;
        while (p < in.len) {
            size_t e = tokenizer_next_piece(in, p);
            EXPECT(got < want);
            EXPECT_STR(str_sub(in, p, e), str(cases[c].out[got]));
            got++;
            p = e;
        }
        EXPECT_EQ(got, want);
    }
}

// Pieces as the tokenizers library (0.22.1) splits them with Inkling 2's o200k regex.
TEST(pre_tokenizer_splits_like_the_o200k_regex) {
    static const struct {
        const char *in;
        const char *out[10];
    } cases[] = {
        {"HTTPServer abcDEF", {"HTTPServer", " abc", "DEF"}},
        {"DON'T don'ſ I'M", {"DON'T", " don'ſ", " I'M"}},
        {"\xca\xb0" "ABC A\xca\xb0" "B", {"\xca\xb0", "ABC", " A\xca\xb0", "B"}}, // U+02B0 (Lm)
        {"x\xcc\x81yz \xcc\x81" "abc", {"x\xcc\x81yz", " \xcc\x81" "abc"}},     // U+0301 (M)
        {"12345", {"123", "45"}},
        {"a//\n/\nb", {"a", "//\n/\n", "b"}},
        {"\tfoo  foo", {"\tfoo", " ", " foo"}},
        {"x'K\n\n  y", {"x", "'K", "\n\n", " ", " y"}},
        {"end   ", {"end", "   "}},
    };
    for (size_t c = 0; c < COUNT(cases); c++) {
        Str in = str(cases[c].in);
        size_t want = 0;
        while (want < 10 && cases[c].out[want]) want++;
        size_t got = 0, p = 0;
        while (p < in.len) {
            size_t e = tokenizer_next_piece_o200k(in, p);
            EXPECT(got < want);
            EXPECT_STR(str_sub(in, p, e), str(cases[c].out[got]));
            got++;
            p = e;
        }
        EXPECT_EQ(got, want);
    }
}

// Pieces as the tokenizers library (0.22.1) splits them with DeepSeek-V4.1's three Split steps
// (vendor/deepseek-v41-1017 tokenizer.json in saetta_private).
TEST(pre_tokenizer_splits_like_deepseek) {
    static const struct {
        const char *in;
        const char *out[12];
    } cases[] = {
        {"x  = 1234567;\n\n  y", {"x", " ", " =", " ", "123", "456", "7", ";\n\n", " ", " y"}},
        {"foo.bar(baz)->qux", {"foo", ".bar", "(baz", ")->", "qux"}},
        {"  hello\tworld  ", {" ", " hello", "\tworld", "  "}},
        {"\xe4\xb8\xad\xe6\x96\x87" "abc" "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x83\xbb\xe3\x82\xab\xe3\x83\x8a",
         {"\xe4\xb8\xad\xe6\x96\x87", "abc", "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e", "\xe3\x83\xbb", "\xe3\x82\xab\xe3\x83\x8a"}},
        {"a\x01\x02" "b c", {"a", "\x01", "\x02" "b", " c"}},
        {"e\xcc\x81 \xcc\x81x", {"e\xcc\x81", " \xcc\x81x"}},
        {"end   ", {"end", "   "}},
        {"don't .append", {"don", "'t", " .", "append"}},
        {"a\n  \n b", {"a", "\n  \n", " b"}},
    };
    for (size_t c = 0; c < COUNT(cases); c++) {
        Str in = str(cases[c].in);
        size_t want = 0;
        while (want < 12 && cases[c].out[want]) want++;
        size_t got = 0, p = 0;
        while (p < in.len) {
            size_t e = tokenizer_next_piece_deepseek(in, p);
            EXPECT(got < want);
            EXPECT_STR(str_sub(in, p, e), str(cases[c].out[got]));
            got++;
            p = e;
        }
        EXPECT_EQ(got, want);
    }
}

// An added token is matched wherever it starts, not only at '<' (DeepSeek's "｜DSML｜").
TEST(tokenizer_matches_added_tokens_at_any_byte) {
    Arena a = {0};
    static const char js[] =
        "{\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":"
        "\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{L}\\\\p{M}]+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{M}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"}},"
        "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false}]},\"normalizer\":null,"
        "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1,\"<\":2,\"\xc4\xa0\":3},\"merges\":[]},"
        "\"added_tokens\":[{\"id\":4,\"content\":\"\xef\xbd\x9c" "DSML\xef\xbd\x9c\"},{\"id\":5,\"content\":\"<x>\"}]}";
    Tokenizer t;
    EXPECT(tokenizer_from_json(&a, str(js), &t) == OK);
    VecU32 ids = {0};
    EXPECT(tokenizer_encode(&t, S("a<\xef\xbd\x9c" "DSML\xef\xbd\x9c b<x>"), &ids) == OK);
    static const uint32_t want[] = {0, 2, 4, 3, 1, 5};
    EXPECT_EQ(ids.len, COUNT(want));
    for (size_t i = 0; i < ids.len && i < COUNT(want); i++) EXPECT_EQ(ids.ptr[i], want[i]);
    vec_free(&ids);
    arena_reset(&a);
}
