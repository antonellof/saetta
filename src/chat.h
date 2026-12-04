// Chat prompt rendering: the official Qwen3.8-Flash-Next chat_template.jinja (HF 812d96e)
// and Inkling 2's written out in C for these templates, instead of a general Jinja engine (sushi ships
// one, src/template/). It reads an OpenAI chat request body; a development check compares
// it byte for byte with the template rendered by jinja2 the way transformers does it.
// Template kwargs come from `chat_template_kwargs` (enable_thinking, reasoning_effort,
// preserve_thinking) or a top-level `reasoning_effort`.
#ifndef SAETTA_CHAT_H
#define SAETTA_CHAT_H

#include "base.h"
#include "json.h"

// The chat templates written out here: Qwen3.8's (both Qwen models), Ornith-1.5's (the Qwen3.5
// template: the same tokens and XML tool calls, see render_q in src/chat.c; _PY the 122B's, with
// Python str() for scalar tool arguments) and Inkling 2's
// (HF thinkingmachines/Inkling-2-Mini b85c3cf; role and content special tokens, no
// generation prompt: the model writes its own <|message_model|>) and DeepSeek-V4.1's (the
// chat_template.jinja of ISTA-DASLab's GGUF pack: <｜User｜> / <｜Assistant｜> turns, <think> blocks,
// tool calls in DSML, render_dsv41 in src/chat.c) and Qwen4's (HF Qwen/Qwen4-35B-A3B
// tokenizer-compat/chat_template.jinja, the mlx-community pack's: "Reasoning effort is set to X."
// in a system turn of its own, tool results in tool turns, <think>...</think> without newlines,
// render_qwen4 in src/chat.c).
typedef enum { CHAT_QWEN, CHAT_INKLING, CHAT_QWEN35, CHAT_QWEN35_PY, CHAT_DSV41, CHAT_QWEN4 } ChatFormat;
// The Qwen family (Qwen3.8, Ornith-1.5's Qwen3.5 and Qwen4 templates): ChatML turns, <think> blocks
// and XML tool calls.
static inline bool chat_is_qwen(ChatFormat f) {
    return f == CHAT_QWEN || f == CHAT_QWEN35 || f == CHAT_QWEN35_PY || f == CHAT_QWEN4;
}
// How the generation prompt ends when the reply starts in its reasoning, and the text between a
// reply's reasoning and its answer, in the Qwen family's templates.
static inline const char *chat_qwen_think_open(ChatFormat f) { return f == CHAT_QWEN4 ? "<think>" : "<think>\n"; }
static inline const char *chat_qwen_think_close(ChatFormat f) { return f == CHAT_QWEN4 ? "</think>" : "\n</think>\n\n"; }

// Renders the prompt for req (an OpenAI chat completion request, parsed with
// parse_numbers false so numbers keep their spelling) with the generation prompt.
// *out lives in the arena. Errors: "NoMessages", "NoUserQuery", "SystemNotFirst",
// "BadRole", "BadContent", "VisionUnsupported", "BadReasoningEffort", "BadToolCall"
// (DeepSeek-V4.1 also "BadThinkingMode", "BadTool", "BadTask").
Err chat_render(Arena *a, const JValue *req, Str *out);
// Same in template f. Inkling also: "BadTool", and "VisionUnsupported" for image parts
// (the template has them; this engine reads no images).
Err chat_render_as(Arena *a, ChatFormat f, const JValue *req, Str *out);

// Python json.dumps(x, ensure_ascii=False): ", " and ": " separators, keys in order.
// Numbers are written as the request spelled them (parse with parse_numbers false).
void chat_to_json(Buf *o, const JValue *v);

// A quoted JSON string: \" \\ \n \r \t \b \f escaped, other controls as \u00xx
// (lowercase hex), everything else (DEL, non-ASCII) raw, except ill-formed UTF-8 (a reply
// cut inside a character, stray bytes): each maximal ill-formed subpart becomes U+FFFD, so
// the output is always valid UTF-8. Used for every JSON string the server writes.
void chat_json_string(Buf *o, Str s);

#endif
