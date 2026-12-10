// Saetta Code OpenAI client internals (code_oai.c), exposed for src/test/code_oai.c: the SSE
// stream parser without a socket, pi's JSON.parse, and the seam for the system prompt text.
// Adapted from pi (MIT, Copyright (c) 2025 Mario Zechner; github.com/earendil-works/pi at
// v1.5.2, b4afddd: packages/ai api/openai-completions.ts, utils/streaming-json.ts,
// utils/json-parse.ts).
#ifndef SAETTA_CODE_OAI_H
#define SAETTA_CODE_OAI_H

#include "code.h"

// The prompt text of the system message; code_system_text unless a test replaces it.
extern Str (*code_oai_system_text)(Arena *a, const JValue *system);

// One streamed answer. The partial message and the events handed to the sink live in the
// arena; an event and its partial are valid during the callback only (the partial keeps
// changing). Events go out as pi's consumer would see them: the first event of a network
// read at once, the others of that read once it has been parsed (pi's agent loop copies the
// partial when it gets to an event, after the stream has run ahead).
typedef struct CodeOaiStream CodeOaiStream;
CodeOaiStream *code_oai_stream_new(Arena *a, const CodeModel *m, const CodeEnv *env, const CodeSink *sink);
// The response headers arrived with a 2xx status: pi's "start" event.
void code_oai_stream_start(CodeOaiStream *s);
// One read of the response body. Returns false once the stream has failed (stop reading).
bool code_oai_stream_feed(CodeOaiStream *s, const void *p, size_t n);
// The body ended (error NULL) or the request failed with error, pi's errorMessage for it.
// Returns the final assistant message, after the "done" or "error" event.
JValue *code_oai_stream_end(CodeOaiStream *s, const char *error);

// The errorMessage pi records for an HTTP error status with this response body.
char *code_oai_http_error(Arena *a, int status, Str body);

// JSON.parse as V8 does it: duplicate keys (the last wins, in the first one's place), integer
// keys first, numbers as JavaScript formats them (J_NUMBER_STRING). On a syntax error returns
// NULL and sets *err to V8's message.
JValue *code_oai_js_parse(Arena *a, Str text, char **err);
// JSON.stringify of a tree from code_oai_js_parse or json_parse.
void code_oai_js_write(Buf *out, const JValue *v);

// The repetition guard's signature of an assistant message (src/code_main.c, code_main's turn
// loop): the tool calls' name and arguments in order, or the text, as one string into out. Two
// messages with the same signature emitted the same thing. Tested in src/test/code_main.c.
void turn_signature(const JValue *msg, Buf *out);
// One turn of the guard: *store holds the last differing signature, *count how many turns in a row
// repeated it; true when *count reaches limit (0: never).
bool turn_repeat_step(Buf *store, int *count, const JValue *msg, int limit);
// SAETTA_REPEAT_LIMIT: unset 2, 0 off (the guard and the repeated-call note).
int code_repeat_limit(void);
// Whether the toolCall block call repeats, same name and arguments, a call of an assistant message
// in conv[0 .. at) after the last user message (with result: one whose result had the same text);
// and the note such a call's result gets.
bool code_call_repeats(const JValue *conv, size_t at, const JValue *call, const JValue *result);
void code_repeat_note(Arena *a, JValue *result);
// Whether per-turn effort (SAETTA_EFFORT) is on by default for the served model id.
bool code_effort_default(const char *model_id);

// pi's StreamingJsonParser for tool-call arguments, fed one delta at a time; the value is the
// partial arguments object ({} until there is one), valid until the next feed.
typedef struct CodeArgsParser CodeArgsParser;
CodeArgsParser *code_args_parser_new(void);
void code_args_parser_feed(CodeArgsParser *p, Str text);
const JValue *code_args_parser_value(CodeArgsParser *p);
void code_args_parser_free(CodeArgsParser *p);

#endif
