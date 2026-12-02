// Conversation state on the SSD: what a resumed conversation needs to continue without
// reading its history again (the KV cache rows, the recurrent state, the token ids), kept in
// ~/.saetta/state/<pack identity>/<state shape>/ by Saetta Code and read back when a new
// process gets a prompt that extends a saved state. libc only: the model describes its buffers
// (StLayout) and the server decides when to save and load.
//
// The shape (the caller's hash of the engine build, the state format and the buffers' shapes)
// names the folder, so states and chunks of another build or layout never share a file with
// this one's; every file also carries it and is checked before it is read or reused.
//
// Files (every number little endian, every section at a multiple of ST_PAGE; folders 0700,
// files 0600):
//   chunks/<32 hex>.kv  rows [c * ST_CHUNK, (c + 1) * ST_CHUNK) of every plane of every region,
//                       named by its key: the sha256 of the lineage that wrote it (one
//                       computation) and the token ids before its end. A state lists the key of
//                       each chunk it uses: a conversation restored from a state reads that
//                       state's chunks below the restore point by their keys and writes every
//                       chunk past it under a lineage of its own, so a state never mixes rows
//                       computed elsewhere with its own rows and snapshot
//   states/<32 hex>.st  one state, named by the sha256 of its lineage and its n ids: a header
//                       page, the ids, the chunk keys it uses, the tail (rows past its last full
//                       chunk, in the chunk layout) and up to ST_MAX_SNAP recurrent snapshots (the
//                       restore point at n, then the conversation's last checkpoint before it, so a
//                       prompt that leaves the state between the two restarts there), with the
//                       caller's metadata (lineage, each snapshot's scalars, an opaque blob)
// Every section carries CRC32C values (four per slice, computed in parallel), checked at every
// load; the header pages carry their own. A file is written under a temporary name (O_EXCL,
// O_NOFOLLOW), synced (F_FULLFSYNC) and renamed, so a crash leaves either the old state or the
// new one; temporary files of dead processes are removed when the store opens. Writes and
// reads bypass the page cache (F_NOCACHE): a buffered 2-4 GB write would push the mapped
// weights out of memory.
//
// Eviction (after each save and when the store opens, under the tree's flock root/.lock, which
// writes take too): across the whole tree (every pack's and shape's store), files unused for
// ST_MAX_AGE_S go; over ST_MAX_BYTES in all, this pack's other shapes go first (older engine
// builds, oldest first), then the oldest of the other packs' files and this store's states, each
// state with the chunks no remaining state uses. A load
// holds a shared flock on its state file, so no process removes it (or its chunks) meanwhile; a
// state that cannot be read in a scan keeps every chunk that round. A state under ST_MIN_TOKENS
// tokens is not written.
#ifndef SAETTA_STATE_STORE_H
#define SAETTA_STATE_STORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "base.h"

#define ST_PAGE ((size_t)16384)
#define ST_CHUNK ((size_t)4096)
#define ST_MIN_TOKENS ((size_t)4096)
#define ST_MAX_BYTES ((uint64_t)20 << 30)
#define ST_MAX_AGE_S ((int64_t)7 * 24 * 3600)
#define ST_MAX_REGIONS 4
// recurrent buffers and the few rows the model reads at n beyond the rows below it
#define ST_MAX_REC 8
// slices of a chunk: one per plane of every region
#define ST_MAX_SLICES 128
#define ST_EXTRA_MAX 1024
// recurrent snapshots in a state: at n, and the last checkpoint before n
#define ST_MAX_SNAP 2
// The file format's version (bump when a header or a section changes).
#define ST_FORMAT 4u

// A buffer of per-token rows in planes: plane p's row r at base + p * plane_stride + r * row_bytes.
// per_row tokens make one row (1 for KV and indexer keys; BLOCK for pooled block keys, of which
// only full blocks are written, so a state at n keeps n / per_row rows).
typedef struct {
    uint8_t *base;
    size_t planes, plane_stride, row_bytes, per_row;
} StRegion;

// What a conversation's state is made of: its row buffers (at their current capacity) and the
// buffers of the restore point's recurrent state at n (rec), and of the second snapshot's (xrec,
// the same sizes; with StMeta.nsnap 2).
typedef struct {
    size_t nreg, nrec;
    StRegion reg[ST_MAX_REGIONS];
    uint8_t *rec[ST_MAX_REC];
    uint8_t *xrec[ST_MAX_REC];
    size_t rec_bytes[ST_MAX_REC];
} StLayout;

// A snapshot's position and scalars (Ckpt.prev, Ckpt.since_eos, and Ckpt.next when has_next: the
// token after pos, which its MTP rows pair; the snapshot at n is used only when the prompt has it
// at n); loaded: set by state_store_load for the snapshots it read (the ones the prompt extends).
typedef struct {
    uint64_t pos;
    uint32_t prev[2];
    uint64_t since_eos;
    bool loaded;
    bool has_next;
    uint32_t next;
} StSnap;

// What a state carries besides rows and recurrent buffers: the lineage that writes its new chunks
// (the conversation's own: picked at its first save, never a restored state's), its snapshots
// (snap[0] at n, snap[1], when nsnap is 2, before it), and an opaque blob (the engine's speculation
// controller).
typedef struct {
    uint8_t lineage[16];
    size_t nsnap;
    StSnap snap[ST_MAX_SNAP];
    size_t extra_len;
    uint8_t extra[ST_EXTRA_MAX];
} StMeta;

typedef struct StateStore StateStore;

// CRC32C (Castagnoli, reflected 0x82F63B78) with the ARM CRC instructions: crc32c(0, p, n) is
// the checksum of p[0..n); crc32c(c, q, m) continues c over q.
uint32_t crc32c(uint32_t crc, const void *p, size_t n);
// The checksums of the four parts of p[0..n) (each of (n / 4) & ~7 bytes, the last one also
// the rest), as four independent chains in one pass.
void crc32c_quad(const void *p, size_t n, uint32_t out[4]);

// The store in root/<16 hex of ident>/<16 hex of shape>/ (created when missing, 0700). ident:
// the pack's identity; shape: the identity of the engine build, the state format and the
// buffers' shapes. Errors: "StateDirFailed", "StateWriterFailed" (no writer thread).
Err state_store_open(const char *root, const uint8_t ident[32], const uint8_t shape[32], StateStore **out);
// Waits for the writer, then frees the store.
void state_store_close(StateStore *st);
// The store's folder.
const char *state_store_dir(const StateStore *st);

// Saves the state of a conversation at n tokens (ids[0..n)) with meta (snap[0] is the snapshot at
// n, its pos taken as n, nsnap 0 as 1; a second snapshot, at 0 < snap[1].pos < n, has its buffers
// in lay.xrec). Chunks c < ninh are the
// ones it was restored from, named by inh[c] (rows identical to theirs: reused when present,
// else written under that key); the others are keyed by meta->lineage. The recurrent snapshot
// (lay.rec), the ids and meta are copied now, the rows below n are read later by the writer
// thread from lay.reg, which must not change below n until the write ends (state_store_fence).
// hold[0..nhold) are released by release(hold[i]) on the writer when it is done (the caller
// retains the row buffers, so they outlive a reallocation). Waits for a previous write first.
// Returns false when nothing is written (n under ST_MIN_TOKENS, disk short, this state is
// already there and sound); release is then called at once.
bool state_store_save(StateStore *st, const StLayout *lay, const uint32_t *ids, size_t n, const StMeta *meta,
                      const uint8_t (*inh)[32], size_t ninh, void *const *hold, size_t nhold, void (*release)(void *));
// Before rows from position from on of the buffer at base are rewritten: waits for a write
// that reads that buffer below its n past from.
void state_store_fence(StateStore *st, const void *base, size_t from);
// Waits for the writer.
void state_store_wait(StateStore *st);

// The saved state with the longest snapshot the prompt extends: a snapshot at pos with ids[0..pos)
// a prefix of prompt[0..np) (ids[0..pos] for the second snapshot), more than min_n and fewer than
// np tokens. Returns that pos (0 if
// none), the state's name in name (33 bytes).
// pos (may be NULL) gets the position of each of its snapshots the prompt extends, 0 for the others.
size_t state_store_find(StateStore *st, const uint32_t *prompt, size_t np, size_t min_n, char name[33],
                        size_t pos[ST_MAX_SNAP]);
// Reads state name into lay (its regions with room for its n tokens) and *meta, with 4 threads,
// checking every header, size and CRC and that the prompt extends at least one of its snapshots
// (its ids[0..pos) are prompt[0..pos), pos < np; for the second snapshot ids[pos] too, which its
// MTP rows pair): the snapshots the prompt extends (snapshot 0 into lay.rec, snapshot 1 into
// lay.xrec; meta->snap[i].loaded) and the rows: every row of the state with snapshot 0, else only
// the chunks up to snapshot 1 (lay's capacity checked against the rows read).
// *n gets the longest loaded snapshot's position (rows read past it are not the prompt's);
// *bytes the bytes read, *keys (malloc'd, the caller frees it) the state's chunks' keys, *nkeys
// their count (its n / ST_CHUNK). *touched: whether lay's buffers were written (a failure before the
// reads leaves them as they were). A state that fails a check is deleted, and so is a chunk
// that fails one. Errors: "StateMissing", "StateCorrupt", "StateMismatch", "StateTooLarge".
Err state_store_load(StateStore *st, const char *name, const uint32_t *prompt, size_t np, const StLayout *lay, size_t *n,
                     StMeta *meta, uint8_t (**keys)[32], size_t *nkeys, uint64_t *bytes, bool *touched);

// `saetta state`: the tree under root (every pack's stores), per pack folder (its 16 hex, as
// state_store_open names it from the pack's identity): the bytes of its states and chunks, its
// states and when one was last used (a state's mtime, 0 for none). Returns the count; *out malloc'd.
typedef struct {
    char ident[17];
    uint64_t bytes;
    size_t states;
    int64_t newest;
} StPackUse;
size_t state_store_tree(const char *root, StPackUse **out);
// Removes every state and chunk under root, or only under the pack folder ident (16 hex) when it is
// not NULL, under the tree's lock (a running engine's write in progress ends first; its later saves
// write afresh); the folders stay. *bytes, *states: what was removed.
void state_store_clear(const char *root, const char *ident, uint64_t *bytes, size_t *states);

// For tests: the store's total bytes on disk and its states' count (after a scan).
void state_store_usage(StateStore *st, uint64_t *bytes, size_t *states);
// Eviction with explicit limits (the defaults are ST_MAX_BYTES, ST_MAX_AGE_S), now in seconds.
void state_store_gc(StateStore *st, uint64_t max_bytes, int64_t max_age_s, int64_t now);

#endif
