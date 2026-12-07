// Tests of the presence and frequency penalties (src/penalty.h).
#include "../penalty.h"
#include "../test.h"

TEST(penalty_off_reads_the_row_unchanged) {
    Arena a = {0};
    EXPECT(penalty_new(&a, 8, 0, 0) == NULL);
    float row[3] = {1, 2, 3};
    EXPECT(penalty_row(NULL, row) == row);
    penalty_note(NULL, 1); // no effect, no crash
    arena_reset(&a);
}

TEST(penalty_lowers_written_tokens_only) {
    Arena a = {0};
    Penalty *p = penalty_new(&a, 6, 1.5f, 0.25f);
    float row[6] = {5, 4, 3, 2, 1, 0};
    penalty_note(p, 0);
    penalty_note(p, 0);
    penalty_note(p, 0);
    penalty_note(p, 4);
    penalty_note(p, 99); // outside the vocabulary: ignored
    const float *r = penalty_row(p, row);
    EXPECT(r[0] == 5 - 1.5f - 0.75f);
    EXPECT(r[4] == 1 - 1.5f - 0.25f);
    EXPECT(r[1] == 4 && r[2] == 3 && r[3] == 2 && r[5] == 0);
    EXPECT(row[0] == 5); // the model's row is not written
    EXPECT_EQ(p->n_ids, (size_t)2);
    arena_reset(&a);
}
