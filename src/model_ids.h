// The served id and display name of the model a pack folder holds (src/model_api.c), for code
// that does not include model.h (src/launch.c, which has its own Session type).
#ifndef SAETTA_MODEL_IDS_H
#define SAETTA_MODEL_IDS_H

#include "base.h"

// *id and *name of dir's model (config.json model_type and hidden_size); false when unknown.
bool model_ids_dir(Arena *a, const char *dir, const char **id, const char **name);

#endif
