#pragma once

#ifdef VULFORMER_DEVELOPMENT_RUNTIME_HOOKS_HEADER
#include VULFORMER_DEVELOPMENT_RUNTIME_HOOKS_HEADER
#define VULFORMER_DEVELOPMENT_RESULT(hook, ordinary, ...) \
  ::vulformer::development::hook(__VA_ARGS__)
#else
#define VULFORMER_DEVELOPMENT_RESULT(hook, ordinary, ...) (ordinary)
#endif
