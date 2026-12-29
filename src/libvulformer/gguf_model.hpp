#pragma once

#include "format/gguf/gguf_document.hpp"

// Compatibility spelling for callers that predate the canonical GGUF format
// module. Remove this alias after all architecture/tokenizer callers name the
// format owner directly; it intentionally carries no parser or geometry.
using GGUFModel = vulformer::gguf::Document;
