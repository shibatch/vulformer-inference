#pragma once
#include "tokenizer/common/generic_tokenizer.hpp"
#include <string>

class KarpathyTokenizer : public GenericTokenizer {
public:
    KarpathyTokenizer(const std::string& path, int vocab_size);
    ~KarpathyTokenizer() override = default;
};
