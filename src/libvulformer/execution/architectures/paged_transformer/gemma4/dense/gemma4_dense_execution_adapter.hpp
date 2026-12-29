#pragma once

#include <memory>

namespace vulformer {

class DenseTransformerExecutionModel;
class Gemma4DenseModelPackage;
struct TransformerExecutionConfig;

// Capacity queries consume the same resolved geometry without creating weight
// views or provider resources.
TransformerExecutionConfig common_gemma4_dense_execution_config(
    const Gemma4DenseModelPackage &package);

// Resolve family source policy once, without choosing a physical provider or
// constructing its resources. The model retains the original package storage.
std::shared_ptr<const DenseTransformerExecutionModel>
adapt_gemma4_dense_for_common_execution(
    std::shared_ptr<const Gemma4DenseModelPackage> package);

} // namespace vulformer
