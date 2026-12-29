#include "execution/architectures/vision/siglip_vision_program.hpp"

#include "execution/architectures/vision/siglip_vision_cpu.hpp"

#include <optional>
#include <utility>
#include <vector>

namespace vulformer {

ModelExecutionTask make_siglip_vision_stage_task(
    std::shared_ptr<const PreparedSiglipVisionStage> stage) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  auto result = co_await unit.execute<OperationKind::SiglipVisionStage>(
      SiglipVisionStageRequest{stage});
  co_return unit.finish(std::move(result.output));
}

std::unique_ptr<PreparedArchitectureSemanticProgram>
prepare_siglip_vision_program(const SiglipVisionPackage &model,
                              ModelExecutionRequestId request,
                              TensorHandle pixels) {
  ModelExecutionUnitSequence sequence(request, model.blocks.size());
  std::vector<PreparedArchitectureSemanticUnit> units;
  units.reserve(sequence.unit_count());

  auto patches =
      PreparedSiglipVisionStage::patches(model, request, std::move(pixels));
  units.emplace_back(
      ModelExecutionUnitTensorBindings{sequence.unit_at(0).identity(),
                                       std::nullopt, patches->output()},
      patches, make_siglip_vision_stage_task);
  auto previous = patches->output().tensor();

  const SiglipVisionBlockWorkspace scratch(model.geometry);
  for (std::size_t index = 0; index < model.blocks.size(); ++index) {
    auto block = PreparedSiglipVisionStage::block(model, request, index,
                                                  previous, scratch);
    units.emplace_back(
        ModelExecutionUnitTensorBindings{
            sequence.unit_at(index + 1).identity(),
            ModelExecutionTensorBinding::input(previous), block->output()},
        block, make_siglip_vision_stage_task);
    previous = block->output().tensor();
  }

  auto final = PreparedSiglipVisionStage::final_norm(model, request, previous);
  units.emplace_back(
      ModelExecutionUnitTensorBindings{
          sequence.unit_at(sequence.unit_count() - 1).identity(),
          ModelExecutionTensorBinding::input(previous), final->output()},
      final, make_siglip_vision_stage_task);

  return std::make_unique<PreparedArchitectureSemanticProgram>(
      sequence, std::move(units));
}

} // namespace vulformer
