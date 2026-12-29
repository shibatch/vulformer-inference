#include "execution/architectures/paged_transformer/gemma4/common/gemma4_mtp_assistant.hpp"

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace vulformer {

void propose_gemma4_mtp_cpu(const Gemma4MtpAssistant &assistant,
                            Gemma4MtpTargetEmbedding target,
                            Gemma4MtpDraftSeed seed,
                            Gemma4MtpTargetKvReaders readers,
                            std::span<std::int64_t> proposals,
                            Gemma4MtpProjectionExecutor *projections) {
  const Gemma4MtpDraftMember member{seed, readers, proposals};
  propose_gemma4_mtp_batch(assistant, target, {&member, 1}, projections);
}

void propose_gemma4_mtp_batch(
    const Gemma4MtpAssistant &assistant, Gemma4MtpTargetEmbedding target,
    std::span<const Gemma4MtpDraftMember> members,
    Gemma4MtpProjectionExecutor *projections) {
  if (members.empty())
    return;
  const auto hidden_width = assistant.target_hidden_width();
  const auto width = checked::try_narrow<std::int64_t>(hidden_width);
  const auto batch = checked::try_narrow<std::int64_t>(members.size());
  if (!width || !batch || target.weights.logical_k() != hidden_width ||
      target.weights.logical_n() != assistant.vocabulary_size() ||
      !target.decodable_tokens ||
      target.decodable_tokens > assistant.vocabulary_size())
    process_fatal_invariant("Gemma 4 MTP draft target input");
  if (projections && assistant.propose_resident(
          members, target.decodable_tokens, *projections))
    return;

  struct DraftState {
    std::int64_t token;
    std::vector<float> previous;
    std::vector<float> projected;
    std::vector<float> logits;
  };
  const bool device_selection = projections && !assistant.uses_ordered_embeddings();
  std::vector<DraftState> state;
  state.reserve(members.size());
  std::size_t maximum_depth = 0;
  for (const auto &member : members) {
    if (member.resident_target_tokens)
      *member.resident_target_tokens = {};
    const bool resident = member.seed.resident_hidden != nullptr;
    if (resident ? (!projections || !member.seed.hidden.empty())
                 : member.seed.hidden.size() != hidden_width)
      process_fatal_invariant("Gemma 4 MTP draft hidden state extent");
    auto &draft = state.emplace_back(DraftState{
        member.seed.token, std::vector<float>(hidden_width),
        std::vector<float>(hidden_width),
        std::vector<float>(device_selection ? 0 : assistant.vocabulary_size())});
    if (resident)
      projections->read_resident_seed(*member.seed.resident_hidden, draft.previous);
    else
      std::ranges::copy(member.seed.hidden, draft.previous.begin());
    maximum_depth = std::max(maximum_depth, member.proposals.size());
  }
  const auto maximum = TensorDesc::f32({batch.value(), width.value()});
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, maximum.byte_size);
  const auto *embedding = reinterpret_cast<const float *>(storage->host_ptr());
  CpuFloat32DensePrimitiveExecutor executor;
  std::vector<std::size_t> active;
  std::vector<std::int64_t> tokens;
  std::vector<Gemma4MtpDraftRow> rows;
  active.reserve(members.size());
  tokens.reserve(members.size());
  rows.reserve(members.size());
  std::vector<std::int64_t> candidates(device_selection ? members.size() : 0);
  for (std::size_t depth = 0; depth < maximum_depth; ++depth) {
    active.clear();
    tokens.clear();
    rows.clear();
    for (std::size_t index = 0; index < members.size(); ++index) {
      const auto &member = members[index];
      if (depth >= member.proposals.size())
        continue;
      auto &draft = state[index];
      const bool continues = depth + 1 < member.proposals.size();
      rows.push_back({{{embedding + active.size() * hidden_width, hidden_width},
                       draft.previous, member.seed.position},
                      member.readers, draft.logits,
                      continues ? std::span(draft.projected) : std::span<float>{}});
      active.push_back(index);
      tokens.push_back(draft.token);
    }
    auto desc = TensorDesc::f32({static_cast<std::int64_t>(rows.size()), width.value()});
    const auto extent = desc.byte_size;
    const auto result = ModelExecutionTensorBinding::output(
        TensorHandle(std::move(desc), storage, 0, extent));
    executor.execute(PreparedCpuFloat32EmbeddingLookup(
        tokens, target.weights, result, target.scale));
    const auto selected = device_selection
        ? std::span(candidates).first(rows.size()) : std::span<std::int64_t>{};
    assistant.forward_batch(rows, projections, selected, target.decodable_tokens);
    for (std::size_t row = 0; row < active.size(); ++row) {
      const auto index = active[row];
      auto &draft = state[index];
      if (device_selection) {
        draft.token = selected[row];
      } else {
        const auto eligible = std::span(draft.logits).first(target.decodable_tokens);
        if (!std::all_of(eligible.begin(), eligible.end(),
                         [](float value) { return std::isfinite(value); }))
          process_fatal_invariant("Gemma 4 MTP assistant has nonfinite logits");
        draft.token =
            std::max_element(eligible.begin(), eligible.end()) - eligible.begin();
      }
      members[index].proposals[depth] = draft.token;
      if (!rows[row].projected_hidden.empty())
        draft.previous.swap(draft.projected);
    }
  }
}

} // namespace vulformer
