#pragma once

#include "inference_cli_application.hpp"
#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace vulformer {

// Compare at reference IDs. Close scores may reorder the model's own top three.
inline int verify_teacher_fixture(InferenceCliOptions options,
                                  const std::string &path, float tolerance) {
  std::ifstream stream(path);
  if (!stream)
    throw std::runtime_error("cannot open logit fixture " + path);
  const auto fixture = nlohmann::json::parse(stream);
  const auto &tokens = fixture.at("tokens");
  const auto &rows = fixture.at("top3");
  if (!tokens.is_array() || tokens.empty() || !rows.is_array() || rows.empty())
    throw std::runtime_error("expected nonempty tokens and top3 arrays");

  const auto token_id = [](const nlohmann::json &value) {
    if (!value.is_number_integer() || value < 0 ||
        value.get<std::uint64_t>() > std::numeric_limits<vulformer_token>::max())
      throw std::runtime_error("invalid fixture token ID");
    return value.get<vulformer_token>();
  };
  InferenceCliJsonlRequest request;
  request.id = "verify";
  request.max_tokens = rows.size();
  request.temperature = 0;
  for (const auto &id : tokens)
    request.tokens.push_back(token_id(id));
  struct Entry {
    vulformer_token id;
    double score;
  };
  std::vector<std::array<Entry, 3>> reference;
  for (const auto &row : rows) {
    if (!row.is_array() || row.size() != 3)
      throw std::runtime_error("expected three entries per fixture step");
    auto &entries = reference.emplace_back();
    for (std::size_t rank = 0; rank < entries.size(); ++rank) {
      const auto &pair = row[rank];
      if (!pair.is_array() || pair.size() != 2 || !pair[1].is_number())
        throw std::runtime_error("expected [token ID, logit]");
      auto &entry = entries[rank];
      entry = {token_id(pair[0]), pair[1].get<double>()};
      if (!std::isfinite(entry.score) ||
          (rank && entries[rank - 1].score < entry.score))
        throw std::runtime_error("expected finite logits in descending order");
      for (std::size_t j = 0; j < rank; ++j)
        if (entries[j].id == entry.id)
          throw std::runtime_error("duplicate fixture token ID");
    }
    request.teacher_tokens.push_back(entries.front().id);
  }

  std::size_t step = 0, worst_step = 0;
  vulformer_token worst_id = 0;
  double maximum = 0;
  const auto first_position = request.tokens.size() - 1;
  options.check_logits = [&](const vulformer_event_info &event) {
    if (!event.logits || step >= reference.size() ||
        event.generation_step != step ||
        event.logit_position != first_position + step ||
        event.selected_token != reference[step].front().id)
      throw std::runtime_error("unexpected teacher-forced logit event");
    for (const auto &[id, score] : reference[step]) {
      if (static_cast<std::size_t>(id) >= event.logit_count ||
          !std::isfinite(event.logits[id]))
        throw std::runtime_error("invalid token or nonfinite logit");
      const double difference = std::abs(event.logits[id] - score);
      if (difference > maximum || (step == 0 && id == reference[0][0].id)) {
        maximum = difference;
        worst_id = id;
        worst_step = step;
      }
    }
    ++step;
  };
  const auto result = run_production_inference_cli_jsonl(options, {request});
  if (result.exit_code || step != reference.size())
    throw std::runtime_error("teacher forcing failed after " +
                             std::to_string(step) + " steps: " + result.error);
  std::cout << nlohmann::json{{"steps", step}, {"max_abs_error", maximum},
                              {"worst_step", worst_step}, {"token_id", worst_id},
                              {"tolerance", tolerance}, {"passed", maximum <= tolerance}}
                   .dump() << '\n';
  return maximum <= tolerance ? 0 : 1;
}

} // namespace vulformer
