#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

class Tokenizer;

namespace vulformer {

struct TransformerExecutionConfig;
class TransformerWeightParameter;
class TensorHandle;
struct RequestPagedKvCommittedHostView;

// The official fixed draft depth plus the target's pending input token.
inline constexpr std::size_t kGemma4MtpVerificationRows = 7;

// Coordinator-owned draft preference for one request using device projections.
class Gemma4MtpDraftDepth {
public:
  struct Decision {
    std::size_t previous_tokens;
    double mean_accepted_tokens;
  };

  std::size_t preferred_tokens() const noexcept { return preferred_tokens_; }
  std::optional<Decision> last_decision() const noexcept { return last_decision_; }
  void observe(std::size_t generated_tokens, std::size_t accepted_tokens,
               std::size_t maximum_tokens) noexcept;

private:
  static constexpr std::size_t window_tokens = 8;
  struct Verification {
    std::size_t end_token = 0;
    std::size_t accepted_tokens = 0;
  };
  std::array<Verification, window_tokens> recent_{};
  std::size_t first_verified_token_ = 0;
  std::size_t preferred_tokens_ = 3;
  std::optional<Decision> last_decision_;
};

struct Gemma4MtpSharedLayers {
  std::size_t sliding;
  std::size_t full;
};

struct Gemma4MtpAttentionGeometry {
  std::size_t heads;
  std::size_t width;
};

// Borrowed from a settled target prefix. Storage order is token, head,
// coordinate. The caller keeps the prefix and its read leases alive.
struct Gemma4MtpKvView {
  std::size_t first_position;
  std::span<const float> keys;
  std::span<const float> values;
};

struct Gemma4MtpAssistantInput {
  std::span<const float> target_token_embedding;
  std::span<const float> previous_hidden;
  std::size_t position;
  std::size_t committed_tokens;
  Gemma4MtpKvView sliding;
  Gemma4MtpKvView full;
};

// The target execution owner binds each shared layer before assistant
// execution. A provider reads the settled prefix in its resident domain.
class Gemma4MtpAttentionReader {
public:
  virtual ~Gemma4MtpAttentionReader() = default;
  virtual void attend(std::span<const float> query,
                      std::span<float> context) = 0;
};

struct Gemma4MtpTargetKvReaders {
  Gemma4MtpAttentionReader &sliding;
  Gemma4MtpAttentionReader &full;
};

struct Gemma4MtpMatrix {
  std::span<const float> values;
  std::size_t rows;
  std::size_t columns;
};

struct Gemma4MtpFeedForward {
  std::span<const float> gate;
  std::span<const float> up;
  std::span<const float> down;
  std::size_t hidden_width;
};

struct Gemma4MtpAttentionProjection {
  std::span<const float> query;
  std::span<const float> query_norm;
  std::span<const float> inverse_frequencies;
  std::span<const float> output;
  std::size_t query_heads;
  float epsilon;
  bool sliding;
};

struct Gemma4MtpDraftRow;
struct Gemma4MtpDraftMember;

struct Gemma4MtpLayerWeights {
  Gemma4MtpAttentionProjection attention;
  Gemma4MtpFeedForward feed_forward;
  std::span<const float> input_norm;
  std::span<const float> post_attention_norm;
  std::span<const float> ffn_norm;
  std::span<const float> post_ffn_norm;
  float output_scale;
};

struct Gemma4MtpDeviceForward {
  std::span<const float> pre_projection;
  std::span<const Gemma4MtpLayerWeights> layers;
  std::span<const float> output_norm;
  std::span<const float> vocabulary;
  std::span<const float> recurrence;
  float epsilon;
};

// Retained matrix storage and scratch are prepared before serving. The draft
// recurrence independently binds attention to each active target KV owner.
class Gemma4MtpProjectionExecutor {
public:
  virtual ~Gemma4MtpProjectionExecutor() = default;
  virtual bool propose_resident(const Gemma4MtpDeviceForward &weights,
                                std::span<const Gemma4MtpDraftMember> members,
                                std::size_t eligible_tokens) = 0;
  virtual void read_resident_seed(const TensorHandle &seed,
                                  std::span<float> hidden) = 0;
  virtual bool forward_resident(const Gemma4MtpDeviceForward &weights,
                                std::span<const float> input,
                                std::span<const Gemma4MtpDraftRow> members,
                                std::size_t eligible_tokens,
                                std::span<std::int64_t> tokens,
                                std::span<float> next_hidden) = 0;
  virtual void multiply(std::span<const float> weight,
                        std::span<const float> input,
                        std::span<float> output,
                        std::size_t rows = 1) = 0;
  virtual void feed_forward(const Gemma4MtpFeedForward &weights,
                            std::span<const float> input,
                            std::span<float> output,
                            std::size_t rows = 1) = 0;
  // Colocated committed KV can feed the output projection without exporting
  // attention activations. A CPU or remote-device owner uses its own reader.
  virtual bool project_resident_attention(
      const Gemma4MtpAttentionProjection &weights,
      std::span<const float> normalized, std::span<const Gemma4MtpDraftRow> rows,
      std::span<float> output) = 0;
  // The recurrent projection is needed only if another proposal will read it.
  virtual void finish_draft(std::span<const float> vocabulary,
                            std::span<const float> recurrence,
                            std::span<const float> input,
                            std::size_t eligible_tokens,
                            std::span<std::int64_t> tokens,
                            std::span<float> next_hidden) = 0;
};

struct Gemma4MtpDraftInput {
  std::span<const float> target_token_embedding;
  std::span<const float> previous_hidden;
  std::size_t position;
};

struct Gemma4MtpDraftRow {
  Gemma4MtpDraftInput input;
  Gemma4MtpTargetKvReaders readers;
  std::span<float> logits;
  std::span<float> projected_hidden;
};

class Gemma4MtpAssistant final {
public:
  struct Package;

  static Gemma4MtpAssistant load(const std::filesystem::path &path);

  std::size_t target_hidden_width() const noexcept;
  std::size_t vocabulary_size() const noexcept;
  std::size_t sliding_window() const noexcept;
  Gemma4MtpAttentionGeometry kv_geometry(bool sliding) const noexcept;
  std::size_t query_heads(bool sliding) const noexcept;
  bool uses_ordered_embeddings() const noexcept;
  std::vector<Gemma4MtpMatrix> projection_matrices() const;
  std::vector<Gemma4MtpFeedForward> feed_forward_matrices() const;
  std::vector<std::span<const float>> normalization_and_rotary_weights() const;
  void validate_target_vocabulary(const Tokenizer &target) const;

  // The Gemma 4 target supplies its resolved geometry before admission.
  // Each returned index names the last physical K/V writer of that type.
  Gemma4MtpSharedLayers
  shared_target_layers(const TransformerExecutionConfig &target) const;

  // One Float32 reference step. Within a draft round, use the same KV views
  // and position, and feed projected_hidden back with the next embedding.
  void forward_cpu(const Gemma4MtpAssistantInput &input,
                   std::span<float> logits,
                   std::span<float> projected_hidden) const;

  void forward_with_target_kv(const Gemma4MtpDraftInput &input,
                              Gemma4MtpTargetKvReaders readers,
                              std::span<float> logits,
                              std::span<float> projected_hidden,
                              Gemma4MtpProjectionExecutor *projections = nullptr) const;

  // Project ready rows together while attention keeps each row's exact KV
  // owner and rotary position.
  void forward_batch(std::span<const Gemma4MtpDraftRow> rows,
                     Gemma4MtpProjectionExecutor *projections,
                     std::span<std::int64_t> candidates = {},
                     std::size_t eligible_tokens = 0) const;

  bool propose_resident(std::span<const Gemma4MtpDraftMember> members,
                        std::size_t eligible_tokens,
                        Gemma4MtpProjectionExecutor &projections) const;

private:
  explicit Gemma4MtpAssistant(std::shared_ptr<const Package> package);

  std::shared_ptr<const Package> package_;
};

class Gemma4MtpHostAttentionReader final : public Gemma4MtpAttentionReader {
public:
  Gemma4MtpHostAttentionReader(Gemma4MtpAttentionGeometry geometry,
                               RequestPagedKvCommittedHostView view);
  ~Gemma4MtpHostAttentionReader() override;

  void attend(std::span<const float> query, std::span<float> context) override;

private:
  struct State;
  std::unique_ptr<State> state_;
};

struct Gemma4MtpTargetEmbedding {
  const TransformerWeightParameter &weights;
  float scale;
  std::size_t decodable_tokens;
};

struct Gemma4MtpDraftSeed {
  std::int64_t token;
  std::size_t position;
  std::span<const float> hidden;
  const TensorHandle *resident_hidden = nullptr;
  const TensorHandle *resident_token = nullptr;
};

struct Gemma4MtpDraftMember {
  Gemma4MtpDraftSeed seed;
  Gemma4MtpTargetKvReaders readers;
  std::span<std::int64_t> proposals;
  TensorHandle *resident_target_tokens = nullptr;
};

// The coordinator selects the number of candidates and binds the two KV
// readers. The numerical worker has no target acceptance or sampling state.
void propose_gemma4_mtp_batch(const Gemma4MtpAssistant &assistant,
                              Gemma4MtpTargetEmbedding target,
                              std::span<const Gemma4MtpDraftMember> members,
                              Gemma4MtpProjectionExecutor *projections = nullptr);

void propose_gemma4_mtp_cpu(const Gemma4MtpAssistant &assistant,
                            Gemma4MtpTargetEmbedding target,
                            Gemma4MtpDraftSeed seed,
                            Gemma4MtpTargetKvReaders readers,
                            std::span<std::int64_t> proposals,
                            Gemma4MtpProjectionExecutor *projections = nullptr);

} // namespace vulformer
