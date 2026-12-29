#pragma once

#include <exception>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vulformer/vulformer.h>

namespace vulformer {

// A status returned by the C interface, kept intact across a C++ adapter.
class output_constraint_error final : public std::exception {
public:
  explicit output_constraint_error(vulformer_status_t status) noexcept
      : status_(status) {
    status_.reason[sizeof(status_.reason) - 1] = '\0';
  }
  const char *what() const noexcept override { return status_.reason; }
  const vulformer_status_t &status() const noexcept { return status_; }

private:
  vulformer_status_t status_;
};

namespace constraint_detail {
inline void check(vulformer_status_t status) {
  if (status.code != VULFORMER_STATUS_OK)
    throw output_constraint_error(status);
}

// The fixed message requires neither allocation nor exception formatting.
// This adapter, rather than the C host boundary, catches C++ provider errors.
template <class Function>
vulformer_status_t callback(Function &&function) noexcept {
  try {
    return std::forward<Function>(function)();
  } catch (const output_constraint_error &error) {
    return error.status();
  } catch (...) {
    vulformer_status_t status{};
    status.code = VULFORMER_STATUS_INTERNAL_ERROR;
    constexpr char reason[] = "C++ output constraint callback threw";
    for (std::size_t i = 0; i < sizeof(reason); ++i)
      status.reason[i] = reason[i];
    return status;
  }
}
} // namespace constraint_detail

class output_constraint_definition final {
public:
  // Adopts an owned C definition. release() transfers that same ownership.
  explicit output_constraint_definition(
      vulformer_output_constraint_definition *handle = nullptr) noexcept
      : handle_(handle) {}
  ~output_constraint_definition() {
    vulformer_output_constraint_definition_free(handle_);
  }
  output_constraint_definition(output_constraint_definition &&other) noexcept
      : handle_(other.release()) {}
  output_constraint_definition &
  operator=(output_constraint_definition &&other) noexcept {
    if (this != &other) {
      vulformer_output_constraint_definition_free(handle_);
      handle_ = other.release();
    }
    return *this;
  }
  output_constraint_definition(const output_constraint_definition &) = delete;
  output_constraint_definition &
  operator=(const output_constraint_definition &) = delete;
  vulformer_output_constraint_definition *get() const noexcept {
    return handle_;
  }
  vulformer_output_constraint_definition *release() noexcept {
    return std::exchange(handle_, nullptr);
  }

private:
  vulformer_output_constraint_definition *handle_;
};

// Read-only, callback-scoped request data. JSON is already strict UTF-8 and a
// bounded object; interpreting its schema remains the registered factory's job.
class constraint_parameters final {
public:
  explicit constraint_parameters(
      const vulformer_output_constraint_factory_context &context) noexcept
      : context_(context) {}
  std::string_view json() const noexcept {
    return {reinterpret_cast<const char *>(context_.parameters_json.data),
            context_.parameters_json.size};
  }
  const vulformer_output_constraint_factory_context &context() const noexcept {
    return context_;
  }

private:
  const vulformer_output_constraint_factory_context &context_;
};

class output_constraint_registry final {
public:
  output_constraint_registry() {
    constraint_detail::check(
        vulformer_output_constraint_registry_create(&handle_));
  }
  ~output_constraint_registry() {
    vulformer_output_constraint_registry_free(handle_);
  }
  output_constraint_registry(output_constraint_registry &&other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}
  output_constraint_registry &
  operator=(output_constraint_registry &&other) noexcept {
    if (this != &other) {
      vulformer_output_constraint_registry_free(handle_);
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }
  output_constraint_registry(const output_constraint_registry &) = delete;
  output_constraint_registry &
  operator=(const output_constraint_registry &) = delete;
  vulformer_output_constraint_registry *get() const noexcept { return handle_; }

  void register_choice() {
    constraint_detail::check(
        vulformer_output_constraint_registry_register_choice(handle_));
  }

  void register_regex() {
    constraint_detail::check(vulformer_output_constraint_registry_register_regex(handle_));
  }
  void register_gbnf() {
    constraint_detail::check(vulformer_output_constraint_registry_register_gbnf(handle_));
  }

  void register_json_schema() {
    constraint_detail::check(vulformer_output_constraint_registry_register_json_schema(handle_));
  }

  // The registered callable is const and may be invoked concurrently. It
  // returns a move-only definition; the host consumes the released C handle.
  template <class Factory>
  void register_output_constraint(std::string_view name, Factory factory) {
    using Stored = std::decay_t<Factory>;
    static_assert(std::is_nothrow_destructible_v<Stored>,
                  "registered factory destruction must not throw");
    auto owned = std::make_unique<const Stored>(std::move(factory));
    vulformer_output_constraint_factory_callbacks_v1 callbacks{};
    vulformer_output_constraint_factory_callbacks_v1_init(&callbacks);
    callbacks.create_definition =
        [](const void *data,
           const vulformer_output_constraint_factory_context *context,
           vulformer_output_constraint_definition **out) noexcept {
          *out = nullptr;
          return constraint_detail::callback([&] {
            auto definition = (*static_cast<const Stored *>(data))(
                constraint_parameters(*context));
            if (!definition.get())
              throw std::invalid_argument(
                  "constraint factory returned an empty definition");
            *out = definition.release();
            return vulformer_status_t{};
          });
        };
    callbacks.destroy_factory = [](void *data) noexcept {
      delete static_cast<const Stored *>(data);
    };
    constraint_detail::check(vulformer_output_constraint_registry_register(
        handle_, {name.data(), name.size()}, &callbacks,
        const_cast<Stored *>(owned.get())));
    (void)owned.release();
  }

private:
  vulformer_output_constraint_registry *handle_ = nullptr;
};

namespace constraint_detail {
// Immutable definition captures and callbacks are shared; every create/clone
// returns its own unique_ptr<State>. No private runtime type enters this API.
template <class Data, class Create, class Query, class Commit, class CanEnd,
          class Clone>
class definition_adapter final {
  using Pointer =
      std::invoke_result_t<const Create &, const Data &,
                           const vulformer_constraint_create_context &>;
  using State = typename Pointer::element_type;
  static_assert(std::is_same_v<Pointer, std::unique_ptr<State>>,
                "create_state must return std::unique_ptr<State>");
  static_assert(std::is_nothrow_destructible_v<State> &&
                    std::is_nothrow_destructible_v<Data> &&
                    std::is_nothrow_destructible_v<Create> &&
                    std::is_nothrow_destructible_v<Query> &&
                    std::is_nothrow_destructible_v<Commit> &&
                    std::is_nothrow_destructible_v<CanEnd> &&
                    std::is_nothrow_destructible_v<Clone>,
                "constraint capture and state destruction must not throw");

public:
  definition_adapter(Data data, Create create, Query query, Commit commit,
                     CanEnd can_end, Clone clone)
      : data_(std::move(data)), create_(std::move(create)),
        query_(std::move(query)), commit_(std::move(commit)),
        can_end_(std::move(can_end)), clone_(std::move(clone)) {}

  static vulformer_output_constraint_callbacks_v1 callbacks() noexcept {
    vulformer_output_constraint_callbacks_v1 table{};
    vulformer_output_constraint_callbacks_v1_init(&table);
    table.create_state = [](const void *data,
                            const vulformer_constraint_create_context *context,
                            void **out) noexcept {
      *out = nullptr;
      return callback([&] {
        const auto &self = *static_cast<const definition_adapter *>(data);
        auto state = self.create_(self.data_, *context);
        if (!state)
          throw std::invalid_argument("constraint create_state returned null");
        // Keep the exact immutable definition next to the request-owned state.
        // Its lifetime is retained by the host until destroy_state completes.
        auto bound = std::make_unique<bound_state>(&self, std::move(state));
        *out = bound.release();
        return vulformer_status_t{};
      });
    };
    table.allowed_tokens = [](const void *state,
                              const vulformer_constraint_step_context *context,
                              vulformer_allowed_token_sink *sink) noexcept {
      return callback([&] {
        const auto &bound = *static_cast<const bound_state *>(state);
        return bound.definition->query_(std::as_const(*bound.state), *context,
                                        *sink);
      });
    };
    table.commit =
        [](void *state,
           const vulformer_constraint_token_preview *preview) noexcept {
          return callback([&] {
            auto &bound = *static_cast<bound_state *>(state);
            return bound.definition->commit_(*bound.state, *preview);
          });
        };
    table.can_end = [](const void *state, uint32_t *out) noexcept {
      return callback([&] {
        const auto &bound = *static_cast<const bound_state *>(state);
        *out =
            bound.definition->can_end_(std::as_const(*bound.state)) ? 1u : 0u;
        return vulformer_status_t{};
      });
    };
    if constexpr (!std::is_same_v<Clone, std::nullptr_t>) {
      table.clone_state = [](const void *state, void **out) noexcept {
        *out = nullptr;
        return callback([&] {
          const auto &bound = *static_cast<const bound_state *>(state);
          auto copy = bound.definition->clone_(std::as_const(*bound.state));
          if (!copy)
            throw std::invalid_argument("constraint clone_state returned null");
          auto clone =
              std::make_unique<bound_state>(bound.definition, std::move(copy));
          *out = clone.release();
          return vulformer_status_t{};
        });
      };
    }
    table.destroy_state = [](void *state) noexcept {
      delete static_cast<bound_state *>(state);
    };
    table.destroy_definition = [](void *data) noexcept {
      delete static_cast<definition_adapter *>(data);
    };
    return table;
  }
  static constexpr std::size_t state_overhead() noexcept {
    return sizeof(bound_state);
  }
  static constexpr std::size_t minimum_state_bytes() noexcept {
    return sizeof(State);
  }

private:
  // Internal adapter envelope only; mutation belongs to the caller's State.
  class bound_state final {
  public:
    bound_state(const definition_adapter *owner, Pointer value) noexcept
        : definition(owner), state(std::move(value)) {}
    const definition_adapter *const definition;
    const Pointer state;
  };
  const Data data_;
  const Create create_;
  const Query query_;
  const Commit commit_;
  const CanEnd can_end_;
  const Clone clone_;
};
} // namespace constraint_detail

// Declare bounds for user state, callback scratch and externally owned immutable
// payload in options. Fixed state/definition adapters (including inline captures)
// are included automatically; declare heap storage owned through captures too.
template <class Data, class Create, class Query, class Commit, class CanEnd,
          class Clone = std::nullptr_t>
output_constraint_definition make_output_constraint_definition(
    vulformer_output_constraint_definition_options options, Data data,
    Create create, Query query, Commit commit, CanEnd can_end,
    Clone clone = nullptr) {
  using Adapter = constraint_detail::definition_adapter<Data, Create, Query,
                                                        Commit, CanEnd, Clone>;
  if (options.maximum_state_bytes < Adapter::minimum_state_bytes())
    throw std::invalid_argument(
        "output constraint state bound is smaller than State");
  if constexpr (!std::is_same_v<Clone, std::nullptr_t>) {
    if (options.maximum_clone_state_bytes < Adapter::minimum_state_bytes())
      throw std::invalid_argument(
          "output constraint clone bound is smaller than State");
  }
  if (options.maximum_state_bytes > UINT64_MAX - Adapter::state_overhead() ||
      options.maximum_clone_state_bytes >
          UINT64_MAX - Adapter::state_overhead())
    throw std::length_error("output constraint state bound overflows");
  options.maximum_state_bytes += Adapter::state_overhead();
  if constexpr (!std::is_same_v<Clone, std::nullptr_t>) {
    options.capability_flags |= VULFORMER_OUTPUT_CONSTRAINT_CLONEABLE_STATE;
    options.maximum_clone_state_bytes += Adapter::state_overhead();
  }
  if (options.maximum_definition_bytes > UINT64_MAX - sizeof(Adapter))
    throw std::length_error("output constraint definition bound overflows");
  options.maximum_definition_bytes += sizeof(Adapter);
  auto owned = std::make_unique<Adapter>(std::move(data), std::move(create),
                                         std::move(query), std::move(commit),
                                         std::move(can_end), std::move(clone));
  const auto callbacks = Adapter::callbacks();
  vulformer_output_constraint_definition *handle = nullptr;
  constraint_detail::check(vulformer_output_constraint_create_callback(
      &callbacks, &options, owned.get(), &handle));
  (void)owned.release();
  return output_constraint_definition(handle);
}

} // namespace vulformer
