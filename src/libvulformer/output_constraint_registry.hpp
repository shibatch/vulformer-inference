#pragma once

#include "core/json/json_document.hpp"
#include "core/process_fatal.hpp"
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vulformer/vulformer.h>

namespace vulformer::constraints {

namespace detail {
// A returned provider status is an ordinary extension result. Foreign unwind
// through the C ABI is fatal. The caller retains owners and releases locks.
template <class Function>
decltype(auto) invoke_provider_callback(const char *phase,
                                        Function &&function) noexcept {
  try {
    return std::forward<Function>(function)();
  } catch (...) {
    process_fatal_current_exception(phase, {});
  }
}
} // namespace detail

// An immutable callback definition owns its original opaque provider data.
// Construction is noexcept: the native handle owner allocates its registry
// entry first and transfers data only once this object is constructed.
class Definition final {
public:
  Definition(vulformer_output_constraint_callbacks_v1 callbacks,
             vulformer_output_constraint_definition_options options,
             void *data) noexcept;
  ~Definition() noexcept;
  Definition(const Definition &) = delete;
  Definition &operator=(const Definition &) = delete;
  const vulformer_output_constraint_callbacks_v1 &callbacks() const noexcept {
    return callbacks_;
  }
  const vulformer_output_constraint_definition_options &
  options() const noexcept {
    return options_;
  }
  const void *data() const noexcept { return data_; }

private:
  const vulformer_output_constraint_callbacks_v1 callbacks_;
  const vulformer_output_constraint_definition_options options_;
  void *const data_;
};

// A frozen registration owns immutable server captures, independently of its
// public registry handle. Service/request owners retain this object while any
// factory callback, returned definition or state still needs those captures.
class Factory final {
public:
  Factory(vulformer_output_constraint_factory_callbacks_v1 callbacks,
          void *data) noexcept;
  ~Factory() noexcept;
  Factory(const Factory &) = delete;
  Factory &operator=(const Factory &) = delete;
  const vulformer_output_constraint_factory_callbacks_v1 &
  callbacks() const noexcept {
    return callbacks_;
  }
  const void *data() const noexcept { return data_; }

private:
  const vulformer_output_constraint_factory_callbacks_v1 callbacks_;
  void *const data_;
};

// Owns one opaque mutable provider state and the exact definition/factory that
// created it. One request sampling owner serializes all access. Construction
// (and optional future-branch clone construction) happens before admission;
// query/commit/end-check allocate no host state and never hold a metadata lock.
class State final {
public:
  using Creation = std::pair<vulformer_status_t, std::unique_ptr<State>>;
  static Creation create(std::shared_ptr<const Factory> factory,
                         std::shared_ptr<const Definition> definition,
                         const vulformer_constraint_create_context &context);
  ~State() noexcept;
  State(const State &) = delete;
  State &operator=(const State &) = delete;
  vulformer_status_t query(const vulformer_constraint_step_context &context,
                           vulformer_allowed_token_sink &sink) const noexcept;
  vulformer_status_t
  commit(const vulformer_constraint_token_preview &selected) noexcept;
  vulformer_status_t can_end(bool &allowed) const noexcept;
  Creation clone() const;
  const Definition &definition() const noexcept { return *definition_; }

private:
  State(std::shared_ptr<const Factory> factory,
        std::shared_ptr<const Definition> definition) noexcept
      : factory_(std::move(factory)), definition_(std::move(definition)) {}
  // Reverse member destruction retires the definition before factory captures.
  const std::shared_ptr<const Factory> factory_;
  const std::shared_ptr<const Definition> definition_;
  void *data_ = nullptr;
  bool initialized_ = false;
};

// A validated selection retains its exact factory and copied parameter bytes.
// Parameter spelling is not an engine cache key and opaque definitions are
// never automatically deduplicated. Provider/schema validation follows later.
class PreparedSelection final {
  friend class Registry;
public:
  // Internal native policy components use the same immutable factory owner as
  // named registrations; they do not need another public registry namespace.
  PreparedSelection(std::string name, std::string parameters,
                    std::shared_ptr<const Factory> factory) noexcept
      : name_(std::move(name)), parameters_(std::move(parameters)),
        factory_(std::move(factory)) {}

  const std::string &name() const noexcept { return name_; }
  const std::string &parameters() const noexcept { return parameters_; }
  const std::shared_ptr<const Factory> &factory() const noexcept {
    return factory_;
  }

private:
  const std::string name_, parameters_;
  const std::shared_ptr<const Factory> factory_;
};

// Owns named registrations. Mutation stops during service construction and is
// permanently frozen by the first successful construction. Failed construction
// releases only its preparation claim, allowing registration again when no
// other constructor or successful service has frozen it.
class Registry final {
public:
  class ServiceBinding final {
  public:
    ServiceBinding(std::shared_ptr<Registry> registry, std::size_t maximum);
    ~ServiceBinding() noexcept;
    ServiceBinding(ServiceBinding &&other) noexcept;
    ServiceBinding(const ServiceBinding &) = delete;
    ServiceBinding &operator=(const ServiceBinding &) = delete;
    ServiceBinding &operator=(ServiceBinding &&) = delete;
    void commit() noexcept;
    const std::shared_ptr<Registry> &registry() const noexcept {
      return registry_;
    }

  private:
    std::shared_ptr<Registry> registry_;
  };

  static bool valid_name(std::string_view name) noexcept;
  void
  register_factory(std::string name,
                   vulformer_output_constraint_factory_callbacks_v1 callbacks,
                   void *data);
  std::shared_ptr<const Factory> find_factory(std::string_view name) const;
  std::size_t size() const noexcept;
  PreparedSelection prepare_selection(std::string_view name,
                                      std::string_view parameters,
                                      const json::ReadLimits &limits) const;

private:
  mutable std::mutex mutex_;
  std::map<std::string, std::shared_ptr<const Factory>, std::less<>> factories_;
  std::size_t preparing_services_ = 0;
  bool frozen_ = false;
};

} // namespace vulformer::constraints
