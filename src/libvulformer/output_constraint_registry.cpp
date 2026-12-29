#include "output_constraint_registry.hpp"
#include "core/process_fatal.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace vulformer::constraints {

using detail::invoke_provider_callback;

Definition::Definition(vulformer_output_constraint_callbacks_v1 callbacks,
                       vulformer_output_constraint_definition_options options,
                       void *data) noexcept
    : callbacks_(callbacks), options_(options), data_(data) {}
Definition::~Definition() noexcept {
  invoke_provider_callback("constraint definition destruction crossed C ABI",
                           [&] { callbacks_.destroy_definition(data_); });
}
Factory::Factory(vulformer_output_constraint_factory_callbacks_v1 callbacks,
                 void *data) noexcept
    : callbacks_(callbacks), data_(data) {}
Factory::~Factory() noexcept {
  invoke_provider_callback("constraint factory destruction crossed C ABI",
                           [&] { callbacks_.destroy_factory(data_); });
}

State::~State() noexcept {
  if (initialized_)
    invoke_provider_callback("constraint state destruction crossed C ABI", [&] {
      definition_->callbacks().destroy_state(data_);
    });
}

State::Creation
State::create(std::shared_ptr<const Factory> factory,
              std::shared_ptr<const Definition> definition,
              const vulformer_constraint_create_context &context) {
  // Allocate the host envelope first. No allocation can fail after a
  // successful provider callback has transferred its opaque state to us.
  auto owned = std::unique_ptr<State>(
      new State(std::move(factory), std::move(definition)));
  const auto status =
      invoke_provider_callback("constraint state creation crossed C ABI", [&] {
        return owned->definition_->callbacks().create_state(
            owned->definition_->data(), &context, &owned->data_);
      });
  if (status.code != VULFORMER_STATUS_OK) {
    if (owned->data_)
      process_fatal_invariant(
          "constraint create_state returned data on failure");
    return {status, nullptr};
  }
  owned->initialized_ =
      true; // Null is a valid opaque value for stateless providers.
  return {vulformer_status_t{}, std::move(owned)};
}

vulformer_status_t
State::query(const vulformer_constraint_step_context &context,
             vulformer_allowed_token_sink &sink) const noexcept {
  return invoke_provider_callback(
      "constraint allowed_tokens crossed C ABI", [&] {
        return definition_->callbacks().allowed_tokens(data_, &context, &sink);
      });
}
vulformer_status_t
State::commit(const vulformer_constraint_token_preview &selected) noexcept {
  return invoke_provider_callback(
      "constraint selected-token commit crossed C ABI",
      [&] { return definition_->callbacks().commit(data_, &selected); });
}
vulformer_status_t State::can_end(bool &allowed) const noexcept {
  allowed = false;
  uint32_t value = 0;
  const auto status =
      invoke_provider_callback("constraint can_end crossed C ABI", [&] {
        return definition_->callbacks().can_end(data_, &value);
      });
  if (status.code != VULFORMER_STATUS_OK)
    return status;
  if (value > 1)
    return {VULFORMER_STATUS_INVALID_ARGUMENT,
            "constraint can_end returned a non-Boolean value"};
  allowed = value != 0;
  return {};
}

State::Creation State::clone() const {
  if (!(definition_->options().capability_flags &
        VULFORMER_OUTPUT_CONSTRAINT_CLONEABLE_STATE))
    return {vulformer_status_t{VULFORMER_STATUS_UNSUPPORTED,
                               "constraint state is not cloneable"},
            nullptr};
  auto owned = std::unique_ptr<State>(new State(factory_, definition_));
  const auto status =
      invoke_provider_callback("constraint state clone crossed C ABI", [&] {
        return definition_->callbacks().clone_state(data_, &owned->data_);
      });
  if (status.code != VULFORMER_STATUS_OK) {
    if (owned->data_)
      process_fatal_invariant(
          "constraint clone_state returned data on failure");
    return {status, nullptr};
  }
  if (owned->data_ && owned->data_ == data_)
    process_fatal_invariant("constraint clone_state aliased mutable state");
  owned->initialized_ = true;
  return {vulformer_status_t{}, std::move(owned)};
}

bool Registry::valid_name(std::string_view name) noexcept {
  if (name.empty() || name.size() > 127 || name.front() < 'a' ||
      name.front() > 'z')
    return false;
  bool separator = false;
  for (char ch : name) {
    if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9'))
      separator = false;
    else if ((ch == '.' || ch == '-' || ch == '_') && !separator)
      separator = true;
    else
      return false;
  }
  return !separator;
}

void Registry::register_factory(
    std::string name,
    vulformer_output_constraint_factory_callbacks_v1 callbacks, void *data) {
  if (!valid_name(name))
    throw std::invalid_argument("output constraint name is invalid");
  // Protect registration/freeze state. O(log R) map work and bounded node /
  // shared-owner allocations, where R is registration count; no user callback,
  // I/O or blocking operation occurs while holding this metadata mutex.
  std::lock_guard lock(mutex_);
  if (frozen_ || preparing_services_)
    throw std::logic_error(
        "output constraint registry is frozen or preparing a service");
  auto [entry, inserted] = factories_.try_emplace(std::move(name));
  if (!inserted)
    throw std::invalid_argument("output constraint name is already registered");
  try {
    // The noexcept Factory constructor takes ownership only after every map
    // allocation succeeded. Failed control-block allocation never constructs
    // it, and therefore leaves the original data with the caller.
    entry->second = std::make_shared<Factory>(callbacks, data);
  } catch (...) {
    factories_.erase(entry);
    throw;
  }
}

Registry::ServiceBinding::ServiceBinding(std::shared_ptr<Registry> registry,
                                         std::size_t maximum)
    : registry_(std::move(registry)) {
  if (!registry_)
    throw std::invalid_argument("output constraint registry is absent");
  // Constant metadata/count work, no user code or service construction under
  // this mutex. The claim forbids mutation before any service worker starts.
  std::lock_guard lock(registry_->mutex_);
  if (registry_->factories_.size() > maximum)
    throw std::length_error("output constraint registration capacity exceeded");
  ++registry_->preparing_services_;
}
Registry::ServiceBinding::ServiceBinding(ServiceBinding &&other) noexcept
    : registry_(std::move(other.registry_)) {}
Registry::ServiceBinding::~ServiceBinding() noexcept {
  if (!registry_)
    return;
  // Constant claim retirement only; registry/provider destruction happens
  // after this lock is released, through the member's shared ownership.
  std::lock_guard lock(registry_->mutex_);
  if (!registry_->preparing_services_)
    process_fatal_invariant("constraint registry service binding count");
  --registry_->preparing_services_;
}
void Registry::ServiceBinding::commit() noexcept {
  // Publish the permanent freeze before the service handle is published.
  // Constant metadata work; no callback, allocation or worker wait.
  std::lock_guard lock(registry_->mutex_);
  registry_->frozen_ = true;
}
std::shared_ptr<const Factory>
Registry::find_factory(std::string_view name) const {
  // O(log R) lookup and one shared-reference increment. No provider work or
  // allocation; callers invoke factory callbacks after releasing this lock.
  std::lock_guard lock(mutex_);
  const auto found = factories_.find(name);
  return found == factories_.end() ? nullptr : found->second;
}
PreparedSelection
Registry::prepare_selection(std::string_view name, std::string_view parameters,
                            const json::ReadLimits &limits) const {
  if (!valid_name(name))
    throw std::invalid_argument("output constraint selection name is invalid");
  auto factory = find_factory(name);
  if (!factory)
    throw std::out_of_range("output constraint name is not registered");
  if (parameters.empty())
    parameters = "{}";
  if (parameters.size() > limits.bytes())
    throw std::length_error("output constraint parameter byte limit exceeded");
  std::string owned_parameters(parameters);
  const auto document = json::read(owned_parameters, true, limits);
  if (!document.is_object())
    throw std::invalid_argument(
        "output constraint parameters must be a JSON object");
  return PreparedSelection(std::string(name), std::move(owned_parameters),
                           std::move(factory));
}

std::size_t Registry::size() const noexcept {
  // Constant metadata observation; no provider callback or allocation.
  std::lock_guard lock(mutex_);
  return factories_.size();
}

} // namespace vulformer::constraints
