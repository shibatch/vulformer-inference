#include "web_search.hpp"
#include "web_search_profile.hpp"

#include "core/json/json_document.hpp"
#include "io/http/http_transfer.hpp"

#include <ada.h>
#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace vulformer::application {
namespace {

std::string selected_key(std::string_view provider, const ProviderApiKeys &keys) {
  if (provider != "serper")
    throw std::invalid_argument("--search-provider must be none or serper");
  const auto *key = keys.find(provider);
  if (!key)
    throw std::invalid_argument("--search-provider serper requires a 'serper' key in --api-key-file");
  // A header value must not introduce another field or truncate Curl's string.
  // Never include the invalid credential itself in the diagnostic.
  if (key->find_first_of("\r\n") != key->npos || key->find('\0') != key->npos)
    throw std::invalid_argument("--api-key-file: selected provider key contains a header delimiter");
  return *key;
}

std::string selected_endpoint(std::string endpoint) {
  if (endpoint.empty()) endpoint = "https://google.serper.dev/search";
  const auto parsed = ada::parse<ada::url_aggregator>(endpoint);
  if (!parsed || (parsed->get_protocol() != "https:" && parsed->get_protocol() != "http:") ||
      parsed->has_credentials())
    throw std::invalid_argument("--search-endpoint requires an HTTP(S) URL without credentials");
  return endpoint;
}

} // namespace

// Copy only the operator-selected key. Its private immutable storage and the
// request-owned Curl header list survive every synchronous in-flight transfer.
// Endpoint override is server/test construction policy, never model input.
WebSearch::WebSearch(std::string provider, const ProviderApiKeys &keys,
                     std::string endpoint, std::size_t result_count, long timeout_ms)
    : provider_(std::move(provider)), key_(selected_key(provider_, keys)),
      endpoint_(selected_endpoint(std::move(endpoint))),
      result_count_(result_count), timeout_ms_(timeout_ms) {
  if (!result_count_ || timeout_ms_ <= 0)
    throw std::invalid_argument("search result count and timeout must be positive");
}

// Dispatch an already validated native call. This application operation is
// shared by Web serving and later agent hosts; it does not parse model wire.
SearchResponse WebSearch::execute(const ToolCall &call, std::stop_token stop) const {
  if (call.name() != search_profile::name)
    throw std::logic_error("native search call is outside the configured catalog");
  const auto arguments = json::read(call.arguments(), true);
  return search(call.id(), arguments.at("query").get<std::string>(), stop);
}

// One attempt, no automatic retries or provider fallback. Preserve the query
// and provider order; call-local source IDs keep concurrent searches distinct.
// All failures below are external-operation outcomes, not inference failures.
SearchResponse WebSearch::search(std::string_view call_id,
                                 std::string_view query,
                                 std::stop_token stop) const {
  using Json = nlohmann::ordered_json;
  Json result{{"provider", provider_}, {"query", query}, {"results", Json::array()}};
  long http_status = 0;
  std::optional<double> provider_credits;
  const auto fail = [&](const char *code, const char *message, long status = 0) -> SearchResponse {
    result["error"] = {{"code", code}, {"message", message}};
    if (status) result["error"]["http_status"] = status;
    return {std::move(result), http_status, provider_credits};
  };
  if (query.empty()) return fail("invalid_query", "The search query must not be empty.");
  const Json body{{"q", query}, {"num", result_count_}};
  const auto response = http::transfer({
      .url = endpoint_,
      .body = body.dump(),
      .headers = {"Content-Type: application/json", "Accept: application/json", "X-API-KEY: " + key_},
      .connect_timeout_ms = std::min(timeout_ms_, 10000L),
      .deadline_ms = timeout_ms_,
      .deadline_scope = http::DeadlineScope::CompleteResponse,
      .maximum_redirects = 0,
      .maximum_body_bytes = 1024 * 1024,
      .stop = stop,
  });
  http_status = response.status;
  switch (response.outcome) {
  case http::Outcome::Cancelled:
    return fail("cancelled", "Search was cancelled.");
  case http::Outcome::DeadlineExpired:
    return fail("timeout", "The search provider did not respond before the deadline.");
  case http::Outcome::BodyLimitExceeded:
    return fail("response_too_large", "The search provider response exceeds the 1 MiB decoded-body limit.");
  case http::Outcome::BodyInterrupted:
  case http::Outcome::TransportFailure:
    return fail("transport_error", "The search provider connection failed.");
  case http::Outcome::Complete:
    break;
  }
  if (response.status == 401 || response.status == 403)
    return fail("authentication", "The search provider rejected the configured credential.", response.status);
  if (response.status == 429)
    return fail("quota", "The search provider's request allowance is exhausted.", response.status);
  if (response.status != 200)
    return fail("provider_error", "The search provider returned an unsuccessful HTTP status.", response.status);

  Json document;
  try { document = json::read_ordered(response.body, true); }
  catch (const json::ReadError &) {
    return fail("malformed_response", "The search provider returned invalid JSON.");
  }
  if (!document.is_object() ||
      (document.contains("organic") && !document["organic"].is_array()))
    return fail("malformed_response", "The search provider returned an invalid result list.");
  if (document.contains("credits") && document["credits"].is_number()) {
    const auto credits = document["credits"].get<double>();
    if (std::isfinite(credits) && credits >= 0) provider_credits = credits;
  }
  if (!document.contains("organic"))
    return {std::move(result), http_status, provider_credits};
  Json sources = Json::array();
  for (const auto &entry : document["organic"]) {
    if (!entry.is_object() || !entry.contains("title") || !entry["title"].is_string() ||
        !entry.contains("link") || !entry["link"].is_string() ||
        (entry.contains("snippet") && !entry["snippet"].is_string()))
      return fail("malformed_response", "The search provider returned an invalid source.");
    sources.push_back({{"id", std::string(call_id) + ":" + std::to_string(sources.size() + 1)},
                       {"title", entry["title"]}, {"url", entry["link"]},
                       {"snippet", entry.value("snippet", std::string{})}});
    if (sources.size() == result_count_) break;
  }
  result["results"] = std::move(sources);
  return {std::move(result), http_status, provider_credits};
}

SearchTask::SearchTask(std::shared_ptr<const WebSearch> search,
                       std::vector<ToolCall> calls, std::stop_source stop)
    : stop_(std::move(stop)) {
  if (!search) throw std::invalid_argument("search dispatch requires a provider");
  std::promise<std::vector<SearchResponse>> promise;
  completed_ = promise.get_future();
  worker_ = std::jthread([search = std::move(search), calls = std::move(calls),
      stop = stop_.get_token(), promise = std::move(promise)]() mutable {
    try {
      std::vector<SearchResponse> replies;
      for (const auto &call : calls) replies.push_back(search->execute(call, stop));
      promise.set_value(std::move(replies));
    } catch (...) { promise.set_exception(std::current_exception()); }
  });
}

SearchTask::~SearchTask() {
  // A consumed task has already joined. Do not cancel the shared conversation
  // stop source when merely retiring a successfully completed search.
  if (worker_.joinable()) cancel();
}

bool SearchTask::ready_for(std::chrono::milliseconds duration) const {
  return completed_.wait_for(duration) == std::future_status::ready;
}

std::vector<SearchResponse> SearchTask::take() {
  auto replies = completed_.get();
  worker_.join();
  return replies;
}

} // namespace vulformer::application
