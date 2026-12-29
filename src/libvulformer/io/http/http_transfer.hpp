#pragma once

#include <cstddef>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

namespace vulformer::http {

enum class DeadlineScope { ResponseHeaders, CompleteResponse };
enum class Outcome {
  Complete, DeadlineExpired, Cancelled, TransportFailure, BodyInterrupted,
  BodyLimitExceeded
};

// Immutable per-transfer inputs. Callers own endpoint/authentication policy;
// the transfer borrows these values only until its synchronous return. A body
// selects POST. Zero redirects protects fixed authenticated provider endpoints.
class Request final {
public:
  const std::string url;
  const std::optional<std::string> body = std::nullopt;
  const std::vector<std::string> headers = {};
  const long connect_timeout_ms = 10000;
  const long deadline_ms = 10000;
  const DeadlineScope deadline_scope = DeadlineScope::ResponseHeaders;
  const long maximum_redirects = 20;
  const std::string accept_encoding = "gzip, deflate";
  const std::string user_agent = "vulformer";
  // Maximum decoded payload bytes retained by the receiver, independent of
  // transfer framing/Content-Length. Unset preserves the reference policy.
  const std::optional<std::size_t> maximum_body_bytes = std::nullopt;
  const std::stop_token stop = {};
};

// HTTP status is separate from transport outcome. Error statuses stop at the
// final headers, so provider error bodies cannot leak credentials into logs.
// No request URL, authentication header or driver trace is returned as an error.
class Response final {
public:
  const Outcome outcome;
  const long status;
  const std::string reason;
  const std::string body;
};

Response transfer(const Request &request);

} // namespace vulformer::http
