#include "http_transfer.hpp"

#include "core/checked/checked.hpp"
#include <curl/curl.h>

#include <charconv>
#include <chrono>
#include <exception>
#include <memory>
#include <stdexcept>
#include <strings.h>
#include <string_view>

namespace vulformer::http {
namespace {

// This is the former reference HttpFetch's single Curl callback/lifetime
// owner. Callers choose their header/body deadline and request policy; callbacks
// never throw through C, and all borrowed inputs survive curl_easy_perform.
class Transfer final {
public:
  explicit Transfer(const Request &request) : request_(request) {}

  Response run() {
    if (request_.stop.stop_requested())
      return {Outcome::Cancelled, 0, {}, {}};
    if (request_.connect_timeout_ms <= 0 || request_.deadline_ms <= 0 ||
        request_.maximum_redirects < 0)
      throw std::invalid_argument("invalid native HTTP transfer policy");
    // One process-wide initialization, shared by application and reference
    // callers. Never globally clean up while another transfer can still run.
    static const auto initialized = curl_global_init(CURL_GLOBAL_DEFAULT);
    if (initialized != CURLE_OK)
      throw std::runtime_error("cannot initialize native HTTP");
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> handle(curl_easy_init(), curl_easy_cleanup);
    if (!handle) throw std::bad_alloc();
    const auto option = [&](auto name, auto value) {
      if (curl_easy_setopt(handle.get(), name, value) != CURLE_OK)
        throw std::runtime_error("cannot configure native HTTP transfer");
    };
    option(CURLOPT_URL, request_.url.c_str());
    option(CURLOPT_PROTOCOLS_STR, "http,https");
    option(CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
    option(CURLOPT_PATH_AS_IS, 1L);
    option(CURLOPT_FOLLOWLOCATION, request_.maximum_redirects ? 1L : 0L);
    option(CURLOPT_MAXREDIRS, request_.maximum_redirects);
    option(CURLOPT_HTTP_VERSION, long(CURL_HTTP_VERSION_1_1));
    option(CURLOPT_ACCEPT_ENCODING, request_.accept_encoding.c_str());
    option(CURLOPT_USERAGENT, request_.user_agent.c_str());
    std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(nullptr, curl_slist_free_all);
    for (const auto &field : request_.headers) {
      auto *updated = curl_slist_append(headers.get(), field.c_str());
      if (!updated) throw std::bad_alloc();
      headers.release();
      headers.reset(updated);
    }
    option(CURLOPT_HTTPHEADER, headers.get());
    // Explicit server configuration never imports ambient proxy variables.
    option(CURLOPT_PROXY, "");
    option(CURLOPT_NOSIGNAL, 1L);
    option(CURLOPT_CONNECTTIMEOUT_MS, request_.connect_timeout_ms);
    if (request_.deadline_scope == DeadlineScope::CompleteResponse)
      option(CURLOPT_TIMEOUT_MS, request_.deadline_ms);
    if (request_.body) {
      const auto size = checked::try_narrow<curl_off_t>(request_.body->size());
      if (!size) throw std::length_error("native HTTP body extent is not representable");
      option(CURLOPT_POSTFIELDS, request_.body->data());
      option(CURLOPT_POSTFIELDSIZE_LARGE, size.value());
    }
    option(CURLOPT_WRITEFUNCTION, &Transfer::body);
    option(CURLOPT_WRITEDATA, this);
    option(CURLOPT_HEADERFUNCTION, &Transfer::header);
    option(CURLOPT_HEADERDATA, this);
    option(CURLOPT_XFERINFOFUNCTION, &Transfer::progress);
    option(CURLOPT_XFERINFODATA, this);
    option(CURLOPT_NOPROGRESS, 0L);
    const auto status = curl_easy_perform(handle.get());
    if (failure_) std::rethrow_exception(failure_);
    return {classify(status), status_, std::move(reason_), std::move(body_)};
  }

private:
  // Retain the reference caller's distinction between its own header deadline
  // and a Curl acquisition error. Complete-response callers also select Curl's
  // total timer, whose expiry is their requested deadline outcome.
  Outcome classify(CURLcode status) const noexcept {
    if (cancelled_) return Outcome::Cancelled;
    if (body_limit_exceeded_) return Outcome::BodyLimitExceeded;
    if (timed_out_ || (status == CURLE_OPERATION_TIMEDOUT &&
                      request_.deadline_scope == DeadlineScope::CompleteResponse))
      return Outcome::DeadlineExpired;
    if (http_error_ || status == CURLE_OK) return Outcome::Complete;
    return headers_ready_ ? Outcome::BodyInterrupted : Outcome::TransportFailure;
  }

  static std::size_t body(char *data, std::size_t size, std::size_t count, void *context) noexcept {
    auto &self = *static_cast<Transfer *>(context);
    const auto bytes = checked::try_multiply(size, count);
    // Curl delivers decoded bytes here, also for compressed/chunked replies.
    // Reject the entire over-limit chunk before string growth or JSON parsing;
    // maintained by induction, body_.size() never exceeds the selected limit.
    if (!bytes || (self.request_.maximum_body_bytes &&
        bytes.value() > *self.request_.maximum_body_bytes - self.body_.size())) {
      self.body_limit_exceeded_ = true;
      return 0;
    }
    try { self.body_.append(data, bytes.value()); return bytes.value(); }
    catch (...) { self.failure_ = std::current_exception(); return 0; }
  }

  static std::size_t header(char *data, std::size_t size, std::size_t count, void *context) noexcept {
    auto &self = *static_cast<Transfer *>(context);
    const auto bytes = checked::try_multiply(size, count);
    if (!bytes) return 0;
    try {
      // A late header must not clear an already expired acquisition deadline.
      if (self.deadline_passed()) { self.timed_out_ = true; return 0; }
      const auto line = std::string_view(data, bytes.value());
      if (line.starts_with("HTTP/")) {
        const auto space = line.find(' ');
        if (space == line.npos) throw std::runtime_error("native HTTP status has no code");
        const auto code = std::from_chars(line.data() + space + 1, line.data() + line.size(), self.status_);
        if (code.ec != std::errc{}) throw std::runtime_error("native HTTP status code is invalid");
        self.reason_ = std::string(code.ptr, line.data() + line.size());
        self.location_ = self.headers_ready_ = false;
      } else if (line.size() >= 9 && ::strncasecmp(line.data(), "location:", 9) == 0) {
        self.location_ = line.substr(9).find_first_not_of(" \t\r\n") != line.npos;
      } else if (line == "\r\n" || line == "\n") {
        const bool redirect = self.request_.maximum_redirects && self.location_ &&
            (self.status_ == 301 || self.status_ == 302 || self.status_ == 303 ||
             self.status_ == 307 || self.status_ == 308);
        if (self.status_ >= 200 && !redirect) {
          self.headers_ready_ = true;
          self.http_error_ = self.status_ >= 300;
          if (self.http_error_) return 0;
        }
      }
      return bytes.value();
    } catch (...) { self.failure_ = std::current_exception(); return 0; }
  }

  static int progress(void *context, curl_off_t, curl_off_t, curl_off_t, curl_off_t) noexcept {
    auto &self = *static_cast<Transfer *>(context);
    if (self.request_.stop.stop_requested()) { self.cancelled_ = true; return 1; }
    if (self.deadline_passed()) { self.timed_out_ = true; return 1; }
    return 0;
  }
  bool deadline_passed() const noexcept {
    if (request_.deadline_scope == DeadlineScope::ResponseHeaders && headers_ready_)
      return false;
    return std::chrono::steady_clock::now() - started_ >=
           std::chrono::milliseconds(request_.deadline_ms);
  }

  const Request &request_;
  const std::chrono::steady_clock::time_point started_ = std::chrono::steady_clock::now();
  std::string body_, reason_;
  std::exception_ptr failure_;
  long status_ = 0;
  bool location_ = false, headers_ready_ = false, http_error_ = false;
  bool timed_out_ = false, cancelled_ = false, body_limit_exceeded_ = false;
};
} // namespace

Response transfer(const Request &request) { return Transfer(request).run(); }

} // namespace vulformer::http
