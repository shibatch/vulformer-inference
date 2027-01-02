#pragma once

#include <functional>
#include <httplib.h>
#include <string>
#include <utility>

namespace vulformer::web_chat {

// The listener installs an immutable route table once. A request's identity is
// recorded before body receipt. Resolve it after the body is available, and
// hold the lease on the response through the final content-provider release.
template <typename App> class ModelRoutes {
public:
  using Resolve =
      std::function<App *(const httplib::Request &, httplib::Response &, bool cancellation)>;
  using Handler =
      std::function<void(App &, const httplib::Request &, httplib::Response &)>;
  using JsonHandler = std::function<void(
      App &, const httplib::Request &, std::string_view, httplib::Response &)>;
  using Read = std::function<bool(const httplib::ContentReader &, std::string &,
                                  httplib::Response &)>;

  ModelRoutes(httplib::Server &server, Resolve resolve, Read read)
      : server_(server), resolve_(std::move(resolve)), read_(std::move(read)) {}

  void get(const char *path, Handler handler) const {
    server_.Get(path, bind(std::move(handler)));
  }
  void post(const char *path, Handler handler) const {
    server_.Post(path, bind(std::move(handler)));
  }
  void put(const char *path, Handler handler) const {
    server_.Put(path, bind(std::move(handler)));
  }
  void remove(const char *path, Handler handler) const {
    server_.Delete(path, bind(std::move(handler)));
  }
  void json_post(const char *path, JsonHandler handler, bool cancellation = false) const {
    server_.Post(
        path, [resolve = resolve_, read = read_, handler = std::move(handler), cancellation](
                  const httplib::Request &request, httplib::Response &response,
                  const httplib::ContentReader &reader) {
          std::string body;
          if (read(reader, body, response))
            if (auto *app = resolve(request, response, cancellation))
              handler(*app, request, body, response);
        });
  }

private:
  httplib::Server::Handler bind(Handler handler) const {
    return [resolve = resolve_, handler = std::move(handler)](
               const httplib::Request &request, httplib::Response &response) {
      if (auto *app = resolve(request, response, request.method == "DELETE"))
        handler(*app, request, response);
    };
  }
  httplib::Server &server_;
  Resolve resolve_;
  Read read_;
};

} // namespace vulformer::web_chat
