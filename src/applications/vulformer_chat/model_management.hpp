#pragma once

#include "../../controller/inventory.hpp"
#include "../../controller/session.hpp"

#include <nlohmann/json_fwd.hpp>

#include <functional>

namespace httplib {
class Server;
struct Request;
} // namespace httplib

namespace vulformer::web_chat {

// The listener controls reachability. Browser management requests must
// refer to that listener and come from the same origin.
bool management_origin_allowed(const httplib::Request &request);

struct ModelManagement {
  controller::Session &session;
  controller::Inventory &inventory;
  std::function<controller::Assignment(controller::Selection,
                                       const nlohmann::json &)>
      load;
  std::function<nlohmann::json(const controller::Instance &)> describe;

  void mount(httplib::Server &server) const;
};

} // namespace vulformer::web_chat
