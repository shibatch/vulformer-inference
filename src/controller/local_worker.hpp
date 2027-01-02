#pragma once

#include "package.hpp"
#include "session.hpp"

namespace vulformer::controller {

// An application may supply a richer instance, such as the Web server with
// private history and a renderer. This is the plain local Worker adapter.
Assignment local_assignment(Selection selection, std::stop_token shutdown,
                            const vulformer_model_load_options *options,
                            const vulformer_service_params *params);

} // namespace vulformer::controller
