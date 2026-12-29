#pragma once

#include <cerrno>
#include <cstdio>
#include <cstring>
#ifdef __linux__
#include <sys/resource.h>
#endif

namespace vulformer {

// Application startup only: use the existing OS allowance before Vulkan
// fences need driver-owned descriptors. Never raise the inherited hard limit.
inline void raise_application_file_descriptor_soft_limit() noexcept {
#ifdef __linux__
  rlimit limits{};
  if (::getrlimit(RLIMIT_NOFILE, &limits) != 0) {
    const int failure = errno;
    std::fprintf(stderr,
                 "File descriptor limit: warning: cannot read RLIMIT_NOFILE: "
                 "%s. Check the shell's ulimit -Sn and ulimit -Hn before "
                 "starting the application.\n",
                 std::strerror(failure));
    return;
  }
  if (limits.rlim_cur == limits.rlim_max)
    return;
  const auto previous_soft = limits.rlim_cur;
  limits.rlim_cur = limits.rlim_max;
  if (::setrlimit(RLIMIT_NOFILE, &limits) != 0) {
    const int failure = errno;
    std::fprintf(stderr,
                 "File descriptor limit: warning: cannot raise the soft "
                 "limit from %llu to the existing hard limit %llu: %s. "
                 "Raise ulimit -Sn within ulimit -Hn in the launching shell "
                 "and restart the application.\n",
                 static_cast<unsigned long long>(previous_soft),
                 static_cast<unsigned long long>(limits.rlim_max),
                 std::strerror(failure));
  }
#endif
}

} // namespace vulformer
