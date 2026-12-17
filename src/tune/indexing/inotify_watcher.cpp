#include "rag/watcher.hpp"

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <poll.h>
#include <sys/inotify.h>
#include <unistd.h>

namespace rag {

struct InotifyWatcher::Impl {
    std::filesystem::path root;
    Filter filter;
    int fd = -1;
    std::unordered_map<int, std::filesystem::path> watches;

    ~Impl() {
        if (fd >= 0) {
            close(fd);
        }
    }
};

namespace {

constexpr uint32_t kWatchMask =
    IN_CREATE | IN_MODIFY | IN_CLOSE_WRITE | IN_ATTRIB | IN_DELETE |
    IN_MOVED_FROM | IN_MOVED_TO | IN_DELETE_SELF | IN_MOVE_SELF;

bool add_single(InotifyWatcher::Impl* impl, const std::filesystem::path& dir) {
    const int wd = inotify_add_watch(impl->fd, dir.c_str(), kWatchMask);
    if (wd < 0) {
        if (errno == ENOENT || errno == EACCES || errno == ENOTDIR) {
            return false;
        }
        throw std::runtime_error("inotify_add_watch failed for " +
                                 dir.string() + ": " + std::strerror(errno));
    }
    impl->watches[wd] = dir;
    return true;
}

void add_tree(InotifyWatcher::Impl* impl, const std::filesystem::path& dir) {
    if (!impl->filter(dir, true)) {
        return;
    }
    add_single(impl, dir);

    std::error_code error;
    std::filesystem::recursive_directory_iterator it(
        dir, std::filesystem::directory_options::skip_permission_denied, error);
    if (error) {
        return;
    }
    const std::filesystem::recursive_directory_iterator end;
    while (it != end) {
        if (error) {
            error.clear();
            it.increment(error);
            continue;
        }
        std::error_code status_error;
        const auto status = it->symlink_status(status_error);
        if (!status_error && std::filesystem::is_directory(status) &&
            !std::filesystem::is_symlink(status)) {
            if (!impl->filter(it->path(), true)) {
                it.disable_recursion_pending();
            } else {
                add_single(impl, it->path());
            }
        }
        it.increment(error);
    }
}

bool is_relevant_file(const InotifyWatcher::Impl* impl,
                      const std::filesystem::path& path) {
    return impl->filter(path, false);
}

}  // namespace

InotifyWatcher::InotifyWatcher(std::filesystem::path root, Filter filter)
    : impl_(new Impl) {
    impl_->root = std::filesystem::absolute(std::move(root));
    impl_->filter = std::move(filter);
    if (!std::filesystem::exists(impl_->root)) {
        throw std::runtime_error("watch root does not exist: " +
                                 impl_->root.string());
    }
    impl_->fd = inotify_init1(IN_CLOEXEC | IN_NONBLOCK);
    if (impl_->fd < 0) {
        throw std::runtime_error(std::string("inotify_init1 failed: ") +
                                 std::strerror(errno));
    }
    add_tree(impl_, impl_->root);
    if (impl_->watches.empty()) {
        throw std::runtime_error("could not add any inotify watch under " +
                                 impl_->root.string());
    }
}

InotifyWatcher::~InotifyWatcher() {
    delete impl_;
}

bool InotifyWatcher::wait(int timeout_ms) {
    if (impl_->fd < 0) {
        return false;
    }
    pollfd descriptor{impl_->fd, POLLIN, 0};
    const int ready = poll(&descriptor, 1, timeout_ms);
    if (ready <= 0) {
        return false;
    }
    if ((descriptor.revents & POLLIN) == 0) {
        return false;
    }

    bool dirty = false;
    alignas(inotify_event) char buffer[64 * 1024];
    while (true) {
        const ssize_t bytes = read(impl_->fd, buffer, sizeof(buffer));
        if (bytes < 0) {
            if (errno == EINTR) {
                return dirty;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            }
            throw std::runtime_error(std::string("inotify read failed: ") +
                                     std::strerror(errno));
        }
        if (bytes == 0) {
            break;
        }

        size_t offset = 0;
        while (offset < static_cast<size_t>(bytes)) {
            auto* event = reinterpret_cast<inotify_event*>(buffer + offset);
            offset += sizeof(inotify_event) + event->len;

            if ((event->mask & IN_Q_OVERFLOW) != 0) {
                dirty = true;
                continue;
            }
            if ((event->mask & IN_IGNORED) != 0) {
                impl_->watches.erase(event->wd);
                continue;
            }

            auto found = impl_->watches.find(event->wd);
            if (found == impl_->watches.end()) {
                continue;
            }
            std::filesystem::path path = found->second;
            if (event->len > 0 && event->name[0] != '\0') {
                path /= event->name;
            }

            if ((event->mask & (IN_DELETE_SELF | IN_MOVE_SELF)) != 0) {
                dirty = true;
                continue;
            }

            if ((event->mask & IN_ISDIR) != 0) {
                const bool relevant = impl_->filter(path, true);
                if ((event->mask & (IN_CREATE | IN_MOVED_TO)) != 0 &&
                    relevant) {
                    add_tree(impl_, path);
                    dirty = true;
                } else if ((event->mask &
                            (IN_DELETE | IN_MOVED_FROM | IN_DELETE_SELF |
                             IN_MOVE_SELF)) != 0 &&
                           relevant) {
                    dirty = true;
                }
            } else if ((event->mask & (IN_CREATE | IN_MODIFY |
                                       IN_CLOSE_WRITE | IN_ATTRIB | IN_DELETE |
                                       IN_MOVED_FROM | IN_MOVED_TO)) != 0 &&
                       is_relevant_file(impl_, path)) {
                dirty = true;
            }
        }
    }
    return dirty;
}

}  // namespace rag
