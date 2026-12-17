#pragma once

#include <filesystem>
#include <functional>
#include <string>

namespace rag {

// Recursive inotify watcher for a directory tree. Events are coalesced by
// wait(): it returns true when at least one relevant filesystem change was
// observed (or the event queue overflowed).
class InotifyWatcher {
public:
    // Receives the absolute path and whether it is a directory. Return false
    // to ignore that path (and, for directories, its subtree).
    using Filter = std::function<bool(const std::filesystem::path&, bool)>;

    struct Impl;

    InotifyWatcher(std::filesystem::path root, Filter filter);
    ~InotifyWatcher();

    InotifyWatcher(const InotifyWatcher&) = delete;
    InotifyWatcher& operator=(const InotifyWatcher&) = delete;

    bool wait(int timeout_ms);

private:
    Impl* impl_;
};

}  // namespace rag
