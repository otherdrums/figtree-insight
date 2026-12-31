#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <string>
#include <cmath>

// figtree-insight: in-process insight (control-vector boundary) registry.
struct insight_record {
    std::string id;
    int layer = -1;
    std::vector<float> vec;
    float norm = 0.0f;
};

struct insight_registry {
    std::mutex mtx;
    std::unordered_map<std::string, insight_record> by_id;

    void upsert(insight_record r) {
        std::lock_guard<std::mutex> lk(mtx);
        by_id[r.id] = std::move(r);
    }
    bool get(const std::string & id, insight_record & out) {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = by_id.find(id);
        if (it == by_id.end()) return false;
        out = it->second;
        return true;
    }
    size_t size() {
        std::lock_guard<std::mutex> lk(mtx);
        return by_id.size();
    }
};

inline insight_registry & global_insight_registry() {
    static insight_registry r;
    return r;
}

// figtree v3: steering-window state. While active, requests that did not opt
// in ("steer": true) wait; apply() refreshes last_ms, clear() ends the
// session, and a stale session (crashed client) auto-releases after 120 s.
struct steering_state_t {
    std::atomic<bool>    active{false};
    std::atomic<int64_t> last_ms{0};
};

inline steering_state_t & steering_state() {
    static steering_state_t s;
    return s;
}
