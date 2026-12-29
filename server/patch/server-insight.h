#pragma once
// Reference header for figtree-insight v1 furnace overlay.
// Add to tools/server/ in the base fork.

#include "server-http.h"
#include <mutex>
#include <unordered_map>
#include <vector>
#include <string>
#include <cmath>

struct insight_record {
    std::string id;
    int layer = -1;
    std::vector<float> vec;
    float norm = 0.0f;
};

struct insight_registry {
    std::mutex mtx;
    std::unordered_map<std::string, insight_record> by_id;
    void upsert(insight_record r) { std::lock_guard<std::mutex> lk(mtx); by_id[r.id] = std::move(r); }
    bool get(const std::string & id, insight_record & out) {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = by_id.find(id); if (it == by_id.end()) return false; out = it->second; return true;
    }
    size_t size() { std::lock_guard<std::mutex> lk(mtx); return by_id.size(); }
};

inline insight_registry & global_insight_registry() { static insight_registry r; return r; }
inline float insight_vec_norm(const std::vector<float> & v) { double s=0; for(float x:v) s+=(double)x*x; return (float)std::sqrt(s); }
