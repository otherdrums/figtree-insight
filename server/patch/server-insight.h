#pragma once

#include "server-http.h"
#include "server-context.h"

#include <mutex>
#include <unordered_map>
#include <vector>
#include <string>
#include <cmath>
#include <cstdint>
#include <base64.hpp>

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

    bool get(const std::string & id, insight_record & out) const {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(mtx));
        auto it = by_id.find(id);
        if (it == by_id.end()) return false;
        out = it->second;
        return true;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(mtx));
        return by_id.size();
    }
};

inline insight_registry & global_insight_registry() {
    static insight_registry r;
    return r;
}

inline float insight_vec_norm(const std::vector<float> & v) {
    double s = 0.0;
    for (float x : v) s += (double)x * (double)x;
    return (float)std::sqrt(s);
}
