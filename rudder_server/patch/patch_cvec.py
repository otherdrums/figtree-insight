import io

# ---- server-context.cpp ----
p = open("/tmp/opencode/figtree-furnace-build/tools/server/server-context.cpp").read()

# 1) include
a = '#include "server-context.h"\n#include <atomic>\n#include <thread>\n#include "base64.hpp"'
assert a in p
p = p.replace(a, a + '\n#include "server-insight.h"', 1)

# 2) friend server_routes
b = "struct server_context_impl {\n    friend struct server_context;\n\npublic:"
assert b in p
p = p.replace(
    b,
    "struct server_context_impl {\n    friend struct server_context;\n    friend struct server_routes;\n\npublic:",
    1,
)

# 3) handlers at end of init_routes
c = """        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}"""
assert c in p
handlers = """        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->get_insight_capabilities = [this](const server_http_req &) {
        auto res = create_response();
        const int n_layer = llama_model_n_layer(this->ctx_server.model_tgt);
        const int crystal = (int) (0.6 * n_layer + 0.5);
        res->ok(json{
            {"ok", true},
            {"patch", "figtree-insight-v1"},
            {"patch_version", 2},
            {"supports", json::array({"register", "apply", "apply-multi", "clear"})},
            {"n_layer", n_layer},
            {"n_embd", llama_model_n_embd_inp(this->ctx_server.model_tgt)},
            {"crystal_layer_default", crystal},
            {"insights_registered", (int) global_insight_registry().size()}
        });
        return res;
    };

    this->post_insight_register = [this](const server_http_req & req) {
        auto res = create_response();
        try {
            const json body = json::parse(req.body);
            insight_record r;
            r.id = body.at("insight_id").get<std::string>();
            r.layer = body.value("layer", -1);
            if (body.contains("vector_b64")) {
                std::string decoded = base64::decode(body.at("vector_b64").get<std::string>());
                if (decoded.size() % sizeof(float) != 0) throw std::runtime_error("bad vector size");
                r.vec.resize(decoded.size() / sizeof(float));
                std::memcpy(r.vec.data(), decoded.data(), decoded.size());
                double s = 0; for (float x : r.vec) s += (double)x*x; r.norm = (float)std::sqrt(s);
            } else if (body.contains("vector")) {
                r.vec = body.at("vector").get<std::vector<float>>();
            }
            if (r.vec.empty()) throw std::runtime_error("no vector provided");
            const int dim = (int) r.vec.size();
            const std::string id = r.id;
            global_insight_registry().upsert(std::move(r));
            res->ok(json{{"ok", true}, {"insight_id", id}, {"dim", dim}});
        } catch (const std::exception & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        }
        return res;
    };

    this->post_insight_apply = [this](const server_http_req & req) {
        auto res = create_response();
        try {
            const json body = json::parse(req.body);
            std::vector<float> vec;
            int layer = -1;
            if (body.contains("insight_id")) {
                insight_record r;
                if (!global_insight_registry().get(body.at("insight_id").get<std::string>(), r)) {
                    throw std::runtime_error("unknown insight_id");
                }
                vec = r.vec;
                layer = body.value("layer", r.layer);
            } else if (body.contains("vector_b64")) {
                std::string decoded = base64::decode(body.at("vector_b64").get<std::string>());
                const float * sp = reinterpret_cast<const float *>(decoded.data());
                vec.assign(sp, sp + decoded.size() / sizeof(float));
                layer = body.at("layer").get<int>();
            } else if (body.contains("vectors")) {
                // multi-layer chain: [{"layer": l, "vector_b64": b64}, ...] summed
                // into ONE flat buffer, one cvec call over [lo, hi]. This is the
                // no-cancellation composition: all slots are trained/deployed as
                // a unit instead of summing independent boundaries afterwards.
                const int n_embd_m = llama_model_n_embd_inp(this->ctx_server.model_tgt);
                const int n_layer_m = llama_model_n_layer(this->ctx_server.model_tgt);
                std::vector<float> flatm((size_t) n_embd_m * (size_t) (n_layer_m - 1), 0.0f);
                int lo = n_layer_m, hi = -1;
                for (const auto & item : body.at("vectors")) {
                    const int il = item.at("layer").get<int>();
                    if (il < 1 || il >= n_layer_m) throw std::runtime_error("layer out of [1, n_layer) in vectors");
                    std::string decoded = base64::decode(item.at("vector_b64").get<std::string>());
                    const float * sp = reinterpret_cast<const float *>(decoded.data());
                    std::vector<float> v(sp, sp + decoded.size() / sizeof(float));
                    if ((int) v.size() != n_embd_m) throw std::runtime_error("vector dim != n_embd in vectors");
                    for (size_t k = 0; k < (size_t) n_embd_m; k++) {
                        flatm[(size_t) (il - 1) * (size_t) n_embd_m + k] += v[k];
                    }
                    lo = std::min(lo, il); hi = std::max(hi, il);
                }
                if (hi < 0) throw std::runtime_error("empty vectors list");
                const int err = llama_set_adapter_cvec(this->ctx_server.ctx_tgt, flatm.data(), flatm.size(), n_embd_m, lo, hi);
                if (err != 0) throw std::runtime_error("llama_set_adapter_cvec failed");
                res->ok(json{{"ok", true}, {"layers", json::array({lo, hi})}, {"n_embd", n_embd_m}, {"n_layer", n_layer_m}});
                return res;
            } else {
                vec = body.at("vector").get<std::vector<float>>();
                layer = body.at("layer").get<int>();
            }
            const int n_embd = llama_model_n_embd_inp(this->ctx_server.model_tgt);
            const int n_layer = llama_model_n_layer(this->ctx_server.model_tgt);
            if ((int) vec.size() != n_embd) throw std::runtime_error("vector dim != n_embd");
            if (layer < 1 || layer >= n_layer) throw std::runtime_error("layer out of [1, n_layer)");
            // llama_adapter_cvec::apply() reads layer il at offset (il-1)*n_embd from a
            // flat n_embd*(n_layer-1) buffer; a bare n_embd vector would only ever land on
            // layer 1 and every other layer would silently stay zero (observed: no-op).
            std::vector<float> flat((size_t) n_embd * (size_t) (n_layer - 1), 0.0f);
            std::memcpy(flat.data() + (size_t) (layer - 1) * (size_t) n_embd, vec.data(), (size_t) n_embd * sizeof(float));
            const int err = llama_set_adapter_cvec(this->ctx_server.ctx_tgt, flat.data(), flat.size(), n_embd, layer, layer);
            if (err != 0) throw std::runtime_error("llama_set_adapter_cvec failed");
            res->ok(json{{"ok", true}, {"layer", layer}, {"n_embd", n_embd}, {"n_layer", n_layer}});
        } catch (const std::exception & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        }
        return res;
    };

    this->post_insight_clear = [this](const server_http_req &) {
        auto res = create_response();
        llama_set_adapter_cvec(this->ctx_server.ctx_tgt, nullptr, 0, 0, 0, 0);
        res->ok(json{{"ok", true}});
        return res;
    };
}"""
p = p.replace(c, handlers, 1)
open("/tmp/opencode/figtree-furnace-build/tools/server/server-context.cpp", "w").write(p)

# ---- server-context.h ----
h = open("/tmp/opencode/figtree-furnace-build/tools/server/server-context.h").read()
d = """    server_http_context::handler_t get_lora_adapters;
    server_http_context::handler_t post_lora_adapters;
"""
assert d in h
nd = (
    d
    + """    server_http_context::handler_t get_insight_capabilities;
    server_http_context::handler_t post_insight_register;
    server_http_context::handler_t post_insight_apply;
    server_http_context::handler_t post_insight_clear;
"""
)
h = h.replace(d, nd, 1)
open("/tmp/opencode/figtree-furnace-build/tools/server/server-context.h", "w").write(h)

# ---- server.cpp ----
s = open("/tmp/opencode/figtree-furnace-build/tools/server/server.cpp").read()
e = """    ctx_http.get ("/health",                   ex_wrapper(routes.get_health)); // public endpoint (no API key check)"""
assert e in s
ne = """    ctx_http.get ("/insights/capabilities",    ex_wrapper(routes.get_insight_capabilities));
    ctx_http.post("/insights/register",        ex_wrapper(routes.post_insight_register));
    ctx_http.post("/insights/apply",           ex_wrapper(routes.post_insight_apply));
    ctx_http.post("/insights/clear",           ex_wrapper(routes.post_insight_clear));
    ctx_http.get ("/health",                   ex_wrapper(routes.get_health)); // public endpoint (no API key check)"""
s = s.replace(e, ne, 1)
open("/tmp/opencode/figtree-furnace-build/tools/server/server.cpp", "w").write(s)

print("ok")
