# patch_logprob_task.py - add SERVER_TASK_TYPE_LOGPROB (dense teacher-forced reward)
# applies to the already-patched tree (insight overlay present)

ROOT = "/tmp/opencode/figtree-furnace-build"

# ---------- 1) tools/server/server-task.h ----------
p = open(f"{ROOT}/tools/server/server-task.h").read()

a = "    SERVER_TASK_TYPE_EMBEDDING,\n    SERVER_TASK_TYPE_RERANK,"
assert a in p
p = p.replace(
    a,
    "    SERVER_TASK_TYPE_EMBEDDING,\n    SERVER_TASK_TYPE_LOGPROB,\n    SERVER_TASK_TYPE_RERANK,",
    1,
)

b = """    // used by SERVER_TASK_TYPE_SET_LORA
    std::map<int, float> set_lora; // mapping adapter ID -> scale
"""
assert b in p
p = p.replace(
    b,
    b
    + """
    // used by SERVER_TASK_TYPE_LOGPROB: continuation starts at this prompt index
    int32_t logprob_n_prefix = -1;
""",
    1,
)

c = """            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                return true;
"""
assert c in p
# NOTE: LOGPROB deliberately does NOT set need_embd(); it flags logits only at
# the continuation positions via set_output in the prompt-done block (server-context.cpp).

d = """            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
                return true;
"""
assert d in p
p = p.replace(
    d,
    """            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_LOGPROB:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
                return true;
""",
    1,
)

e = """    bool is_stateless() const {
        return type == SERVER_TASK_TYPE_EMBEDDING || type == SERVER_TASK_TYPE_RERANK;
    }
"""
assert e in p
p = p.replace(
    e,
    """    bool is_stateless() const {
        return type == SERVER_TASK_TYPE_EMBEDDING || type == SERVER_TASK_TYPE_LOGPROB || type == SERVER_TASK_TYPE_RERANK;
    }
""",
    1,
)

f = """struct server_task_result_embd : server_task_result {"""
assert f in p
p = p.replace(
    f,
    """// teacher-forced logprob of a continuation (dense insight reward)
struct server_task_result_logprob : server_task_result {
    double  logprob  = 0.0;
    int32_t n_scored = 0;
    int32_t n_tokens = 0;
    std::vector<float> per_token;

    virtual json to_json() override;
};

struct server_task_result_embd : server_task_result {""",
    1,
)

open(f"{ROOT}/tools/server/server-task.h", "w").write(p)

# ---------- 2) tools/server/server-task.cpp ----------
p = open(f"{ROOT}/tools/server/server-task.cpp").read()
g = """json server_task_result_rerank::to_json() {
    return json {
        {"index",            index},
        {"score",            score},
        {"tokens_evaluated", n_tokens},
    };
}
"""
assert g in p
p = p.replace(
    g,
    g
    + """
//
// server_task_result_logprob
//
json server_task_result_logprob::to_json() {
    return json {
        {"index",    index},
        {"logprob",  logprob},
        {"n_scored",  n_scored},
        {"per_token", per_token},
    };
}
""",
    1,
)
open(f"{ROOT}/tools/server/server-task.cpp", "w").write(p)

# ---------- 3) tools/server/server-context.h ----------
p = open(f"{ROOT}/tools/server/server-context.h").read()
h = """    server_http_context::handler_t post_insight_apply;
    server_http_context::handler_t post_insight_clear;
"""
assert h in p
p = p.replace(h, h + "    server_http_context::handler_t post_insight_logprob;\n", 1)
open(f"{ROOT}/tools/server/server-context.h", "w").write(p)

# ---------- 4) tools/server/server-context.cpp ----------
p = open(f"{ROOT}/tools/server/server-context.cpp").read()

# 4a) output-limit constant + bump (logprob needs one logits row per scored token)
aa = "static common_speculative_output_limits server_output_limits(const common_params & params) {"
assert aa in p
p = p.replace(
    aa,
    """// figtree-insight: max logits rows the /insights/logprob task may request
constexpr int32_t FIGTREE_LOGPROB_MAX_OUTPUTS = 1024;

static common_speculative_output_limits server_output_limits(const common_params & params) {""",
    1,
)

ab = """    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}"""
assert ab in p
p = p.replace(
    ab,
    """    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);

    // figtree-insight: /insights/logprob scores a teacher-forced continuation,
    // requesting one logits row per scored token (like embedding mode, but capped).
    result.total = std::max<int32_t>(result.total, FIGTREE_LOGPROB_MAX_OUTPUTS);

    return result;
}""",
    1,
)

# 4b) slot-launch dispatch in process_single_task (missing case => task dropped)
ac = """            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:"""
assert ac in p
p = p.replace(
    ac,
    """            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_LOGPROB:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:""",
    1,
)

# 4c) flag logits only at the continuation positions (prompt-done block)
ad = """                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }
"""
assert ad in p
p = p.replace(
    ad,
    ad
    + """
                        // figtree-insight: logits only for the continuation positions
                        if (slot.task->type == SERVER_TASK_TYPE_LOGPROB) {
                            const int n_prefix = slot.task->logprob_n_prefix;
                            const int n_total  = slot.task->n_tokens();
                            if (n_prefix >= 1) {
                                for (int pos = n_prefix - 1; pos <= n_total - 2; pos++) {
                                    const int idx = batch.size() - slot.task->n_tokens() + pos;
                                    if (idx >= 0 && idx < batch.size()) {
                                        batch.set_output(idx, true);
                                    }
                                }
                            }
                        }
""",
    1,
)

open(f"{ROOT}/tools/server/server-context.cpp", "w").write(p)

# 4a) send_logprob after send_embedding
i = """        SLT_DBG(slot, "%s", "sending embeddings\\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {"""
assert i in p
send_logprob = """        SLT_DBG(slot, "%s", "sending embeddings\\n");

        queue_results.send(std::move(res));
    }

    void send_logprob(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_logprob>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const int n_prefix = slot.task->logprob_n_prefix;
        const int n_total  = slot.task->n_tokens();
        const int n_cont   = n_total - n_prefix;

        if (n_prefix < 0 || n_cont <= 0) {
            queue_results.send(std::move(res));
            return;
        }

        const int n_vocab = llama_vocab_n_tokens(vocab);
        const llama_tokens & task_tokens = slot.task->tokens.get_tokens();

        double total = 0.0;
        int n_scored = 0;
        for (int i = 0; i < batch.size(); ++i) {
            const auto & t = batch.tokens[i];
            if (!t.output || t.seq_id != slot.id) {
                continue;
            }
            const llama_pos pos = t.pos[0];
            if (pos < n_prefix - 1 || pos > n_total - 2) {
                continue;
            }
            const float * logits = llama_get_logits_ith(slot.ctx_tgt, i);
            if (logits == nullptr) {
                continue;
            }
            const int target = task_tokens[pos + 1];

            float maxl = logits[0];
            for (int v = 1; v < n_vocab; v++) {
                if (logits[v] > maxl) maxl = logits[v];
            }
            double sum = 0.0;
            for (int v = 0; v < n_vocab; v++) {
                sum += (double) expf((float) (logits[v] - maxl));
            }
            const double lp = (double) (logits[target] - maxl) - std::log(sum);
            total += lp;
            res->per_token.push_back((float) lp);
            n_scored++;
        }
        res->logprob  = total;
        res->n_scored = n_scored;
        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {"""
p = p.replace(i, send_logprob, 1)

# 4b) DONE_PROMPT dispatch
j = """                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }
"""
assert j in p
p = p.replace(
    j,
    j
    + """                if (slot.task->type == SERVER_TASK_TYPE_LOGPROB) {
                    send_logprob(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }
""",
    1,
)

# 4c) handler at end of init_routes
k = """    this->post_insight_clear = [this](const server_http_req &) {
        auto res = create_response();
        llama_set_adapter_cvec(this->ctx_server.ctx_tgt, nullptr, 0, 0, 0, 0);
        steering_state().active.store(false);
        res->ok(json{{"ok", true}});
        return res;
    };
}"""
assert k in p
handler = """    this->post_insight_clear = [this](const server_http_req &) {
        auto res = create_response();
        llama_set_adapter_cvec(this->ctx_server.ctx_tgt, nullptr, 0, 0, 0, 0);
        steering_state().active.store(false);
        res->ok(json{{"ok", true}});
        return res;
    };

    this->post_insight_logprob = [this](const server_http_req & req) {
        auto res = create_response();
        try {
            const json body = json::parse(req.body);
            std::vector<std::pair<std::string, std::string>> pairs;
            if (body.contains("pairs")) {
                for (const auto & p : body.at("pairs")) {
                    pairs.emplace_back(p.at("prompt").get<std::string>(), p.at("continuation").get<std::string>());
                }
            } else {
                pairs.emplace_back(body.at("prompt").get<std::string>(), body.at("continuation").get<std::string>());
            }

            const llama_vocab * vocab = this->ctx_server.vocab;
            auto & rd = res->rd;

            std::vector<server_task> tasks;
            for (size_t pi = 0; pi < pairs.size(); pi++) {
                llama_tokens ptok = tokenize_mixed(vocab, json(pairs[pi].first), true, true);
                llama_tokens ctok = tokenize_mixed(vocab, json(pairs[pi].second), false, true);
                if (ptok.empty()) {
                    res->error(format_error_response("prompt tokenizes to zero tokens", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                if (ctok.empty()) {
                    res->error(format_error_response("continuation tokenizes to zero tokens", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                if ((int) ctok.size() > FIGTREE_LOGPROB_MAX_OUTPUTS - 32) {
                    res->error(format_error_response("continuation too long (max 992 tokens)", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                server_task task = server_task(SERVER_TASK_TYPE_LOGPROB);
                task.id = rd.get_new_id();
                task.index = pi;
                for (auto t : ptok) task.tokens.push_back(t);
                task.logprob_n_prefix = (int32_t) task.tokens.size();
                for (auto t : ctok) task.tokens.push_back(t);
                tasks.push_back(std::move(task));
            }

            rd.post_tasks(std::move(tasks));
            auto all_results = rd.wait_for_all(req.should_stop);
            if (all_results.is_terminated) {
                return res;
            } else if (all_results.error) {
                res->error(all_results.error->to_json());
                return res;
            }

            json out = json::array();
            for (auto & r : all_results.results) {
                auto * lr = dynamic_cast<server_task_result_logprob *>(r.get());
                GGML_ASSERT(lr != nullptr);
                out.push_back(lr->to_json());
            }
            res->ok(json{{"logprobs", out}});
        } catch (const std::exception & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_SERVER));
        }
        return res;
    };
}"""
p = p.replace(k, handler, 1)

open(f"{ROOT}/tools/server/server-context.cpp", "w").write(p)

# ---------- 5) tools/server/server.cpp ----------
p = open(f"{ROOT}/tools/server/server.cpp").read()
m = """    ctx_http.post("/insights/apply",           ex_wrapper(routes.post_insight_apply));
    ctx_http.post("/insights/clear",           ex_wrapper(routes.post_insight_clear));"""
assert m in p
p = p.replace(
    m,
    m + '\n    ctx_http.post("/insights/logprob",        ex_wrapper(routes.post_insight_logprob));',
    1,
)
open(f"{ROOT}/tools/server/server.cpp", "w").write(p)

# ---------- 6) capabilities advertise logprob ----------
p = open(f"{ROOT}/tools/server/server-context.cpp").read()
q = '{"supports", json::array({"register", "apply", "apply-multi", "clear"})},'
assert q in p
p = p.replace(
    q, '{"supports", json::array({"register", "apply", "apply-multi", "clear", "logprob"})},', 1
)
open(f"{ROOT}/tools/server/server-context.cpp", "w").write(p)

print("all anchors ok")
