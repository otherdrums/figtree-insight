#!/usr/bin/env python3
"""patch_perslot_cvec.py — protocol v3: per-sequence steering (safe multi-tenancy).

What changes (applied AFTER patch_cvec.py + patch_logprob_task.py on a
pristine checkout):

1. llama_context gains `std::unordered_set<llama_seq_id> cvec_steered`.
   When the set is NON-EMPTY the cvec add at the crystal layer is masked to
   the marked sequences only (ggml_out_prod(dir, mask)). An EMPTY set makes
   the vector inert: safe-by-default, no tenant can be contaminated, and v2
   clients cannot steer anything (v3 servers require the per-request opt-in).
2. Public API: llama_set_adapter_cvec_steer_seq(ctx, seq_id, on).
3. Server: HTTP requests opt in with "steer": true (read at task creation,
   both /completion(/chat) and /insights/logprob). The slot marks its sequence
   when a steered task starts (main processing thread) and unmarks on
   slot release and on /insights/clear — mark mutation therefore stays on the
   single slot-processing thread, race-free against graph builds.
4. capabilities: patch_version 2 -> 3, "supports" gains "steer".

Identity gate: zero vector + empty/irrelevant marks == bit-identical baseline
(the mask path adds out_prod(0...) = 0 rows; worst case exact zeros).
"""

import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/figtree-furnace-build"


def patch(path: str, edits: list[tuple[str, str]]) -> None:
    p = open(path).read()
    for i, (old, new) in enumerate(edits):
        if old not in p:
            raise SystemExit(f"{path}: edit #{i} anchor not found: {old[:80]!r}")
        p = p.replace(old, new, 1)
    open(path, "w").write(p)
    print(f"ok {path}")


# ---- 1) src/llama-context.h: include + member ----
patch(
    f"{ROOT}/src/llama-context.h",
    [
        (
            "#include <map>\n#include <vector>",
            "#include <map>\n#include <unordered_set>\n#include <vector>",
        ),
        (
            "    llama_adapter_cvec_ptr  cvec;\n    llama_adapter_loras_ptr loras;",
            "    llama_adapter_cvec_ptr  cvec;\n    llama_adapter_loras_ptr loras;\n\n"
            "    std::unordered_set<llama_seq_id> cvec_steered; // figtree: when non-empty, the cvec add is masked to these seq ids",
        ),
        (
            "    bool set_adapter_cvec(\n            const float * data,\n                 size_t   len,\n                int32_t   n_embd,\n                int32_t   il_start,\n                int32_t   il_end);\n",
            "    bool set_adapter_cvec(\n            const float * data,\n                 size_t   len,\n                int32_t   n_embd,\n                int32_t   il_start,\n                int32_t   il_end);\n\n"
            "    // figtree: mark/unmark a sequence id for cvec steering\n"
            "    void set_adapter_cvec_steer_seq(\n            llama_seq_id seq_id,\n            bool         on);\n",
        ),
    ],
)

# ---- 2) include/llama.h: public API ----
patch(
    f"{ROOT}/include/llama.h",
    [
        (
            """    LLAMA_API int32_t llama_set_adapter_cvec(
            struct llama_context * ctx,
                     const float * data,
                          size_t   len,
                         int32_t   n_embd,
                         int32_t   il_start,
                         int32_t   il_end);
""",
            """    LLAMA_API int32_t llama_set_adapter_cvec(
            struct llama_context * ctx,
                     const float * data,
                          size_t   len,
                         int32_t   n_embd,
                         int32_t   il_start,
                         int32_t   il_end);

    // figtree: mark/unmark a sequence id for cvec steering. With the set
    // non-empty, the control vector is added only to marked sequences
    // (empty set = vector inert; per-request opt-in via "steer").
    LLAMA_API void llama_set_adapter_cvec_steer_seq(
            struct llama_context * ctx,
                     llama_seq_id seq_id,
                     bool          on);
""",
        ),
    ],
)

# ---- 3) src/llama-context.cpp: wrapper + graph params ----
patch(
    f"{ROOT}/src/llama-context.cpp",
    [
        (
            """int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}
""",
            """int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

void llama_set_adapter_cvec_steer_seq(
        llama_context * ctx,
        llama_seq_id   seq_id,
        bool           on) {
    ctx->set_adapter_cvec_steer_seq(seq_id, on);
}
""",
        ),
        (
            "    sched_need_reserve = true;\n\n    return res;\n}\n",
            "    sched_need_reserve = true;\n\n    return res;\n}\n\n"
            "void llama_context::set_adapter_cvec_steer_seq(\n"
            "        llama_seq_id seq_id,\n"
            "        bool         on) {\n"
            "    if (on) {\n"
            "        cvec_steered.insert(seq_id);\n"
            "    } else {\n"
            "        cvec_steered.erase(seq_id);\n"
            "    }\n"
            "}\n",
        ),
        (
            "        /*.cvec        =*/ cvec.get(),\n",
            "        /*.cvec        =*/ cvec.get(),\n        /*.cvec_steered =*/ &cvec_steered,\n",
        ),
    ],
)

# ---- 4) src/llama-graph.h: params + context members ----
patch(
    f"{ROOT}/src/llama-graph.h",
    [
        (
            "    const llama_adapter_cvec     * cvec;\n    const llama_adapter_loras    * loras;\n    const llama_memory_context_i * mctx;",
            "    const llama_adapter_cvec     * cvec;\n    // figtree: per-seq mask pointer (llama_context::cvec_steered)\n    const std::unordered_set<llama_seq_id> * cvec_steered = nullptr;\n    const llama_adapter_loras    * loras;\n    const llama_memory_context_i * mctx;",
        ),
        (
            "    const llama_adapter_cvec     * cvec;\n    const llama_adapter_loras    * loras;\n    const llama_memory_context_i * mctx;\n    const llama_cross            * cross;\n    const llama_moe_cache        * moe_cache;\n\n    const llama_hadamard * hdmd;",
            "    const llama_adapter_cvec     * cvec;\n    // figtree: per-seq mask pointer (llama_context::cvec_steered)\n    const std::unordered_set<llama_seq_id> * cvec_steered = nullptr;\n    const llama_adapter_loras    * loras;\n    const llama_memory_context_i * mctx;\n    const llama_cross            * cross;\n    const llama_moe_cache        * moe_cache;\n\n    const llama_hadamard * hdmd;",
        ),
    ],
)

# ---- 5) src/llama-graph.cpp: ctor + masked build_cvec ----
patch(
    f"{ROOT}/src/llama-graph.cpp",
    [
        (
            "    cvec             (params.cvec),\n",
            "    cvec             (params.cvec),\n    cvec_steered    (params.cvec_steered),\n",
        ),
        (
            """ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    return cvec->apply_to(ctx0, cur, il);
}
""",
            """ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    ggml_tensor * dir = cvec->tensor_for(il);
    if (dir == nullptr || cvec_steered == nullptr || cvec_steered->empty()) {
        return cur;
    }

    // figtree: add the vector to MARKED sequences only (per-seq opt-in steer):
    //   add[embd, token] = dir[embd] * mask[token]
    ggml_tensor * mask = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, ubatch.n_tokens);
    ggml_set_f32(mask, 0.0f);
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        bool steered = false;
        for (int s = 0; s < ubatch.n_seq_id[i]; ++s) {
            if (cvec_steered->find(ubatch.seq_id[i][s]) != cvec_steered->end()) {
                steered = true;
                break;
            }
        }
        if (steered) {
            ggml_set_f32_1d(mask, i, 1.0f);
        }
    }

    return ggml_add(ctx0, cur, ggml_out_prod(ctx0, dir, mask));
}
""",
        ),
    ],
)

# ---- 6) tools/server/server-task.h: steer flag on tasks ----
patch(
    f"{ROOT}/tools/server/server-task.h",
    [
        (
            "    // used by SERVER_TASK_TYPE_LOGPROB: continuation starts at this prompt index\n    int32_t logprob_n_prefix = -1;",
            '    // used by SERVER_TASK_TYPE_LOGPROB: continuation starts at this prompt index\n    int32_t logprob_n_prefix = -1;\n\n    // figtree: when true, this task\'s sequences receive the active control vector (opt-in "steer")\n    bool steer = false;',
        ),
    ],
)

# ---- 7) tools/server/server-context.cpp: slot callback, marking, task creation, gates ----
patch(
    f"{ROOT}/tools/server/server-context.cpp",
    [
        # server_slot: steer callback member
        (
            "    llama_context * ctx_tgt = nullptr;\n    llama_context * ctx_dft = nullptr;",
            "    llama_context * ctx_tgt = nullptr;\n    llama_context * ctx_dft = nullptr;\n\n    std::function<void(llama_seq_id, bool)> steer_seq = nullptr; // figtree: cvec mark/unmark for this slot's seq",
        ),
        # release(): unmark on every release path
        (
            "    void release() {\n        if (is_processing()) {",
            "    void release() {\n        if (steer_seq) {\n            steer_seq(id, false);\n        }\n        if (is_processing()) {",
        ),
        # slot init: wire the callback to the shared ctx (mark mutation only ever
        # happens from the slot-processing thread: task start + release)
        (
            "        // initialize slots\n        for (int i = 0; i < params_base.n_parallel; i++) {\n            slots.emplace_back();\n        }",
            "        // initialize slots\n        for (int i = 0; i < params_base.n_parallel; i++) {\n            slots.emplace_back();\n        }\n\n        // figtree: per-seq steering callback (marks live on the shared ctx)\n        for (auto & slot : slots) {\n            slot.steer_seq = [this, ctx_ptr = this->ctx_server.ctx_tgt](llama_seq_id seq_id, bool on) {\n                llama_set_adapter_cvec_steer_seq(ctx_ptr, seq_id, on);\n            };\n        }",
        ),
        # task start: mark the slot's sequence when the task opted in
        (
            "        slot.task = std::make_unique<const server_task>(std::move(task));",
            "        slot.task = std::make_unique<const server_task>(std::move(task));\n        if (slot.task->steer && slot.steer_seq) {\n            slot.steer_seq(slot.id, true);\n        }",
        ),
        # /completion + /chat task creation: read the opt-in flag
        (
            '            task.id_slot = json_value(data, "id_slot", -1);',
            '            task.id_slot = json_value(data, "id_slot", -1);\n            task.steer    = json_value(data, "steer", false); // figtree',
        ),
        # /insights/logprob task creation: read the opt-in flag
        (
            "                task.logprob_n_prefix = (int32_t) task.tokens.size();",
            '                task.logprob_n_prefix = (int32_t) task.tokens.size();\n                task.steer = body.value("steer", false); // figtree',
        ),
        # /insights/clear: also drop all marks (belt and braces)
        (
            '        llama_set_adapter_cvec(this->ctx_server.ctx_tgt, nullptr, 0, 0, 0, 0);\n        res->ok(json{{"ok", true}});\n        return res;\n    };\n\n    this->post_insight_logprob',
            '        llama_set_adapter_cvec(this->ctx_server.ctx_tgt, nullptr, 0, 0, 0, 0);\n        for (auto & slot : this->slots) {\n            if (slot.steer_seq) {\n                slot.steer_seq(slot.id, false);\n            }\n        }\n        res->ok(json{{"ok", true}});\n        return res;\n    };\n\n    this->post_insight_logprob',
        ),
        # capabilities: protocol bump + advertise steer
        (
            '            {"patch_version", 2},\n            {"supports", json::array({"register", "apply", "apply-multi", "clear", "logprob"})},',
            '            {"patch_version", 3},\n            {"supports", json::array({"register", "apply", "apply-multi", "clear", "logprob", "steer"})},',
        ),
    ],
)

print("ok patch_perslot_cvec v3")
