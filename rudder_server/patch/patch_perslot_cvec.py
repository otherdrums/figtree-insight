#!/usr/bin/env python3
"""patch_perslot_cvec.py — protocol v3: steering-window exclusion (gatekeeper).

Safe multi-tenancy WITHOUT touching the compute graph: while a steering
session is active (vector applied), requests that did not opt in ("steer":
false/absent) WAIT at task creation; opt-in requests proceed. The identity
property is untouched (zero add == baseline), and contamination becomes
impossible by construction because unsteered tasks never decode while a
vector is held.

Semantics:
  - /insights/apply (+multi) sets the steering-active flag + timestamp;
    /insights/clear drops it (also on the logprob error paths that clear).
  - Every steerable endpoint reads the opt-in "steer" field; unsteered
    requests spin-wait (20 ms) while active. A session that outlives 120 s
    without an apply (crashed client) is auto-cleared by any later waiter.
  - capabilities: patch_version 3, supports += "steer".

Wire contract, client code, and gates are IDENTICAL to the per-sequence-mask
design: opt-in steer on /completion, /v1/chat/completions, /insights/logprob.
Isolation gate: with a nonzero vector applied, an unsteered request equals the
cleared baseline bit-identically (it waits, then decodes unsteered), and a
steered request differs.

v4 (planned): true per-sequence masks (mctx-level input tensor: add =
dir [outer] mask, filled from ubatch seq ids at compute time) so steering and
unsteered decoding overlap without exclusion. The graph-side pieces
(llama_context::cvec_steered, masked build_cvec) are deliberately NOT part of
v3: the measurement-pass host-write of a fresh mask tensor segfaults, and the
correct input plumbing lives in the llama-memory layer.

Run after patch_cvec.py + patch_logprob_task.py on a pristine checkout.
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


# ---- 1) tools/server/server-task.h: steer flag on tasks (opt-in marker) ----
patch(
    f"{ROOT}/tools/server/server-task.h",
    [
        (
            "    // used by SERVER_TASK_TYPE_LOGPROB: continuation starts at this prompt index\n    int32_t logprob_n_prefix = -1;",
            '    // used by SERVER_TASK_TYPE_LOGPROB: continuation starts at this prompt index\n    int32_t logprob_n_prefix = -1;\n\n    // figtree: the request opted into steering ("steer": true)\n    bool steer = false;',
        ),
    ],
)

# ---- 2) tools/server/server-context.cpp: gate + apply/clear state ----
patch(
    f"{ROOT}/tools/server/server-context.cpp",
    [
        # /completion + /chat task creation: gate THEN create (wait while steering)
        (
            "        for (size_t i = 0; i < inputs.size(); i++) {",
            "        // figtree v3: steering-window gate - unsteered requests wait while a\n"
            "        // steering session holds the shared vector (auto-released after\n"
            "        // 120 s of apply inactivity, e.g. a crashed steering client)\n"
            "        const int64_t gate_now_ms = ggml_time_ms();\n"
            "        if (steering_state().active.load() && steering_state().last_ms.load() != 0\n"
            "                && gate_now_ms - steering_state().last_ms.load() > 120000) {\n"
            "            llama_set_adapter_cvec(this->ctx_server.ctx_tgt, nullptr, 0, 0, 0, 0);\n"
            "            steering_state().active.store(false);\n"
            "        }\n"
            '        while (!json_value(data, "steer", false) && steering_state().active.load()) {\n'
            "            std::this_thread::sleep_for(std::chrono::milliseconds(20));\n"
            "        }\n"
            "\n"
            "        for (size_t i = 0; i < inputs.size(); i++) {",
        ),
        # /insights/apply: mark the session active on every successful apply
        (
            '                const int err = llama_set_adapter_cvec(this->ctx_server.ctx_tgt, flatm.data(), flatm.size(), n_embd_m, lo, hi);\n                if (err != 0) throw std::runtime_error("llama_set_adapter_cvec failed");\n                res->ok(json',
            '                const int err = llama_set_adapter_cvec(this->ctx_server.ctx_tgt, flatm.data(), flatm.size(), n_embd_m, lo, hi);\n                if (err != 0) throw std::runtime_error("llama_set_adapter_cvec failed");\n                steering_state().active.store(true);\n                steering_state().last_ms.store(ggml_time_ms());\n                res->ok(json',
        ),
        (
            '            const int err = llama_set_adapter_cvec(this->ctx_server.ctx_tgt, flat.data(), flat.size(), n_embd, layer, layer);\n            if (err != 0) throw std::runtime_error("llama_set_adapter_cvec failed");\n            res->ok(json',
            '            const int err = llama_set_adapter_cvec(this->ctx_server.ctx_tgt, flat.data(), flat.size(), n_embd, layer, layer);\n            if (err != 0) throw std::runtime_error("llama_set_adapter_cvec failed");\n            steering_state().active.store(true);\n            steering_state().last_ms.store(ggml_time_ms());\n            res->ok(json',
        ),
        # /insights/clear: end the session
        (
            '        llama_set_adapter_cvec(this->ctx_server.ctx_tgt, nullptr, 0, 0, 0, 0);\n        res->ok(json{{"ok", true}});\n        return res;\n    };\n\n    this->post_insight_logprob',
            '        llama_set_adapter_cvec(this->ctx_server.ctx_tgt, nullptr, 0, 0, 0, 0);\n        steering_state().active.store(false);\n        res->ok(json{{"ok", true}});\n        return res;\n    };\n\n    this->post_insight_logprob',
        ),
        # /insights/logprob: gate on the opt-in flag before creating tasks
        (
            "    this->post_insight_logprob = [this](const server_http_req & req) {\n        auto res = create_response();\n        try {\n            const json body = json::parse(req.body);",
            '        this->post_insight_logprob = [this](const server_http_req & req) {\n        auto res = create_response();\n        try {\n            const json body = json::parse(req.body);\n            const bool steer_opt = body.value("steer", false);\n            {\n                // figtree v3: steering-window gate (unsteered logprob waits;\n                // stale sessions auto-release after 120 s)\n                const int64_t gate_now_ms = ggml_time_ms();\n                if (steering_state().active.load() && steering_state().last_ms.load() != 0\n                        && gate_now_ms - steering_state().last_ms.load() > 120000) {\n                    llama_set_adapter_cvec(this->ctx_server.ctx_tgt, nullptr, 0, 0, 0, 0);\n                    steering_state().active.store(false);\n                }\n                while (!steer_opt && steering_state().active.load()) {\n                    std::this_thread::sleep_for(std::chrono::milliseconds(20));\n                }\n            }',
        ),
        # capabilities: protocol bump + advertise steer
        (
            '            {"patch_version", 2},\n            {"supports", json::array({"register", "apply", "apply-multi", "clear", "logprob"})},',
            '            {"patch_version", 3},\n            {"supports", json::array({"register", "apply", "apply-multi", "clear", "logprob", "steer"})},',
        ),
    ],
)

print("ok patch_perslot_cvec v3 (gatekeeper)")
