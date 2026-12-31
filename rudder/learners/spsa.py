from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from ..backends.llama_cpp_http import InsightServerClient
from bench.runner import load_tasks, run_task

SYSTEM = (
    "You write correct, minimal C programs. "
    "Return only the full C source code in a single ```c block. No explanation."
)


def chat_prompt_for(task) -> str:
    """Render the chat prompt prefix the model actually conditions on (ChatML family).

    Empirically matched to this server's Qwen4 template:
      - special-token markers (<|im_start|> etc.; the endpoint tokenizes with
        parse_special=true),
      - NO trailing newline after the assistant marker (a trailing "\n" makes the
        model assign the correct first token ~30 nats less probability),
      - generation starts right after "<|im_start|>assistant".
    """
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{task.prompt}<|im_end|>\n"
        "<|im_start|>assistant"
    )


def gold_continuation(task) -> str:
    """The assistant turn the model is trained/asked to produce: the fenced code block."""
    return "```c\n" + task.gold_solution + "\n```"


def apply_insight(client, insight, layers):
    """Apply a flat boundary spanning `layers` (single layer or multi-layer chain)."""
    flat = np.asarray(insight, dtype=np.float32).reshape(-1)
    if len(layers) == 1:
        client.apply(vector=flat, layer=layers[0])
    else:
        client.apply_chain(flat, list(layers))


def reward_sparse(task, client, model, insight, layers, seed=0):
    """Sparse reward: fraction of hidden tests passed on a one-turn generation."""
    apply_insight(client, insight, layers)
    try:
        r = run_task(
            task,
            endpoint=client.endpoint,
            model=model,
            mode="treatment",
            max_turns=1,
            temperature=0.0,
            max_tokens=1024,
            seed=seed,
        )
    finally:
        client.clear()
    if r.tests_total == 0:
        return 1.0 if r.success else 0.0
    return (r.tests_passed or 0) / r.tests_total


def _shape(per: list[float], shape: str) -> float:
    if not per:
        return -100.0
    if shape == "min":
        return float(min(per))
    if shape == "worst":
        k = max(1, len(per) // 10)
        worst = sorted(per)[:k]
        return float(np.mean(worst))
    return float(np.mean(per))


def reward_dense(task, client, model, insight, layers, shape="mean"):
    """Dense reward: teacher-forced logprob of the gold solution, shaped.

    Smooth in the boundary vector (logits -> logsoftmax), so SPSA gets a real
    gradient even where every sampled completion fails (unlike the sparse reward).

    shape:
      "mean"  - mean per-token logprob (swamped by already-certain tokens)
      "worst" - mean of the worst 10% of tokens (targets what the model gets wrong)
      "min"   - the single worst token (max-loss token; sharpest failing-token signal)
    """
    apply_insight(client, insight, layers)
    try:
        r = client.logprob(
            pairs=[{"prompt": chat_prompt_for(task), "continuation": gold_continuation(task)}]
        )
        lp = r["logprobs"][0]
        per = lp.get("per_token") or []
        return _shape(per, shape)
    finally:
        client.clear()


def contrast_for(task, bad_continuations, shape, max_bad=2):
    """Contrastive reward fn: shaped gold logprob minus the mean shaped logprob
    of recorded FAILING responses (the model's own from a stock run, or retrieved
    from related tasks in the graph). Pushing gold up while suppressing the
    records - figtree-delta refinement applied to failure records."""

    def fn(t, client, model, insight, layers):
        bads = (bad_continuations.get(t.id) or [])[:max_bad]
        if not bads:
            return reward_dense(t, client, model, insight, layers, shape=shape)
        apply_insight(client, insight, layers)
        try:
            pairs = [{"prompt": chat_prompt_for(t), "continuation": gold_continuation(t)}]
            pairs += [{"prompt": chat_prompt_for(t), "continuation": b} for b in bads]
            r = client.logprob(pairs=pairs)
            g = _shape(r["logprobs"][0].get("per_token") or [], shape)
            bs = [_shape(lp.get("per_token") or [], shape) for lp in r["logprobs"][1:]]
            return g - float(np.mean(bs))
        finally:
            client.clear()

    return fn


def extract_bad_continuations(bad_dir, train_ids, bad_seeds, max_per_task=3):
    """task_id -> list of distinct failing raw response_texts found in a stock run's events."""
    import glob

    bad: dict[str, list[str]] = {}
    for seed in bad_seeds:
        for path in glob.glob(f"{bad_dir}/seed_{seed}/events.jsonl"):
            for line in open(path):
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tid = ev.get("task_id")
                if tid not in train_ids:
                    continue
                if ev.get("failure_mode") in (
                    "compile_error",
                    "wrong_output",
                    "runtime_fail",
                    "empty_response",
                ):
                    resp = (ev.get("turns") or [{}])[-1].get("response_text") or ""
                    if resp.strip():
                        lst = bad.setdefault(tid, [])
                        if resp not in lst and len(lst) < max_per_task:
                            lst.append(resp)
    return bad


def load_bad_file(path, bad: dict[str, list[str]], max_per_task=3):
    """Merge a JSONL of {"task_id", "continuation"} rows (graph-retrieved records)."""
    for line in open(path):
        row = json.loads(line)
        tid, cont = row["task_id"], row["continuation"]
        if not cont.strip():
            continue
        lst = bad.setdefault(tid, [])
        if cont not in lst and len(lst) < max_per_task:
            lst.append(cont)
    return bad


def parse_layer_owns(spec, layers):
    """Parse --layer-owns "task_id:layer,..." into {task_id: [owned layers...]}.

    Used by joint multi-task runs so each member task's SPSA gradient updates
    only the slices of the layers it claims (tasks not listed own every layer;
    their mask stays all ones). Raises SystemExit with a clear message on
    malformed entries or layers that are not part of the trained boundary.
    """
    owns: dict[str, list[int]] = {}
    if not spec:
        return owns
    for entry in spec.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" not in entry:
            raise SystemExit(
                f"--layer-owns entry {entry!r}: expected task_id:layer "
                "(e.g. hard09_dedupe_sorted:24)"
            )
        tid, lspec = entry.split(":", 1)
        tid, lspec = tid.strip(), lspec.strip()
        if not tid or not lspec:
            raise SystemExit(f"--layer-owns entry {entry!r}: expected task_id:layer")
        try:
            layer = int(lspec)
        except ValueError:
            raise SystemExit(f"--layer-owns entry {entry!r}: layer {lspec!r} is not an integer")
        if layer not in layers:
            raise SystemExit(
                f"--layer-owns: layer {layer} (claimed by task {tid!r}) is not in --layers {layers}"
            )
        lst = owns.setdefault(tid, [])
        if layer not in lst:
            lst.append(layer)
    return owns


def build_layer_masks(owns, tasks, layers, dim, dim_total):
    """task.id -> flat float32 mask over dim_total (1.0 on the task's owned slices).

    owns: {task_id: [layers...]} from parse_layer_owns; a task absent from owns
    gets an all-ones mask (backward-compatible default). Flat index i*dim:(i+1)*dim
    corresponds to layers[i], each slice holding dim (n_embd) floats.
    """
    layer_index = {L: i for i, L in enumerate(layers)}
    masks: dict[str, np.ndarray] = {}
    for t in tasks:
        owned = owns.get(t.id)
        mask = np.ones(dim_total, dtype=np.float32)
        if owned is not None:
            mask = np.zeros(dim_total, dtype=np.float32)
            for L in owned:
                i = layer_index[L]
                mask[i * dim : (i + 1) * dim] = 1.0
        masks[t.id] = mask
    return masks


def aggregate_spsa_grad(d, delta, rps, rms, weights, masks):
    """Per-task masked SPSA gradient: sum_t w_t * (rp_t - rm_t) / (2*delta) * d * mask_t.

    rps/rms/weights/masks: parallel sequences over the train tasks (per-task
    plus/minus rewards in train order, NORMALIZED task weights, flat masks
    shaped like d - for rank>0 pass masks pre-projected through the basis).

    With normalized weights and all-one masks this reduces exactly to the
    historical aggregate: the weighted-mean finite difference times d. With
    partial ownership each flat slice then carries only its owners'
    contributions, so a slice's step is scaled by the summed (normalized)
    weight of its owners; --lr may need raising by roughly that factor's
    inverse to match single-task step sizes. No mask-mass rescaling is applied.
    """
    grad = np.zeros(d.shape, dtype=np.float32)
    for rp_t, rm_t, wt, mask in zip(rps, rms, weights, masks):
        grad += (wt * (rp_t - rm_t) / (2.0 * delta)) * (d * mask)
    return grad.astype(np.float32)


def evaluate_detail(tasks, client, model, insight, layers, reward_fn, weights=None):
    """Weighted mean reward plus per-task detail, used by the SPSA main loop.

    Returns (mean, per_task_rewards_in_train_order, passed, n); the per-task
    list feeds the per-task (layer-owned) gradient aggregation.
    """
    rewards = []
    ws = []
    passed = 0
    for t in tasks:
        rw = reward_fn(t, client, model, insight, layers)
        rewards.append(rw)
        ws.append(weights.get(t.id, 1.0) if weights else 1.0)
        if reward_fn is reward_sparse and rw >= 1.0:
            passed += 1
    total = float(sum(ws)) or 1.0
    return (
        float(np.sum([r * w for r, w in zip(rewards, ws)]) / total),
        rewards,
        passed,
        len(tasks),
    )


def evaluate(tasks, client, model, insight, layers, reward_fn, weights=None):
    """Mean (optionally weighted) reward over tasks; for the sparse fn also returns pass count."""
    mean, _rewards, passed, n = evaluate_detail(
        tasks, client, model, insight, layers, reward_fn, weights
    )
    return mean, passed, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--train-ids", required=True, help="comma-separated task ids for training")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument(
        "--layers",
        default=None,
        help="comma list of crystal layers for a JOINT multi-layer boundary "
        "(e.g. 12,24,36). The SPSA vector spans all listed layers and is applied "
        "as one chain via the server's multi-layer apply - trained as a unit so "
        "it cannot cancel. Overrides --layer.",
    )
    ap.add_argument("--reward", choices=["dense", "sparse"], default="dense")
    ap.add_argument(
        "--reward-shape",
        choices=["mean", "worst", "min"],
        default="mean",
        help="dense-reward shaping (worst = mean of worst 10%% of tokens)",
    )
    ap.add_argument(
        "--bad-dir",
        default=None,
        help="stock run dir (seed_*/events.jsonl) whose failing responses become "
        "contrast targets: reward = shaped(gold) - shaped(model's own fail)",
    )
    ap.add_argument(
        "--bad-file",
        default=None,
        help='JSONL of {"task_id", "continuation"} rows: additional contrast targets, '
        "e.g. failure records retrieved from the shared insight pool",
    )
    ap.add_argument(
        "--bad-seeds",
        default="730608542",
        help="comma-separated seeds scanned for failing responses in --bad-dir",
    )
    ap.add_argument(
        "--init",
        default=None,
        help="npy vector to resume SPSA from (delta-only under a --base, else full)",
    )
    ap.add_argument("--iterations", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=0, help="SPSA subspace rank (0 = full dim)")
    ap.add_argument(
        "--base",
        default=None,
        help="comma-separated list of path[:coeff] to npy boundaries loaded and "
        "applied ALWAYS during training; SPSA then learns a residual delta on top "
        "of the base composition (figtree chained-refinement node).",
    )
    ap.add_argument(
        "--task-weights",
        default=None,
        help="comma list id:weight (e.g. hard11_lru2:3) to balance members of a "
        "joint multi-task objective so one task's gradient doesn't drown the rest",
    )
    ap.add_argument(
        "--layer-owns",
        default=None,
        help="comma list of task_id:layer entries allocating chain layers to "
        "member tasks of a JOINT multi-task run, e.g. "
        "hard09_dedupe_sorted:24,hard11_lru2:36. Each task's SPSA gradient then "
        "updates only the slices of its owned layers (one entry per task:layer "
        "pair; repeat a task id to claim several layers); tasks not listed own "
        "ALL layers (default mask = ones). Every listed layer must be in --layers.",
    )
    ap.add_argument(
        "--freeze",
        default=None,
        help="comma list of train task ids whose slices stay FROZEN at their "
        "--init value (staged refinement: their gradient mask is zeroed but "
        "they are still evaluated and logged - measures how much the active "
        "task's updates disturb them)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--ckpt-every",
        type=int,
        default=0,
        help="save a resume checkpoint (full insight vector) every N iters "
        "(0=off; resume with --init <out>.ckpt.npy and the same --seed; exact "
        "for ranked runs because the subspace basis is seed-deterministic)",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="per-request HTTP timeout (s); raise it when the server is shared with long jobs",
    )
    ap.add_argument("--norm-cap", type=float, default=8.0)
    ap.add_argument("--tag", default="", help="Technique label for experiment tracking")
    ap.add_argument(
        "--log", default=None, help="JSONL path for per-iteration stats (flushed each iter)"
    )
    ap.add_argument(
        "--checkpoint-pass",
        action="store_true",
        help="final one-turn pass-rate eval on train tasks",
    )
    ap.add_argument("--out", default="insight.npy")
    args = ap.parse_args()

    log_path = Path(args.log) if args.log else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    client = InsightServerClient(args.endpoint, timeout=args.timeout)
    model = args.model
    caps = client.capabilities()
    dim = caps.get("n_embd", 2048)
    if args.layers:
        layers = [int(x) for x in args.layers.split(",") if x.strip()]
        if len(set(layers)) != len(layers):
            raise SystemExit("--layers must have distinct indices")
    else:
        layers = [args.layer or caps.get("crystal_layer_default", 24)]
    dim_total = dim * len(layers)
    print(json.dumps({"dim": dim, "layers": layers, "dim_total": dim_total, "caps": caps}))
    layer_owns = parse_layer_owns(args.layer_owns, layers)
    freeze_ids = {x.strip() for x in (args.freeze or "").split(",") if x.strip()}

    tasks = load_tasks(args.tasks)
    train_ids = {x.strip() for x in args.train_ids.split(",") if x.strip()}
    train = [t for t in tasks if t.id in train_ids]
    heldout = [t for t in tasks if t.id not in train_ids]
    task_weights: dict[str, float] = {}
    if args.task_weights:
        for spec in args.task_weights.split(","):
            spec = spec.strip()
            if ":" in spec:
                tid, w = spec.split(":", 1)
                task_weights[tid.strip()] = float(w)
    print(
        f"train={[t.id for t in train]} heldout={[t.id for t in heldout]} weights={task_weights or 'uniform'}"
    )
    if layer_owns:
        print(json.dumps({"layer_owns": layer_owns}))
    # per-task ownership masks over the flat chain vector (all ones unless the
    # task claims layers via --layer-owns); weights normalized once so that
    # all-one masks reproduce the historical weighted-mean aggregate exactly
    masks = build_layer_masks(layer_owns, train, layers, dim, dim_total)
    # --freeze: staged refinement - a frozen task's slice contributes nothing to
    # the gradient (it stays at its --init value) but is still evaluated and
    # logged, which measures how much the active task's updates disturb it.
    if freeze_ids:
        for t in train:
            if t.id in freeze_ids:
                masks[t.id] = np.zeros(dim_total, dtype=np.float32)
        print(json.dumps({"frozen": sorted(freeze_ids)}))
    w_sum = float(sum(task_weights.get(t.id, 1.0) for t in train)) or 1.0
    own_weights = [task_weights.get(t.id, 1.0) / w_sum for t in train]

    reward_fn = (
        reward_sparse if args.reward == "sparse" else partial(reward_dense, shape=args.reward_shape)
    )
    if args.reward == "dense" and (args.bad_dir or args.bad_file):
        bad_cont: dict[str, list[str]] = {}
        if args.bad_dir:
            bad_cont = extract_bad_continuations(
                args.bad_dir, train_ids, [s.strip() for s in args.bad_seeds.split(",") if s.strip()]
            )
        if args.bad_file:
            load_bad_file(args.bad_file, bad_cont)
        print(json.dumps({"contrast_targets": {k: len(v) for k, v in sorted(bad_cont.items())}}))
        reward_fn = contrast_for(None, bad_cont, args.reward_shape)

    rng = np.random.default_rng(args.seed)

    # optional low-rank subspace: optimize w in R^rank, boundary = B @ w.
    # In 2048 dims a random SPSA direction captures only ~1/sqrt(2048) of the
    # true gradient; in a rank-k subspace that improves to ~1/sqrt(k).
    if args.rank and args.rank > 0:
        B = rng.standard_normal((dim_total, args.rank)).astype(np.float32)
        # QR-orthonormalize so the subspace basis is uncorrelated (SPSA probes
        # every direction with equal norm)
        B, _ = np.linalg.qr(B, mode="reduced")
        B = B.astype(np.float32)
        w = np.zeros(args.rank, dtype=np.float32)

        def make_delta(wv: np.ndarray) -> np.ndarray:
            return (B @ wv).astype(np.float32)

        pert_dim = args.rank
    else:
        w = np.zeros(dim_total, dtype=np.float32)

        def make_delta(wv: np.ndarray) -> np.ndarray:
            return wv.astype(np.float32)

        pert_dim = dim_total

    # Optional chained-refinement base: SPSA trains a residual delta on top of a
    # fixed composition of already-trained boundaries (figtree graph edge).
    # insight = base + delta; the base is applied on every evaluation.
    base_vec = np.zeros(dim_total, dtype=np.float32)
    base_parts: list[tuple[str, float]] = []
    if args.base:
        for spec in args.base.split(","):
            spec = spec.strip()
            if not spec:
                continue
            coeff = 1.0
            if ":" in spec:
                path, coeff_s = spec.split(":", 1)
                coeff = float(coeff_s)
            else:
                path = spec
            v = np.load(path).astype(np.float32).reshape(-1)
            if v.size != dim_total:
                raise SystemExit(
                    f"--base {path}: dim {v.size} != chain dim {dim_total} (layers {layers})"
                )
            base_vec = base_vec + coeff * v
            base_parts.append((path, coeff))
        print(
            json.dumps(
                {
                    "base_parts": [[p, c] for p, c in base_parts],
                    "base_norm": round(float(np.linalg.norm(base_vec)), 3),
                }
            )
        )

    def make_insight(wv: np.ndarray) -> np.ndarray:
        return (base_vec + make_delta(wv)).astype(np.float32)

    # resume support: --init carries the previously trained DELTA (or full
    # vector when no --base); projected into the SPSA subspace when ranked
    if args.init:
        init_vec = np.load(args.init).astype(np.float32).reshape(-1)
        if init_vec.size == pert_dim:
            w = init_vec.copy()
        elif init_vec.size == dim_total:
            w = (B.T @ init_vec).astype(np.float32) if args.rank else init_vec.copy()
            if args.rank:
                w = w[: args.rank].astype(np.float32)
        else:
            raise SystemExit(
                f"--init dim {init_vec.size} matches neither subspace {pert_dim} nor chain {dim_total}"
            )
        print(json.dumps({"resumed_from": args.init, "w_norm": round(float(np.linalg.norm(w)), 3)}))

    insight = make_insight(w)

    best = (insight.copy(), -float("inf"))
    # per-task best candidates (only under --layer-owns, where the weighted-mean
    # best can freeze on an early iterate while a member task keeps improving)
    best_per_task: dict[str, tuple[np.ndarray, float]] = {}
    if layer_owns:
        best_per_task = {t.id: (insight.copy(), -float("inf")) for t in train}
    for it in range(args.iterations):
        d = rng.standard_normal(pert_dim).astype(np.float32)
        d /= np.linalg.norm(d) + 1e-9
        rp, rp_list, _, _ = evaluate_detail(
            train, client, model, make_insight(w + args.delta * d), layers, reward_fn, task_weights
        )
        rm, rm_list, _, _ = evaluate_detail(
            train, client, model, make_insight(w - args.delta * d), layers, reward_fn, task_weights
        )
        # per-task gradient g_t = (rp_t - rm_t) / (2*delta) * d, masked to the
        # slices of the layers t owns: a task's gradient only moves its own
        # layers, so the dominant task can no longer drown the others
        pert_masks = []
        for t in train:
            m = masks[t.id]
            if args.rank:
                # a rank subspace mixes the layer slices; projecting the
                # ownership mask through the basis is an approximation of
                # slice-local updates (exact would be B.T @ (mask * (B @ d)))
                m = (B.T @ m).astype(np.float32)
            pert_masks.append(m)
        grad = aggregate_spsa_grad(d, args.delta, rp_list, rm_list, own_weights, pert_masks)
        if layer_owns:
            # rewards rp/rm were read on the PRE-update w: capture candidates first
            cand_plus = make_insight(w + args.delta * d)
            cand_minus = make_insight(w - args.delta * d)
            for i, t in enumerate(train):
                for cand, r in ((cand_plus, rp_list[i]), (cand_minus, rm_list[i])):
                    if r > best_per_task[t.id][1]:
                        best_per_task[t.id] = (cand.copy(), r)
        w = w + args.lr * grad
        w = w.astype(np.float32)
        n = np.linalg.norm(w)
        if n > args.norm_cap:
            w *= args.norm_cap / n
        insight = make_insight(w)
        if args.ckpt_every and (it + 1) % args.ckpt_every == 0:
            ck = args.out + ".ckpt.npy"
            np.save(ck, insight)
            print(json.dumps({"ckpt": ck, "iter": it}))
        r_cur = evaluate(train, client, model, insight, layers, reward_fn, task_weights)[0]
        if r_cur > best[1]:
            best = (insight.copy(), r_cur)
        rec = {
            "iter": it,
            "r_plus": round(rp, 4),
            "r_minus": round(rm, 4),
            "r_plus_per_task": {t.id: round(rt, 4) for t, rt in zip(train, rp_list)},
            "r_minus_per_task": {t.id: round(rt, 4) for t, rt in zip(train, rm_list)},
            "layer_owns": layer_owns,
            "r_cur": round(r_cur, 4),
            "best": round(best[1], 4),
            "norm": round(float(np.linalg.norm(insight)), 2),
            "delta_norm": round(float(np.linalg.norm(make_delta(w))), 4),
            "slice_norms": [
                round(float(np.linalg.norm(make_delta(w)[i * dim : (i + 1) * dim])), 4)
                for i in range(len(layers))
            ],
            "base_norm": round(float(np.linalg.norm(base_vec)), 4),
            "rank": args.rank,
            "layers": layers,
            "tag": args.tag,
        }
        print(json.dumps(rec))
        if log_path:
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    insight, r_best = best
    np.save(args.out, insight)
    if args.base:
        delta_path = args.out.replace(".npy", "-delta.npy")
        np.save(delta_path, insight - base_vec)
        print(json.dumps({"saved_delta": delta_path}))
    print(
        json.dumps(
            {
                "saved": args.out,
                "layers": layers,
                "train_reward": r_best,
                "norm": float(np.linalg.norm(insight)),
            }
        )
    )
    if layer_owns:
        saved_per = {}
        for tid, (vec, r) in best_per_task.items():
            p = args.out.replace(".npy", f"-best-{tid}.npy")
            np.save(p, vec)
            saved_per[tid] = {"path": p, "reward": round(float(r), 4)}
        print(json.dumps({"saved_per_task_best": saved_per}))

    if args.checkpoint_pass:
        pr = evaluate(train, client, model, insight, layers, reward_sparse, task_weights)
        print(json.dumps({"train_pass_one_turn": f"{pr[1]}/{pr[2]}"}))
        hr = evaluate(heldout, client, model, insight, layers, reward_sparse, task_weights)
        print(json.dumps({"heldout_pass_one_turn": f"{hr[1]}/{hr[2]}"}))


if __name__ == "__main__":
    main()
