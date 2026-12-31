"""rudder.backends.hf — implementation #2 of the engine contract.

A local transformers backend with the same public surface as
`InsightServerClient` (capabilities / register / apply / apply_chain / clear /
logprob / completion), so learners and benches drop it in where an HTTP
endpoint was passed.

Semantics
---------
- Residual injection: crystal layer L (1-based) = the hidden states entering
  transformer block L (0-based index L-1). Injection is via forward pre-hooks;
  float32 residuals are cast to the model dtype at hook time so the identity
  property is bit-exact (zero == baseline) and the model dtype is preserved.
- Single-tenant by construction: capabilities().supports does NOT advertise
  "steer" — the v3 steering-exclusion machinery exists for shared servers
  only. `logprob(steer=...)` is accepted for API parity and defaults to the
  apply/clear session, exactly like the HTTP client.
- logprob tokenization: raw text, no chat template (the local-distillation
  convention). Continuation tokens are located via offset mapping, so BPE
  merges crossing the prompt|continuation boundary are handled correctly.
- Everything runs under torch.no_grad(); weights are never modified.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import SteeringBackend


class HFLocalBackend(SteeringBackend):
    def __init__(
        self,
        model_id: str,
        *,
        tokenizer_id: str | None = None,
        device: str = "cpu",
        dtype: Any = None,
        **load_kwargs: Any,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_id = model_id
        self.device = device
        self._tok = AutoTokenizer.from_pretrained(tokenizer_id or model_id)
        if self._tok.pad_token_id is None:
            self._tok.pad_token = self._tok.eos_token
        self._model = (
            AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **load_kwargs)
            .to(device)
            .eval()
        )
        cfg = self._model.config
        self.n_layer = int(getattr(cfg, "num_hidden_layers", None) or cfg.n_layer)
        self.n_embd = int(getattr(cfg, "hidden_size", None) or cfg.n_embd)

        # locate the block ModuleList generically (gpt2.transformer.h,
        # qwen.model.layers, llama.model.layers, ...)
        base = self._model.base_model if hasattr(self._model, "base_model") else self._model
        blocks = None
        for child in base.children():
            if isinstance(child, torch.nn.ModuleList) and len(child) == self.n_layer:
                blocks = child
                break
        if blocks is None:
            raise RuntimeError(f"could not locate the {self.n_layer} transformer blocks")
        self._blocks = blocks

        self._handles: list[Any] = []
        self._residuals: dict[int, torch.Tensor] = {}  # 1-based layer -> device tensor
        self._cast_cache: dict[torch.dtype, torch.Tensor] = {}
        self._registry: dict[str, Any] = {}  # insight_id -> {"vectors": [(layer, vec), ...]}
        self._active = False
        self._steer_session = False

    # ---- contract: capabilities ----

    def capabilities(self) -> dict[str, Any]:
        return {
            "backend": "hf-local",
            "model_id": self.model_id,
            "n_layer": self.n_layer,
            "n_embd": self.n_embd,
            "crystal_layer_default": self.n_layer // 2,
            "supports": ["local"],
            "patch_version": None,
            "dtype": str(self._model.dtype),
        }

    # ---- contract: steering ----

    def _hook_for(self, layer: int):
        vec = self._residuals[layer]

        def hook(module, args, kwargs):
            if not self._active:
                return args, kwargs
            hs = args[0] if args else kwargs.get("hidden_states")
            if hs is None:
                return args, kwargs
            if hs.dtype not in self._cast_cache:
                self._cast_cache[hs.dtype] = vec.to(hs.dtype)
            v = self._cast_cache[hs.dtype]
            if args:
                return (hs + v, *args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = hs + v
            return args, kwargs

        return hook

    def _install(self, items: list[tuple[int, np.ndarray]]) -> dict[str, Any]:
        self.clear()
        for layer, vec in items:
            if not 1 <= layer <= self.n_layer:
                raise ValueError(f"layer {layer} out of range [1, {self.n_layer}]")
            v = np.asarray(vec, dtype=np.float32).reshape(-1)
            if v.size != self.n_embd:
                raise ValueError(f"vector size {v.size} != n_embd {self.n_embd}")
            self._residuals[layer] = self._torch.from_numpy(v).to(self.device)
            self._handles.append(
                self._blocks[layer - 1].register_forward_pre_hook(
                    self._hook_for(layer), with_kwargs=True
                )
            )
        self._active = True
        self._steer_session = True
        return {"layers": sorted(self._residuals), "backend": "hf-local"}

    def register(
        self,
        *,
        insight_id: str,
        vector: np.ndarray | None = None,
        vectors: list[tuple[int, np.ndarray]] | None = None,
        layer: int | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """In-memory registry (server parity: registered vectors persist until replaced)."""
        if vectors is not None:
            items = [(int(l), v) for l, v in vectors]
        elif vector is not None:
            items = [(int(layer), vector)]
        else:
            raise ValueError("vectors or vector required")
        self._registry[insight_id] = {"vectors": items, "meta": meta or {}}
        return {"insight_id": insight_id, "layers": [l for l, _ in items]}

    def apply(
        self,
        *,
        insight_id: str | None = None,
        vector: np.ndarray | None = None,
        vectors: list[tuple[int, np.ndarray]] | None = None,
        layer: int | None = None,
    ) -> dict[str, Any]:
        if vectors is not None:
            return self._install([(int(l), v) for l, v in vectors])
        if insight_id is not None:
            rec = self._registry.get(insight_id)
            if rec is None:
                raise ValueError(f"unknown insight_id: {insight_id}")
            return self._install([(l, v) for l, v in rec["vectors"]])
        if vector is not None:
            return self._install([(int(layer), vector)])
        raise ValueError("vectors, insight_id, or vector required")

    def apply_chain(self, flat: np.ndarray, layers: list[int]) -> dict[str, Any]:
        flat = np.asarray(flat, dtype=np.float32).reshape(-1)
        layers = [int(l) for l in layers]
        if len(layers) == 1:
            return self.apply(vector=flat, layer=layers[0])
        n = flat.size // len(layers)
        assert flat.size == n * len(layers), "flat size must be len(layers) * n_embd"
        return self.apply(vectors=[(l, flat[i * n : (i + 1) * n]) for i, l in enumerate(layers)])

    def clear(self) -> dict[str, Any]:
        for h in self._handles:
            h.remove()
        self._handles = []
        self._residuals = {}
        self._cast_cache = {}
        self._active = False
        self._steer_session = False
        return {"cleared": True, "backend": "hf-local"}

    # ---- contract: scoring ----

    def logprob(self, *, pairs: list[dict[str, str]], steer: bool | None = None) -> dict[str, Any]:
        if steer is None:
            steer = self._steer_session
        prev = self._active
        self._active = bool(steer)
        try:
            out: list[dict[str, Any]] = []
            with self._torch.no_grad():
                for i, p in enumerate(pairs):
                    prompt, cont = p["prompt"], p["continuation"]
                    enc = self._tok(
                        prompt + cont, return_offsets_mapping=True, add_special_tokens=False
                    )
                    ids = enc.input_ids
                    offsets = enc.offset_mapping
                    split = len(prompt)
                    total = 0.0
                    per: list[float] = []
                    n_scored = 0
                    if len(ids) > 1:
                        logits = self._model(
                            input_ids=self._torch.tensor([ids], device=self.device)
                        ).logits  # [1, T, V]
                        logprobs_all = logits[0].log_softmax(dim=-1)  # [T, V]
                        # logits[j-1] predicts token j given tokens 0..j-1 (teacher forcing);
                        # continuation = tokens whose span starts at/after the prompt end
                        for j in range(1, len(ids)):
                            if offsets[j][0] < split:
                                continue
                            lp = float(logprobs_all[j - 1, ids[j]])
                            total += lp
                            per.append(lp)
                            n_scored += 1
                    out.append(
                        {"index": i, "logprob": total, "n_scored": n_scored, "per_token": per}
                    )
            return {"logprobs": out}
        finally:
            self._active = prev

    # ---- convenience: generation (server parity; benches use their own chat path) ----

    def completion(
        self,
        *,
        prompt: str,
        n_predict: int = 32,
        temperature: float = 0.0,
        seed: int = 0,
        n_probs: int = 0,
        steer: bool | None = None,
    ) -> dict[str, Any]:
        if steer is None:
            steer = self._steer_session
        prev = self._active
        self._active = bool(steer)
        try:
            enc = self._tok(prompt, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(self.device)
            mask = enc.get("attention_mask")
            if mask is not None:
                mask = mask.to(self.device)
            kwargs: dict[str, Any] = dict(
                max_new_tokens=n_predict,
                do_sample=temperature > 0,
                pad_token_id=(
                    self._tok.pad_token_id
                    if self._tok.pad_token_id is not None
                    else self._tok.eos_token_id
                ),
            )
            if temperature > 0:
                kwargs["temperature"] = temperature
            with self._torch.no_grad():
                # global RNG seed: best-effort determinism (local backend, single thread)
                self._torch.manual_seed(seed if seed else 0)
                out = self._model.generate(input_ids, attention_mask=mask, **kwargs)
            new_ids = out[0, input_ids.shape[1] :]
            return {
                "content": self._tok.decode(new_ids, skip_special_tokens=True),
                "n_predict": int(new_ids.shape[0]),
                "backend": "hf-local",
            }
        finally:
            self._active = prev
