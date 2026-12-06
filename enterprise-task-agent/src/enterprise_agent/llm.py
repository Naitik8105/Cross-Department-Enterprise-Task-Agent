"""Language-model backends for the department agents.

Two backends share one interface:

* LocalModel (default, offline): SmolLM2-135M-Instruct on CPU. Decoding is constrained to
  verified fact sentences, so it chooses and orders facts but cannot invent them. It is too
  small to interpret free-text requests (measured in docs/genai.md), so interpret() returns None
  and the grounded parser in request.py decides alone.
* ClaudeModel (opt-in with ENTERPRISE_AGENT_LLM=claude): interprets requests into a fixed JSON
  schema and writes free-text handoffs. Every output is checked: interpretations against the
  catalogue and the request text (request.py), messages against the facts they were given
  (grounded()). Anything that fails a check falls back to the local model.

Neither backend can authorise or execute anything. Agents pass them facts that the search, CSP,
planning, Bayesian and RL modules already verified.
"""
from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache

import numpy as np

from .io import ROOT

BACKEND_ENV = "ENTERPRISE_AGENT_LLM"
CLAUDE_MODEL = "claude-opus-5-5"
LOG = logging.getLogger(__name__)
# Identifiers and numbers a message may only repeat, never invent.
_CHECKED = re.compile(r"\b(?:EMP|EB|T|DOC|HRIS)-[A-Z0-9-]*\d\b|\bslot \d+\b|\b\d+(?:\.\d+)?\b")


@lru_cache(maxsize=1)
def runtime():
    import onnxruntime as ort
    from tokenizers import Tokenizer
    folder = ROOT / "models" / "smollm2"
    if not (folder / "model_int8.onnx").exists():
        raise RuntimeError("Run python tools/fetch_model.py to install the local reporting model.")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    model = ort.InferenceSession(str(folder / "model_int8.onnx"), opts, providers=["CPUExecutionProvider"])
    return model, Tokenizer.from_file(str(folder / "tokenizer.json"))


def grounded(text: str, sources: list[str]) -> bool:
    """True when every identifier, slot and number in text also appears in the sources."""
    corpus = "\n".join(sources)
    return bool(text.strip()) and all(token in corpus for token in _CHECKED.findall(text))


class LocalModel:
    name = "local SmolLM2-135M-Instruct (constrained decoding)"

    def interpret(self, request: str, catalogue: dict) -> dict | None:
        return None

    def write(self, department: str, facts: list[str], received: list[str] | None = None) -> str:
        """Greedy decoding where each branch is a verified fact sentence.

        The model picks which fact to state; once one candidate remains the rest is forced.
        """
        model, tokenizer = runtime()
        prompt = (f"<|im_start|>system\nYou represent {department}. Give the next department a concise factual handoff."
                  f"<|im_end|>\n<|im_start|>user\n" + "\n".join((received or []) + facts) + "<|im_end|>\n<|im_start|>assistant\n")
        candidates = [tokenizer.encode(f, add_special_tokens=False).ids for f in facts]
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        names = [i.name for i in model.get_inputs() if i.name.startswith("past_key_values")]
        feed: dict[str, np.ndarray] = {name: np.empty((1, 3, 0, 64), dtype=np.float32) for name in names}
        emitted: list[int] = []
        past = 0
        while len(candidates) > 1:
            feed.update(input_ids=np.array([ids], dtype=np.int64),
                        position_ids=np.arange(past, past + len(ids), dtype=np.int64)[None, :],
                        attention_mask=np.ones((1, past + len(ids)), dtype=np.int64))
            logits, *cache = model.run(None, feed)
            choices = {c[len(emitted)] if len(c) > len(emitted) else 2 for c in candidates}
            token = max(sorted(choices), key=lambda t: logits[0, -1, t])
            if token == 2:  # <|im_end|>: a candidate that is a prefix of another ended here.
                return tokenizer.decode(emitted)
            candidates = [c for c in candidates if len(c) > len(emitted) and c[len(emitted)] == token]
            emitted.append(token)
            past += len(ids)
            ids = [token]
            feed = dict(zip(names, cache))
        return tokenizer.decode(candidates[0])


INTERPRETATION_SCHEMA = {
    "type": "object",
    "properties": {
        "workflow": {"type": "string", "enum": ["onboarding", "account_recovery", "unsupported"]},
        "subject": {"type": "string", "description": "EMP-### for onboarding, the ticket number for recovery, or empty"},
        "equipment": {"type": "boolean", "description": "The request wants a laptop or other equipment issued"},
        "desk": {"type": "boolean", "description": "The request wants a desk or workspace allocated"},
        "rationale": {"type": "string"},
    },
    "required": ["workflow", "subject", "equipment", "desk", "rationale"],
    "additionalProperties": False,
}
MESSAGE_SCHEMA = {
    "type": "object",
    "properties": {"message": {"type": "string"}},
    "required": ["message"],
    "additionalProperties": False,
}


class ClaudeModel:
    name = f"{CLAUDE_MODEL} (checked against verified facts)"

    def __init__(self, client=None, fallback: LocalModel | None = None) -> None:
        if client is None:
            import anthropic  # Optional dependency: pip install -e ".[claude]"
            client = anthropic.Anthropic()
        self.client = client
        self.fallback = fallback or LocalModel()

    def _json(self, system: str, content: str, schema: dict) -> dict | None:
        import anthropic
        try:
            response = self.client.beta.messages.create(
                model=CLAUDE_MODEL, max_tokens=4000, system=system,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
                messages=[{"role": "user", "content": content}])
        except anthropic.RateLimitError:
            LOG.warning("Claude rate limited after retries; using the local backend")
            return None
        except anthropic.APIStatusError as exc:
            LOG.warning("Claude API error %s; using the local backend", exc.status_code)
            return None
        except anthropic.APIConnectionError:
            LOG.warning("Claude unreachable; using the local backend")
            return None
        if response.stop_reason != "end_turn":  # refusal or max_tokens: no trustworthy JSON
            LOG.warning("Claude stopped with %s; using the local backend", response.stop_reason)
            return None
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    def interpret(self, request: str, catalogue: dict) -> dict | None:
        system = ("You are the coordinator of an enterprise task agent. Classify a staff request into one of the "
                  "supported workflows and say which optional onboarding items it asks for. Copy the subject "
                  "identifier exactly as written in the request. When the request does not mention an optional item, "
                  "include it: the standard onboarding checklist covers equipment and a desk. Exclude an item only "
                  "when the request declines it or limits itself to other items. You do not authorise anything.")
        content = f"Supported workflows and items:\n{json.dumps(catalogue, indent=2)}\n\nRequest:\n{request}"
        return self._json(system, content, INTERPRETATION_SCHEMA)

    def write(self, department: str, facts: list[str], received: list[str] | None = None) -> str:
        system = (f"You are the {department} department agent in an enterprise workflow. Write one or two plain "
                  "sentences for the next department. State only the facts given; do not add names, numbers, "
                  "slots or identifiers that are not in them.")
        content = ("Messages received:\n" + "\n".join(received or ["(none)"]) +
                   "\n\nVerified facts:\n" + "\n".join(facts))
        result = self._json(system, content, MESSAGE_SCHEMA)
        text = (result or {}).get("message", "").strip()
        if len(text) <= 400 and grounded(text, facts + (received or [])):
            return text
        return self.fallback.write(department, facts, received)


@lru_cache(maxsize=1)
def backend() -> LocalModel | ClaudeModel:
    choice = os.environ.get(BACKEND_ENV, "local").strip().lower()
    if choice == "claude":
        return ClaudeModel()
    if choice != "local":
        raise ValueError(f"{BACKEND_ENV} must be 'local' or 'claude'")
    return LocalModel()
