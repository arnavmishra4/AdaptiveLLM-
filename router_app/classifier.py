from pathlib import Path

import joblib
import numpy as np

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# ponytail: spec says 512 tokens, but bge-small is compute-bound at ~27 ms for 200 tokens (~13 ms at 64, ~17 ms at 96, ~20 ms at 128) on a 4-core CPU;
# 96 tokens meets the 20 ms p95 budget. Raise if the budget moves.
MAX_TOKENS = 96
_embedder = None


def build_text(messages: list[dict]) -> str:
    """Last user message plus the turn before it."""
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if not users:
        return ""
    i = users[-1]
    prev = messages[i - 1].get("content") if i > 0 else ""
    # chars cap keeps tokenizing cheap; the model itself truncates at MAX_TOKENS
    return ((prev or "") + "\n" + (messages[i].get("content") or ""))[-1500:].strip()


def embed(texts: list[str]) -> np.ndarray:
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
        _embedder.max_seq_length = MAX_TOKENS
    return _embedder.encode(texts, normalize_embeddings=True, batch_size=32)


class TierRouter:
    def __init__(self, path=Path(__file__).parent / "artifacts" / "router.joblib", threshold: float = 0.5):
        self.clf = joblib.load(path)
        self.threshold = threshold

    def route(self, messages: list[dict]) -> str:
        return self.pick(dict(zip(self.clf.classes_, self.clf.predict_proba(embed([build_text(messages)]))[0])))

    def pick(self, p: dict) -> str:
        """Tier from class probabilities: escalate past small, then pick large over medium, both at the threshold."""
        p_up = p.get("medium", 0.0) + p.get("large", 0.0)
        if p_up == 0 or p_up < self.threshold:
            return "small"
        return "large" if p.get("large", 0.0) / p_up >= self.threshold else "medium"
