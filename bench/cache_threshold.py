"""Pick the cache distance threshold on PAWS: largest t with false-hit rate <= 1%."""
import json
from pathlib import Path


def _curve(distances, is_paraphrase):
    """Yield (threshold, hits, false_hits) for each cut between distinct sorted distances."""
    pairs = sorted(zip(distances, is_paraphrase))
    false = 0
    for k, (d, para) in enumerate(pairs, 1):
        false += not para
        nxt = pairs[k][0] if k < len(pairs) else d + 1e-6
        if nxt > d:  # cut only between distinct distances so "< t" admits exactly the first k
            yield (d + nxt) / 2, k, false


def pick_threshold(distances, is_paraphrase, max_false_hit=0.01):
    """Largest threshold with false-hit rate <= max_false_hit; 0.0 (cache off) if none."""
    ok = [t for t, k, f in _curve(distances, is_paraphrase) if f / k <= max_false_hit]
    return max(max(ok, default=0.0), 0.0)  # a negative cut only admits float noise on identical text


def main(n=2000, seed=0):
    import numpy as np
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    ds = load_dataset("google-research-datasets/paws", "labeled_final", split="validation").shuffle(seed=seed).select(range(n))
    m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
    enc = lambda xs: m.encode(xs, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    a, b = enc(ds["sentence1"]), enc(ds["sentence2"])
    dist = (1 - np.sum(a * b, axis=1)).tolist()  # COSINE distance, as Redis computes it
    para = [bool(x) for x in ds["label"]]
    t = pick_threshold(dist, para)
    under = [p for d, p in zip(dist, para) if d < t]
    out = {"threshold": t, "hit_rate": sum(under) / sum(para),
           "false_hit_rate": (len(under) - sum(under)) / len(under) if under else 0.0,
           "n_pairs": n, "curve": [{"threshold": c, "hits": k, "false_hits": f} for c, k, f in _curve(dist, para)][::20]}
    if t == 0.0:
        print("no threshold meets the false-hit limit: cache effectively off (0.0)")
    Path("results").mkdir(exist_ok=True)
    Path("results/cache_threshold.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "curve"})


if __name__ == "__main__":
    main()
