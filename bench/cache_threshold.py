"""Pick the cache distance threshold on QQP (largest t with false-hit rate <= 1%); PAWS is reported as a stress set."""
import json
from pathlib import Path

# CACHE_THRESHOLD default of the original v1 semantic_cache/cache.py, kept as a sensitivity point
V1_DEFAULT = 0.15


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


def _load(name, n, seed):
    from datasets import load_dataset
    if name == "paws":
        ds, a, b = load_dataset("google-research-datasets/paws", "labeled_final", split="validation"), "sentence1", "sentence2"
    else:
        try:
            ds = load_dataset("nyu-mll/glue", "qqp", split="validation")
        except Exception:  # ponytail: older id fallback
            ds = load_dataset("glue", "qqp", split="validation")
        a, b = "question1", "question2"
    ds = ds.shuffle(seed=seed).select(range(n))
    return ds[a], ds[b], [bool(x) for x in ds["label"]]


def _embed(texts):
    from sentence_transformers import SentenceTransformer
    global _m
    _m = globals().get("_m") or SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
    return _m.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)


def _distances(load, embed, name, n, seed):
    import numpy as np
    x, y, lab = load(name, n, seed)
    return (1 - np.sum(np.asarray(embed(x)) * np.asarray(embed(y)), axis=1)).tolist(), lab  # COSINE distance, as Redis


def _rates(dist, para, t):
    under = [p for d, p in zip(dist, para) if d < t]
    return (sum(under) / max(sum(para), 1), (len(under) - sum(under)) / len(under) if under else 0.0)


def main(n=2000, seed=0, load=_load, embed=_embed, out="results/cache_threshold.json"):
    dq, pq = _distances(load, embed, "qqp", n, seed)
    t = pick_threshold(dq, pq)
    hit, false = _rates(dq, pq, t)
    dp, pp = _distances(load, embed, "paws", n, seed)
    phit, pfalse = _rates(dp, pp, t)
    vhit, vfalse = _rates(dq, pq, V1_DEFAULT)
    pvhit, pvfalse = _rates(dp, pp, V1_DEFAULT)
    res = {"threshold": t, "hit_rate": hit, "false_hit_rate": false, "n_pairs": n, "tuning_set": "qqp",
           "curve": [{"threshold": c, "hits": k, "false_hits": f} for c, k, f in _curve(dq, pq) if c >= 0][::20],
           "v1default": {"threshold": V1_DEFAULT, "hit_rate": vhit, "false_hit_rate": vfalse,
                         "paws_hit_rate": pvhit, "paws_false_hit_rate": pvfalse},
           "paws_stress": {"hit_rate": phit, "false_hit_rate": pfalse, "n_pairs": n,
                           "best_threshold_meeting_1pct": pick_threshold(dp, pp)}}
    if t == 0.0:
        print("no threshold meets the false-hit limit: cache effectively off (0.0)")
    Path(out).parent.mkdir(exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != "curve"})
    return res


if __name__ == "__main__":
    main()
