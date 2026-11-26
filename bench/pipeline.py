"""Daily resumable pipeline (python -m bench.pipeline). Exits 0 at the Groq cap so launchd doesn't see a crash."""
import json
from pathlib import Path

from bench.data import build_datasets
from bench.grade import fresh_ids, grade_file
from bench.label import ORDER, make_labels
from bench.run_tier import is_done, run_tier

RATES = {"large": (25, 7000)}
FAST = (120, 10**9)
TRAIN_LIMIT = 300  # user decision 2026-11-27: train on the first 300 of data/train.jsonl
TRAIN_USED = "data/train_used.jsonl"


def _rows(path):
    p = Path(path)
    out = []
    for l in (p.open() if p.exists() else []):
        try:
            out.append(json.loads(l))
        except ValueError:
            pass
    return out


def _complete(prompts, out, answers=None, ref=None):
    """One good row per prompt id. Answer files: is_done (error-free, not cut at the old cap).
    Graded files (pass answers and ref): fresh_ids, i.e. stored answer and reference ts still match."""
    if answers is None:
        good = {r["id"] for r in _rows(out) if is_done(r)}
    else:
        good = fresh_ids(answers, ref, out)
    return {r["id"] for r in _rows(prompts)} <= good


def _ensure_train_used():
    want = _rows("data/train.jsonl")[:TRAIN_LIMIT]
    if [r["id"] for r in _rows(TRAIN_USED)] != [r["id"] for r in want]:
        Path(TRAIN_USED).write_text("".join(json.dumps(r) + "\n" for r in want))


def main():
    def stage(name, prompts, out, fn, *a, answers=None, ref=None, **kw):
        if Path(prompts).exists() and _complete(prompts, out, answers, ref):
            return
        print(f"stage {name}")
        fn(*a, **kw)

    try:
        if not (Path("data/train.jsonl").exists() and Path("data/test.jsonl").exists()):
            name = "data"
            print("stage data")
            build_datasets()
        _ensure_train_used()
        for split, base, tiers in (("train", "results/labels", ORDER),
                                   ("test", "results/test", ["small", "medium", "medium-eagle", "large"])):
            prompts = TRAIN_USED if split == "train" else f"data/{split}.jsonl"
            if split == "train":  # large first: the 1,000/day cap goes to train
                tiers = ["large", "small", "medium"]
            for t in tiers:
                name = f"{split} answers {t}"
                rpm, tpm = RATES.get(t, FAST)
                out = f"{base}/answers_{t}.jsonl"
                stage(name, prompts, out, run_tier, prompts, t, out, rpm, tpm)
            for t in tiers:
                name = f"{split} grading {t}"
                stage(name, prompts, f"{base}/graded_{t}.jsonl", grade_file, prompts,
                      f"{base}/answers_{t}.jsonl", f"{base}/answers_large.jsonl", f"{base}/graded_{t}.jsonl",
                      answers=f"{base}/answers_{t}.jsonl", ref=f"{base}/answers_large.jsonl")
            if split == "train" and not Path("data/labels.json").exists():
                ids = {r["id"] for r in _rows(prompts)}
                graded = {t: [r for r in _rows(f"{base}/graded_{t}.jsonl") if r["id"] in ids] for t in ORDER}
                if all(_complete(prompts, f"{base}/graded_{t}.jsonl", f"{base}/answers_{t}.jsonl",
                                                                     f"{base}/answers_large.jsonl") for t in ORDER):
                    name = "labels"
                    print("stage labels")
                    Path("data/labels.json").write_text(json.dumps(make_labels(graded), indent=1))
    except SystemExit as e:
        if e.code in (None, 0):
            return 0
        print(f"stopped at {name}: rate limit, will resume next run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
