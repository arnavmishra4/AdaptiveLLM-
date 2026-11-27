"""Benchmark progress from the files on disk. No model or API calls.
python scripts/progress.py          # once
python scripts/progress.py --watch  # redraw every 30 s (Ctrl-C to stop)"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN, TEST = 300, 200


def _rows(path):
    p = ROOT / path
    if not p.exists():
        return []
    out = []
    for line in p.open():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def stages():
    s = []
    for t in ("large", "small", "medium"):
        s.append((f"train grading {t}", sum("judge" in r for r in _rows(f"results/labels/graded_{t}.jsonl")), TRAIN))
    s.append(("train labels", int((ROOT / "data/labels.json").exists()), 1))
    for t in ("small", "medium", "medium-eagle"):
        s.append((f"test answers {t}", len({r["id"] for r in _rows(f"results/test/answers_{t}.jsonl") if r.get("error") is None}), TEST))
    s.append(("test answers large (Groq)", len({r["id"] for r in _rows("results/test/answers_large.jsonl")
                                                if r.get("error") is None and r.get("served_model")}), TEST))
    for t in ("small", "medium", "medium-eagle", "large"):
        s.append((f"test grading {t}", sum("judge" in r for r in _rows(f"results/test/graded_{t}.jsonl")), TEST))
    s.append(("replay summary", int((ROOT / "results/2026-11-27/summary.csv").stat().st_mtime > (ROOT / "data/labels.json").stat().st_mtime)
              if (ROOT / "data/labels.json").exists() else 0, 1))
    s.append(("live latency run", int((ROOT / "results/2026-11-27/live.json").exists()), 1))
    return s


def show():
    rows = stages()
    total = sum(min(d, n) / n for _, d, n in rows) / len(rows)
    print(f"AdaptiveLLM re-run  {time.strftime('%H:%M:%S')}   overall {total:.0%}\n")
    for name, done, n in rows:
        frac = min(done, n) / n
        bar = "#" * int(frac * 30)
        print(f"  {name:<28} [{bar:<30}] {done}/{n}")


if __name__ == "__main__":
    if "--watch" in sys.argv:
        while True:
            print("\033[2J\033[H", end="")
            show()
            time.sleep(30)
    show()
