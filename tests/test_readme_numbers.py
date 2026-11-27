import csv
import json
import re
from pathlib import Path

NUM = re.compile(r"(?<![\w.-])(\d+(?:\.\d+)?)(?:\s?(%|percent|ms|×|x|s))?(?!\w)")
DATE = re.compile(r"\d{4}-\d\d-\d\d|95% intervals?")  # dates and the interval level are not results
STRUCTURAL = {9, 1, 8, 200, 300}  # strategy count, concurrency levels, test and train sizes
SCALE = {"%": 100, "percent": 100, "ms": 1000}


def _values(obj):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _values(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _values(v)
    elif isinstance(obj, str):
        try:
            yield float(obj)
        except ValueError:
            pass


def results_section(text):
    m = re.search(r"^## Results\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    return m.group(1) if m else None


def unsourced_numbers(readme, results_root="results"):
    """Decimals and percentages in the Results section that no file under its Source: dir contains."""
    sec = results_section(Path(readme).read_text())
    assert sec is not None, "README has no '## Results' section"
    first, _, body = sec.strip().partition("\n")
    src = re.match(r"Source: (\S+?)/?\s*$", first)
    assert src, "Results section must start with 'Source: results/<date>/'"
    d = Path(src.group(1))
    if d.name == "PENDING" and not d.exists():
        d = None
    else:
        assert d.is_dir(), f"Source dir {d} does not exist"
    vals = []
    files = (list(d.glob("*.json")) + list(d.glob("*.csv")) if d else []) + list(Path(results_root).glob("*.json"))
    for f in files:
        if f.suffix == ".json":
            vals += list(_values(json.loads(f.read_text())))
        else:
            vals += [v for row in csv.reader(f.open()) for c in row for v in _values(c)]
    bad = []
    for m in NUM.finditer(DATE.sub("", body)):
        shown, unit = m.group(1), m.group(2)
        dec = len(shown.split(".")[1]) if "." in shown else 0
        x = float(shown)
        if "." not in shown and int(x) in STRUCTURAL and unit in (None, "s"):
            continue
        k = SCALE.get(unit, 1)
        if not any(round(v * k, dec) == x for v in vals):
            bad.append(shown + ("%" if unit == "%" else ""))
    return bad


def test_every_number_has_a_source():
    assert unsourced_numbers("README.md") == []


def test_method_cache_numbers_match_threshold_file():
    p = Path("results/cache_threshold.json")
    if not p.exists():
        return
    v = json.loads(p.read_text())["v1default"]
    text = Path("README.md").read_text()
    assert f"{v['false_hit_rate'] * 100:.1f}%" in text and f"{v['paws_false_hit_rate'] * 100:.1f}%" in text


def _fake(tmp_path, body):
    (tmp_path / "results" / "d1").mkdir(parents=True)
    (tmp_path / "results" / "d1" / "x.json").write_text(json.dumps({"acc": 0.8123, "cost": 1.5}))
    r = tmp_path / "README.md"
    r.write_text(f"# T\n\n## Results\nSource: {tmp_path}/results/d1/\n\n{body}\n\n## Method and limits\nPrice 0.15 here.\n")
    return r, str(tmp_path / "results")


def test_checker_passes_sourced_numbers(tmp_path):
    r, root = _fake(tmp_path, "Accuracy 81.2% and 0.81 and cost 1.5 per 1k.")
    assert unsourced_numbers(r, root) == []


def test_checker_flags_percent_word_and_multiplier(tmp_path):
    r, root = _fake(tmp_path, "Saves 63 percent, 3x faster, 120 ms p50, on 2026-11-27.")
    assert unsourced_numbers(r, root) == ["63", "3", "120"]


def test_checker_allows_structural_integers(tmp_path):
    r, root = _fake(tmp_path, "9 strategies at concurrency 1 and 8, n=200 train 300, 95% intervals; 50% of 0.8123 s.")
    assert unsourced_numbers(r, root) == ["50%"]


def test_missing_source_dir_fails_when_not_pending(tmp_path):
    r = tmp_path / "README.md"
    r.write_text("## Results\nSource: results/2099-01-01/\n\nNothing.\n")
    import pytest
    with pytest.raises(AssertionError):
        unsourced_numbers(r, str(tmp_path))
    r.write_text("## Results\nSource: results/PENDING/\n\nNothing.\n")
    assert unsourced_numbers(r, str(tmp_path)) == []


def test_checker_flags_unsourced_numbers(tmp_path):
    r, root = _fake(tmp_path, "Accuracy 85.2% and cost 1.7 per 1k.")
    assert unsourced_numbers(r, root) == ["85.2%", "1.7"]
