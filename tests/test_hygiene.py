import pathlib
import re

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", ".superpowers", "__pycache__", "data", "results", "docs"}


def _repo_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS):
            if p.name in {".env", ".env.example"} or p.suffix in {".pyc", ".png", ".joblib"}:
                continue
            yield p


def test_no_hardcoded_keys():
    pattern = re.compile(r"sk-[0-9a-zA-Z]{6,}")
    offenders = [
        str(p.relative_to(ROOT))
        for p in _repo_files()
        if pattern.search(p.read_text(errors="ignore"))
    ]
    assert offenders == []


def test_compose_default_has_no_gpu():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    for name, svc in compose["services"].items():
        if "profiles" not in svc:
            assert svc.get("runtime") != "nvidia", name
    prom = compose["services"]["prometheus"]["volumes"][0].split(":")[0]
    assert (ROOT / prom).exists()
