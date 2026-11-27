import pathlib
import re

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", ".superpowers", "__pycache__", "data", "results"}


def _repo_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS):
            if p.name in {".env", ".env.example"} or p.suffix in {".pyc", ".png", ".joblib"}:
                continue
            yield p


# OpenAI/LiteLLM sk-, Groq gsk_, Hugging Face hf_, Langfuse pk-lf-/sk-lf-, Modal ak-/as- token ids and secrets
KEY = re.compile(r"(?:sk-|gsk_|hf_|pk-lf-|sk-lf-|ak-|as-)[0-9a-zA-Z]{12,}")


def test_key_pattern_catches_each_provider():
    for k in ["sk-abcdef123456", "gsk_abcdef1234567890", "hf_abcdefghij123456", "pk-lf-1234567890ab",
              "sk-lf-1234567890ab", "ak-abcdef1234567890", "as-abcdef1234567890"]:
        assert KEY.search(k), k
    assert not KEY.search("pk-lf-... from your account") and not KEY.search("hf_cache")


def test_no_hardcoded_keys():
    pattern = KEY
    offenders = [
        str(p.relative_to(ROOT))
        for p in _repo_files()
        if p.name != "test_hygiene.py" and pattern.search(p.read_text(errors="ignore"))
    ]
    assert offenders == []


def test_compose_default_has_no_gpu():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    for name, svc in compose["services"].items():
        if "profiles" not in svc:
            assert svc.get("runtime") != "nvidia", name
    prom = compose["services"]["prometheus"]["volumes"][0].split(":")[0]
    assert (ROOT / prom).exists()
