"""Assemble a folder you can push as the Hugging Face Space: Dockerfile + README at its root, the rest at repo paths.

Usage: python demo/api/build_space.py [out_dir]   (default dist/space/)
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
API = ROOT / "demo" / "api"
FILES = ["router_app/classifier.py", "router_app/artifacts/router.joblib", "bench/cost.py", "bench/prices.yaml",
         "demo/api/app.py", "demo/api/requirements.txt"]


def build(out: Path):
    if out.exists():
        shutil.rmtree(out)
    for f in FILES:
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, out / f)
    shutil.copy2(API / "Dockerfile", out / "Dockerfile")
    shutil.copy2(API / "README.md", out / "README.md")
    return out


if __name__ == "__main__":
    print(build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist" / "space"))
