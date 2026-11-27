import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_build_space_assembles_a_pushable_folder(tmp_path):
    out = tmp_path / "space"
    subprocess.run([sys.executable, str(ROOT / "demo/api/build_space.py"), str(out)], check=True)
    assert (out / "README.md").read_text().startswith("---\n")
    docker = (out / "Dockerfile").read_text()
    srcs = re.findall(r"^COPY (\S+) ", docker, re.M)
    assert len(srcs) >= 6
    for s in srcs:
        assert (out / s).exists(), s
    assert not list(out.rglob("__pycache__"))
