import json
from pathlib import Path

from bench import metrics_parse as mp
from bench import run_tier as rt
from tests.test_run_tier import Fake, _prompts

SAMPLE = (Path(__file__).parent / "data" / "vllm_metrics_sample.txt").read_text()


def test_parse_spec_decode():
    r = mp.parse_spec_decode(SAMPLE)
    assert r == {"accepted_tokens": 300, "draft_tokens": 500, "acceptance_rate": 0.6}
    assert mp.parse_spec_decode("vllm:num_requests_running 1.0\n") == {}


def test_plain_names_and_delta():
    a = mp.parse_spec_decode("vllm:spec_decode_num_accepted_tokens 10\nvllm:spec_decode_num_draft_tokens 20\n")
    b = mp.parse_spec_decode("vllm:spec_decode_num_accepted_tokens 70\nvllm:spec_decode_num_draft_tokens 120\n")
    assert mp.spec_delta(a, b)["acceptance_rate"] == 0.6
    assert mp.spec_delta({}, b) == {}


def test_decode_tok_s_in_rows(tmp_path):
    out = str(tmp_path / "o.jsonl")
    rt.run_tier(_prompts(tmp_path, 1), "small", out, rpm=6000, tpm=10**9, client=Fake(), warmup=False,
                sleep=lambda s: None)
    row = json.loads(open(out).readline())
    assert "decode_tok_s" in row


def test_run_tier_snapshots_metrics(tmp_path):
    out = str(tmp_path / "o.jsonl")
    snaps = iter([SAMPLE, SAMPLE.replace("180.0", "380.0").replace("300.0", "500.0")])
    rt.run_tier(_prompts(tmp_path, 1), "medium-eagle", out, rpm=6000, tpm=10**9, client=Fake(), warmup=False,
                sleep=lambda s: None, metrics_fetch=lambda tier: next(snaps))
    side = json.loads(Path(out + ".metrics.json").read_text())
    assert side["delta"]["accepted_tokens"] == 200


def test_metrics_failure_never_fails_run(tmp_path):
    def boom(tier):
        raise OSError("down")
    out = str(tmp_path / "o.jsonl")
    rt.run_tier(_prompts(tmp_path, 1), "medium-eagle", out, rpm=6000, tpm=10**9, client=Fake(), warmup=False,
                sleep=lambda s: None, metrics_fetch=boom)
    assert len(open(out).readlines()) == 1


def _ans(path, tier, tps):
    path.write_text("".join(json.dumps({"id": f"p{i}", "tier": tier, "latency_s": 2.0, "ttft_s": 1.0,
                                        "completion_tokens": tps, "decode_tok_s": tps, "error": None}) + "\n"
                            for i in range(3)))


def test_write_eagle_report(tmp_path):
    _ans(tmp_path / "medium.jsonl", "medium", 40)
    _ans(tmp_path / "medium-eagle.jsonl", "medium-eagle", 70)
    before, after = {"accepted_tokens": 10, "draft_tokens": 20}, {"accepted_tokens": 70, "draft_tokens": 120}
    d = mp.write_eagle_report(tmp_path, before, after, unsupported_file=tmp_path / "nope.txt")
    j = json.loads((tmp_path / "eagle.json").read_text())
    assert j == d and j["supported"] is True and j["acceptance_rate"] == 0.6
    assert j["tok_s_with"] == 70 and j["tok_s_without"] == 40 and j["error"] is None


def test_eagle_unsupported(tmp_path):
    (tmp_path / "u.txt").write_text("spec decode not supported")
    d = mp.write_eagle_report(tmp_path, {}, {}, unsupported_file=tmp_path / "u.txt")
    assert d["supported"] is False and "not supported" in d["error"]
    d = mp.write_eagle_report(tmp_path, {}, {}, unsupported_file=tmp_path / "nope.txt")  # no answers
    assert d["supported"] is False
