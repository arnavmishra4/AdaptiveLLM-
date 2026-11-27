import pytest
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


def _bump(acc, dr):
    return f"vllm:spec_decode_num_accepted_tokens_total {acc}\nvllm:spec_decode_num_draft_tokens_total {dr}\n"


def _go(tmp_path, n, snaps, name="o.jsonl"):
    out = str(tmp_path / name)
    it = iter(snaps)
    rt.run_tier(_prompts(tmp_path, n), "medium-eagle", out, rpm=6000, tpm=10**9, client=Fake(), warmup=False,
                sleep=lambda s: None, metrics_fetch=lambda tier: next(it))
    return out, Path(out + ".metrics.json")


def test_run_tier_snapshots_metrics(tmp_path):
    _, side = _go(tmp_path, 1, [SAMPLE, SAMPLE.replace("180.0", "380.0").replace("300.0", "500.0")])
    assert json.loads(side.read_text())["accepted_tokens"] == 200


def test_resume_accumulates_metrics(tmp_path):
    out, side = _go(tmp_path, 2, [_bump(0, 0), _bump(60, 100)])
    # add a prompt file with 4 prompts: resume does the 2 new ones
    _go(tmp_path, 4, [_bump(100, 200), _bump(160, 300)])
    j = json.loads(side.read_text())
    assert (j["accepted_tokens"], j["draft_tokens"], j["segments"], j["rows_covered"]) == (120, 200, 2, 4)
    assert j["acceptance_rate"] == 0.6


def test_noop_rerun_keeps_sidecar(tmp_path):
    out, side = _go(tmp_path, 2, [_bump(0, 0), _bump(60, 100)])
    before = side.read_text()
    _go(tmp_path, 2, [_bump(5, 5), _bump(5, 5)])
    assert side.read_text() == before


def test_counter_reset_rejected(tmp_path):
    assert mp.spec_delta({"accepted_tokens": 100, "draft_tokens": 200}, {"accepted_tokens": 5, "draft_tokens": 10})["reason"]
    assert "reason" in mp.spec_delta({"accepted_tokens": 0, "draft_tokens": 10}, {"accepted_tokens": 30, "draft_tokens": 20})
    assert "reason" in mp.spec_delta({"accepted_tokens": 0, "draft_tokens": 10}, {"accepted_tokens": 0, "draft_tokens": 10})
    out, side = _go(tmp_path, 1, [_bump(100, 200), _bump(5, 10)])
    j = json.loads(side.read_text())
    assert j.get("accepted_tokens", 0) == 0 and j["reasons"]


def test_tiny_decode_window_gives_none(tmp_path):
    out = str(tmp_path / "o.jsonl")
    rt.run_tier(_prompts(tmp_path, 1), "small", out, rpm=6000, tpm=10**9, client=Fake(), warmup=False,
                sleep=lambda s: None)
    assert json.loads(open(out).readline())["decode_tok_s"] is None  # fake is instant, 2 tokens
    p = tmp_path / "a.jsonl"
    p.write_text(json.dumps({"latency_s": 1.01, "ttft_s": 1.0, "completion_tokens": 50}) + "\n"
                 + json.dumps({"latency_s": 2.0, "ttft_s": 1.0, "completion_tokens": 1}) + "\n")
    assert mp._tok_s(p) is None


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


def _side(path, acc, dr):
    Path(str(path) + ".metrics.json").write_text(json.dumps(
        {"accepted_tokens": acc, "draft_tokens": dr, "acceptance_rate": acc / dr, "segments": 1, "rows_covered": 3}))


def test_write_eagle_report(tmp_path):
    _ans(tmp_path / "answers_medium.jsonl", "medium", 40)
    _ans(tmp_path / "answers_medium-eagle.jsonl", "medium-eagle", 70)
    _side(tmp_path / "answers_medium-eagle.jsonl", 60, 100)
    d = mp.write_eagle_report(tmp_path, unsupported_file=tmp_path / "nope.txt")
    j = json.loads((tmp_path / "eagle.json").read_text())
    assert j == d and j["supported"] is True and j["acceptance_rate"] == 0.6
    assert j["tok_s_with"] == 70 and j["tok_s_without"] == 40 and j["error"] is None


def test_eagle_missing_metrics_sets_error(tmp_path):
    _ans(tmp_path / "answers_medium-eagle.jsonl", "medium-eagle", 70)
    d = mp.write_eagle_report(tmp_path, unsupported_file=tmp_path / "nope.txt")
    assert d["supported"] is True and d["error"]


def test_eagle_unsupported(tmp_path):
    (tmp_path / "u.txt").write_text("spec decode not supported")
    d = mp.write_eagle_report(tmp_path, unsupported_file=tmp_path / "u.txt")
    assert d["supported"] is False and "not supported" in d["error"]
    d = mp.write_eagle_report(tmp_path, unsupported_file=tmp_path / "nope.txt")  # no answers
    assert d["supported"] is False


def test_stored_absurd_decode_tok_s_ignored(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text(json.dumps({"latency_s": 1.01, "ttft_s": 1.0, "completion_tokens": 50, "decode_tok_s": 5000}) + "\n"
                 + json.dumps({"latency_s": 2.0, "ttft_s": 1.0, "completion_tokens": 30, "decode_tok_s": 30}) + "\n")
    assert mp._tok_s(p) == 30


def test_eagle_report_reads_answers_dir(tmp_path):
    ans = tmp_path / "test"; ans.mkdir()
    _ans(ans / "answers_medium.jsonl", "medium", 40)
    _ans(ans / "answers_medium-eagle.jsonl", "medium-eagle", 70)
    d = mp.write_eagle_report(tmp_path, answers_dir=ans, unsupported_file=tmp_path / "nope.txt")
    assert d["supported"] is True and (tmp_path / "eagle.json").exists()


def test_eagle_report_has_speedup_and_latency(tmp_path):
    _ans(tmp_path / "answers_medium.jsonl", "medium", 40)        # decode 40/(2-1)=40 tok/s
    _ans(tmp_path / "answers_medium-eagle.jsonl", "medium-eagle", 70)
    _side(tmp_path / "answers_medium-eagle.jsonl", 3, 10)
    d = mp.write_eagle_report(tmp_path, unsupported_file=tmp_path / "nope.txt")
    assert d["speedup"] == pytest.approx(70 / 40)
    assert d["p50_latency_s_with"] == 2.0 and d["p50_latency_s_without"] == 2.0
    assert d["p50_ttft_s_with"] == 1.0 and d["p50_ttft_s_without"] == 1.0


def test_eagle_report_has_accuracy_from_grades(tmp_path):
    _ans(tmp_path / "answers_medium.jsonl", "medium", 40)
    _ans(tmp_path / "answers_medium-eagle.jsonl", "medium-eagle", 70)
    (tmp_path / "graded_medium.jsonl").write_text("".join(json.dumps({"id": f"p{i}", "pass": i < 2}) + "\n" for i in range(4)))
    (tmp_path / "graded_medium-eagle.jsonl").write_text("".join(json.dumps({"id": f"p{i}", "pass": i < 3}) + "\n" for i in range(4)))
    d = mp.write_eagle_report(tmp_path, unsupported_file=tmp_path / "nope.txt")
    assert d["accuracy_without"] == 0.5 and d["accuracy_with"] == 0.75
