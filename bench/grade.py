"""Grade answers: exact match for gsm8k/mmlu, `large` as judge for open/code."""
import json
import os
import re
import time
from collections import deque
from pathlib import Path

import openai

from bench.run_tier import EXPECTED_MODEL, WrongModel, check_served

JUDGE_PROMPT = """You compare two answers to the same prompt.

PROMPT:
{prompt}

REFERENCE ANSWER:
{reference}

CANDIDATE ANSWER:
{candidate}

Is the candidate better than, as good as (tie), or worse than the reference?
Reply with exactly one word: BETTER, TIE or WORSE."""


def extract_number(text):
    m = re.findall(r"-?\d+(?:\.\d+)?", (text or "").replace(",", ""))
    return m[-1] if m else None


def extract_choice(text):
    t = text or ""
    alone = re.fullmatch(r"\s*\(?([A-Da-d])\)?[.)]?\s*", t)
    if alone:
        return alone.group(1).upper()
    m = (re.findall(r"answer\s*(?:is|:)?\s*\(?([A-D])\b", t, re.I)
         or re.findall(r"\(([A-D])\)", t, re.I)
         or re.findall(r"\b([A-D])\b", t))
    return m[-1].upper() if m else None


def grade_exact(prompt_row, answer_row):
    c = answer_row.get("content")
    if _blank(c):
        return False
    if prompt_row["source"] == "gsm8k":
        got = extract_number(c)
        return got is not None and float(got) == float(extract_number(prompt_row["answer"]))
    return extract_choice(c) == prompt_row["answer"]


def _blank(content):
    return content is None or not content.strip()


def judge_open(prompt_row, answer_row, reference_row, client):
    if _blank(answer_row.get("content")):
        return False
    if answer_row["tier"] == "large":
        return True
    msg = JUDGE_PROMPT.format(prompt=prompt_row["messages"][-1]["content"],
                              reference=reference_row["content"], candidate=answer_row["content"])
    raw = client.chat.completions.with_raw_response.create(
        model="large", max_tokens=300, temperature=0, messages=[{"role": "user", "content": msg}],
        extra_body={"disable_fallbacks": True})
    check_served("large", raw.headers)
    r = raw.parse()
    v = re.findall(r"BETTER|TIE|WORSE", (r.choices[0].message.content or "").upper())
    if not v:
        raise ValueError("unparseable verdict")
    return v[-1] != "WORSE"


def _read(path):
    out = []
    for l in (open(path) if Path(path).exists() else []):
        try:
            out.append(json.loads(l))
        except ValueError:
            pass  # torn last line
    return out


def _ref(path):
    return {r["id"]: r for r in _read(path) if r.get("error") is None}


def fresh_ids(answers_path, reference_path, graded_path):
    """Graded ids whose stored answer ts (ats) and reference ts (rts) match the current answer/reference rows."""
    ats = {a["id"]: a.get("ts") for a in _read(answers_path)}
    ref = _ref(reference_path)
    return {r["id"] for r in _read(graded_path)
            if "judge" in r and r["id"] in ats and r.get("ats") == ats[r["id"]]
            and r.get("rts") == (ref[r["id"]].get("ts") if r["id"] in ref else None)}


def require_fresh(prompts_path, tiers):
    """tiers: {name: (answers, reference, graded)}. Refuse unless every prompt id has a fresh graded row."""
    ids = {p["id"] for p in _read(prompts_path)}
    bad = []
    for t, (a, r, g) in tiers.items():
        miss = sorted(ids - fresh_ids(a, r, g))
        if miss:
            bad.append(f"{t}: {len(miss)} ids missing or stale (e.g. {miss[0]})")
    if bad:
        raise SystemExit("graded files incomplete or stale, regrade first (python -m bench.pipeline): " + "; ".join(bad))


def grade_file(prompts_path, answers_path, reference_answers_path, out_path, client=None,
               rpm=25, tpm=7000, sleep=time.sleep, clock=time.monotonic):
    """Append {"id","tier","pass"} per answered id; resumable, stops (SystemExit) on repeated rate limits."""
    prompts = {p["id"]: p for p in _read(prompts_path)}
    ref = _ref(reference_answers_path)
    out = Path(out_path)
    fails_path = Path(str(out_path) + ".fails")  # unparseable-verdict count per id, across runs
    fails = json.loads(fails_path.read_text()) if fails_path.exists() else {}
    graded = _read(out_path)
    fresh = fresh_ids(answers_path, reference_answers_path, out_path)
    keep = [r for r in graded if r["id"] in fresh]
    if len(keep) != len(graded):  # stale (answer or reference re-run): drop the row and its fail count, re-grade
        tmp = Path(str(out_path) + ".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in keep))
        os.replace(tmp, out)
        for r in graded:
            if r["id"] not in fresh:
                fails.pop(r["id"], None)
        fails_path.write_text(json.dumps(fails))
    done = fresh
    out.parent.mkdir(parents=True, exist_ok=True)
    last, window = None, deque()
    with out.open("a") as f:
        for a in _read(answers_path):
            note, judge = None, "none"
            p = prompts.get(a["id"])
            if p is None or a.get("error") is not None or a["id"] in done:
                continue
            if p["source"] in ("gsm8k", "mmlu"):
                ok = grade_exact(p, a)
            elif _blank(a.get("content")) or a["tier"] == "large":
                ok = not _blank(a.get("content"))
            elif a["id"] not in ref:
                continue  # no reference yet; graded on a later run
            else:
                client = client or openai.OpenAI(base_url="http://localhost:4000",
                                                 api_key=os.environ["LITELLM_MASTER_KEY"], max_retries=0)
                est = (len(p["messages"][-1]["content"]) + len(ref[a["id"]]["content"] or "") + len(a["content"])) // 4 + 400
                while True:  # throttle: rpm spacing and tokens-per-minute window
                    now = clock()
                    while window and now - window[0][0] >= 60:
                        window.popleft()
                    wait = max(0, last + 60 / rpm - now) if last is not None else 0
                    if window and sum(t for _, t in window) + est > tpm:
                        wait = max(wait, window[0][0] + 60 - now)
                    if wait <= 0:
                        break
                    sleep(wait)
                last = clock()
                window.append((last, est))
                tries = 0
                while True:
                    try:
                        ok = judge_open(p, a, ref[a["id"]], client)
                        judge = EXPECTED_MODEL["large"]
                        break
                    except (openai.RateLimitError, WrongModel):
                        tries += 1
                        if tries >= 5:
                            f.flush()
                            raise SystemExit(f"judge rate limit or wrong judge model after 5 tries; rerun to resume ({out_path})")
                        sleep(15 * tries)  # Groq limits tokens per 60 s window
                    except ValueError:
                        ok = None
                        break
                if ok is None:
                    fails[a["id"]] = fails.get(a["id"], 0) + 1
                    fails_path.write_text(json.dumps(fails))
                    if fails[a["id"]] < 3:
                        print(f"unparseable judge verdict for {a['id']} ({fails[a['id']]}/3)")
                        continue
                    note = "judge_unparseable"
                    ok = False
            row = {"id": a["id"], "tier": a["tier"], "pass": ok, "judge": judge, "ats": a.get("ts"),
                   "rts": ref[a["id"]].get("ts") if a["id"] in ref else None}
            if note:
                row["note"] = note
            f.write(json.dumps(row) + "\n")
            f.flush()
