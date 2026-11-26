"""Build data/train.jsonl and data/test.jsonl (python -m bench.data)."""
import hashlib
import json
import os
import random
import re
from pathlib import Path

import datasets

MAX_CHARS = 1500
MIX = {"gsm8k": 0.35, "mmlu": 0.35, "open": 0.20, "code": 0.10}
LETTERS = "ABCD"


def _pool(source):
    """All usable (text, answer) pairs for a source, in dataset order."""
    ld = datasets.load_dataset
    if source == "gsm8k":
        rows = [(r["question"], r["answer"].split("####")[-1].strip()) for r in ld("openai/gsm8k", "main", split="test")]
    elif source == "mmlu":
        rows = [(r["question"] + "\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(r["choices"])),
                 LETTERS[r["answer"]]) for r in ld("cais/mmlu", "all", split="test")]
    else:
        name = "tatsu-lab/alpaca" if source == "open" else "sahil2801/CodeAlpaca-20k"
        rows = [(r["instruction"], None) for r in ld(name, split="train") if not r["input"].strip()]
    seen, out = set(), []
    for t, a in rows:
        if len(t) <= MAX_CHARS and t not in seen:
            seen.add(t)
            out.append((t, a))
    return out


def _counts(n):
    c = {s: round(f * n) for s, f in MIX.items()}
    c["gsm8k"] += n - sum(c.values())  # absorb rounding
    return c


def _row(split, source, i, text, answer, repeat_of=None):
    return {"id": f"{split}-{source}-{i}", "split": split, "source": source,
            "messages": [{"role": "user", "content": text}], "answer": answer, "repeat_of": repeat_of}


def _paraphrase_large(text):
    from openai import OpenAI
    c = OpenAI(base_url="http://localhost:4000", api_key=os.environ["LITELLM_MASTER_KEY"])
    r = c.chat.completions.create(
        model="large", max_tokens=300, temperature=0,
        messages=[{"role": "user", "content": "Rewrite this prompt in different words, keeping exactly the same "
                   "meaning, numbers and answer options. Reply with only the rewritten prompt.\n\n" + text}])
    return r.choices[0].message.content.strip()


def _numbers(t):
    return re.findall(r"\d+(?:\.\d+)?", t)


def _make_repeat(o, paraphrase):
    """Paraphrase that cannot change the answer: mmlu options stay verbatim, gsm8k keeps every number."""
    text = o["messages"][0]["content"]
    if o["source"] == "mmlu":
        lines = text.split("\n")
        return paraphrase("\n".join(lines[:-4])) + "\n" + "\n".join(lines[-4:])
    if o["source"] == "gsm8k":
        for _ in range(2):
            p = paraphrase(text)
            if set(_numbers(text)) <= set(_numbers(p)):
                return p
        return "Solve the following problem and give the final number.\n\n" + text
    return paraphrase(text)


def build_datasets(seed=7, n_train=500, n_test_unique=160, n_repeats=40, paraphrase=None):
    paraphrase = paraphrase or _paraphrase_large
    rng = random.Random(seed)
    tr_n, te_n = _counts(n_train), _counts(n_test_unique)
    train, test = [], []
    for s in MIX:
        pool = _pool(s)
        rng.shuffle(pool)
        need = tr_n[s] + te_n[s]
        if len(pool) < need:
            raise ValueError(f"{s}: need {need} prompts, have {len(pool)}")
        train += [_row("train", s, i, *p) for i, p in enumerate(pool[:tr_n[s]])]
        test += [_row("test", s, i, *p) for i, p in enumerate(pool[tr_n[s]:need])]
    rng.shuffle(train)
    rng.shuffle(test)

    cache_path = Path("data/paraphrases.json")
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for o in rng.sample(test, n_repeats):
        key = hashlib.sha256(o["messages"][0]["content"].encode()).hexdigest()
        if key not in cache:  # generated once, then reused
            cache[key] = _make_repeat(o, paraphrase)
            cache_path.parent.mkdir(exist_ok=True)
            cache_path.write_text(json.dumps(cache, indent=1))
        test.append({**o, "id": o["id"].replace("test-", "test-rep-", 1), "repeat_of": o["id"],
                     "messages": [{"role": "user", "content": cache[key]}]})
    for name, rows in (("train", train), ("test", test)):
        Path(f"data/{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    build_datasets()
