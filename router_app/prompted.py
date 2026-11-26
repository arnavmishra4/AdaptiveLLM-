"""Prompted routing baselines (Qwen3-0.6B generating a label). Model loads on first call."""
_tok = _model = None

V1_PROMPT = 'You are a model-selection router. Analyze the user\'s input and select exactly one model.\n\nMODELS:\n- local-model: fast, cheap, runs locally. Good for simple writing, rewriting, summarization, formatting, basic coding, classification.\n- cloud-glm: slower, costs more, accessed via API. Use for deep reasoning, multi-step analysis, current/niche information, research synthesis, or when accuracy is critical.\n\nRULES:\n- Default to local-model unless the task clearly requires cloud-glm\'s strengths.\n- If uncertain, choose local-model.\n\nEXAMPLES:\nInput: "Fix the grammar in this paragraph."\nOutput: local-model\n\nInput: "Compare the economic policies of three countries and explain which approach worked best, citing recent data."\nOutput: cloud-glm\n\nInput: "Write a Python function to reverse a string."\nOutput: local-model\n\nInput: "What are the latest developments in quantum computing this year?"\nOutput: cloud-glm\n\nOUTPUT FORMAT:\nRespond with exactly one token: local-model OR cloud-glm\nNo punctuation, no explanation, no extra text.\n\nUSER INPUT:\n{user_input}\n'
V3_PROMPT = "You are a model-selection router. Pick the cheapest tier that can answer the user's input correctly.\n\nTIERS:\n- small: simple writing, rewriting, formatting, short factual questions, basic arithmetic.\n- medium: summarization, basic coding, standard multi-choice questions, moderate reasoning.\n- large: deep multi-step reasoning, hard math or proofs, complex code, research synthesis.\n\nDefault to small unless the task clearly needs more. Respond with exactly one word: small OR medium OR large.\n\nUSER INPUT:\n{user_input}\n"


def _generate(prompt: str, max_new_tokens: int = 10) -> str:
    global _tok, _model
    if _model is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
        _model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", device_map="auto")
    import torch

    ids = _tok.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt", enable_thinking=False,
    ).to(_model.device)
    with torch.no_grad():
        out = _model.generate(ids["input_ids"], max_new_tokens=max_new_tokens)
    return _tok.decode(out[0][ids["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def route_v1(text: str) -> str:
    # str.replace, not format: the prompt text must stay literal
    return "large" if "cloud-glm" in _generate(V1_PROMPT.replace("{user_input}", text)) else "small"


def route_prompted3(text: str) -> str:
    out = _generate(V3_PROMPT.replace("{user_input}", text)).lower()
    return next((t for t in ("large", "medium", "small") if t in out), "small")
