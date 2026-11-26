"""Pure helpers that decide which cache entries a request may see and save."""
import hashlib
import json
import re

_TIME_WORDS = re.compile(
    r"\b(today|tonight|tomorrow|yesterday|now|current(ly)?|latest|recent|this (week|month|year)|"
    r"news|weather|price|stock|score|live|breaking|20[2-9]\d)\b",
    re.IGNORECASE,
)
_TAG_SPECIAL = re.compile(r"([,.<>{}\[\]\"':;!@#$%^&*()\-+=~| /\\])")


def context_hash(history: list[dict]) -> str:
    """Stable hash of the prior turns; an empty history hashes to a fixed value."""
    canon = json.dumps(
        [{"role": m.get("role"), "content": m.get("content")} for m in history],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canon.encode()).hexdigest()[:32]


def namespace(user_id: str | None) -> str:
    return user_id or "anon"


def is_time_sensitive(text: str) -> bool:
    return bool(_TIME_WORDS.search(text or ""))


def should_cache(used_tools: bool, text: str) -> bool:
    return not used_tools and not is_time_sensitive(text)


def _escape_tag(value: str) -> str:
    return _TAG_SPECIAL.sub(r"\\\1", value)


def build_knn_query(ns: str, ctx: str, top_k: int) -> str:
    return f"(@ns:{{{_escape_tag(ns)}}} @ctx:{{{_escape_tag(ctx)}}})=>[KNN {top_k} @embedding $vec AS score]"
