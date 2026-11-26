"""One Langfuse trace per /chat. A full no-op unless both keys are set."""
import os

from langfuse import Langfuse, propagate_attributes

_client = None


def trace_chat(user_id, text, tier, cache_hit, latency_s, reply, error):
    if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        return
    global _client
    if _client is None:
        _client = Langfuse(host=os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com"))
    meta = {  # propagated metadata values must be strings
        "tier": tier,
        "cache_hit": str(cache_hit),
        "router_threshold": os.environ.get("ROUTER_THRESHOLD", "0.5"),
    }
    with propagate_attributes(
        user_id=user_id,
        trace_name="chat",
        tags=[f"tier:{tier}", f"cache:{'hit' if cache_hit else 'miss'}"],
        metadata=meta,
    ):
        with _client.start_as_current_observation(
            name="chat",
            input=text,
            output=reply,
            level="ERROR" if error else None,
            status_message=error,
            metadata={"latency_s": latency_s},
        ):
            pass
