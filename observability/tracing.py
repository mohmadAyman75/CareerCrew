"""Optional Langfuse tracing with privacy-preserving metadata.

Tracing is disabled unless LANGFUSE_TRACING_ENABLED=true. Raw CV or resume
content is never sent to the tracer.
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def critic_trace(session_id: str, model_name: str):
    started = time.perf_counter()
    trace_id = str(uuid.uuid4())
    langfuse = None
    trace = None

    enabled = os.getenv("LANGFUSE_TRACING_ENABLED", "").lower() in {"1", "true", "yes"}
    if enabled:
        try:
            from langfuse import Langfuse

            langfuse = Langfuse(
                public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
                secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
                host=os.getenv("LANGFUSE_HOST"),
            )
            trace = langfuse.trace(
                name="careercrew-critic",
                id=trace_id,
                session_id=session_id,
                metadata={"agent": "critic", "model": model_name},
            )
        except Exception:
            langfuse = None
            trace = None

    result: dict = {
        "trace_id": trace_id,
        "agent": "critic",
        "model": model_name,
        "session_id": session_id,
        "status": "started",
    }
    try:
        yield result
    except Exception as exc:
        result["status"] = "error"
        result["error"] = type(exc).__name__
        if trace is not None:
            try:
                trace.update(
                    status_message=f"{type(exc).__name__}",
                    level="ERROR",
                )
            except Exception:
                pass
        raise
    else:
        result["status"] = "success"
    finally:
        result["duration_ms"] = int((time.perf_counter() - started) * 1000)
        if trace is not None:
            try:
                trace.update(
                    status_message=result["status"],
                    metadata={
                        "agent": "critic",
                        "model": model_name,
                        "duration_ms": result["duration_ms"],
                        "input_tokens": result.get("input_tokens"),
                        "output_tokens": result.get("output_tokens"),
                        "status": result["status"],
                    },
                )
            except Exception:
                pass
        if langfuse is not None:
            try:
                langfuse.flush()
            except Exception:
                pass
