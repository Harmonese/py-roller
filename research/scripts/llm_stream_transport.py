"""SSE fallback for saved prompt experiments; preserves raw wire responses."""

import hashlib
import json
import time
import urllib.error
import urllib.request

from pyroller.backends.llm import extract, key_for
from pyroller.hybrid.io import save_json


def decode_sse(lines):
    content, reasoning = [], []
    model = response_id = usage = finish = None
    done = False
    for raw in lines:
        line = raw.decode("utf-8").strip() if isinstance(raw, bytes) else raw.strip()
        if not line.startswith("data:"):
            continue
        value = line[5:].strip()
        if value == "[DONE]":
            done = True
            break
        item = json.loads(value)
        if "error" in item:
            raise ValueError("Streaming API error: " + str(item["error"]))
        model = item.get("model") or model
        response_id = item.get("id") or response_id
        usage = item.get("usage") or usage
        for choice in item.get("choices", []):
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta", {})
            text = delta.get("content")
            if isinstance(text, str):
                content.append(text)
            elif isinstance(text, list):
                content.extend(
                    p.get("text", "") for p in text if p.get("type") == "text"
                )
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            finish = choice.get("finish_reason") or finish
    if finish is None:
        raise ValueError(
            "Streaming response lacks finish_reason (DONE=" + str(done) + ")"
        )
    message = dict(content="".join(content))
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    return dict(
        id=response_id,
        model=model,
        usage=usage or {},
        choices=[dict(index=0, finish_reason=finish, message=message)],
    )


def complete_stream(config, request, folder, validate):
    request = dict(request, stream=True, stream_options=dict(include_usage=True))
    save_json(folder / "request.json", request)
    key = key_for(config)
    base = config.llm_base_url.rstrip("/")
    url = base if base.endswith("/chat/completions") else base + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(request, ensure_ascii=False).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    started = time.perf_counter()
    raw_lines, total = [], 0
    first_byte = None
    try:
        with (
            opener.open(req, timeout=config.llm_timeout) as response,
            (folder / "response.sse").open("wb") as wire,
        ):
            is_stream = "text/event-stream" in response.headers.get("Content-Type", "")
            for line in response:
                if first_byte is None:
                    first_byte = time.perf_counter() - started
                total += len(line)
                if total > 16 * 1024 * 1024:
                    raise ValueError("Streaming response exceeds 16 MiB")
                line = line.replace(key.encode(), b"[REDACTED]")
                wire.write(line)
                wire.flush()
                raw_lines.append(line)
        response = (
            decode_sse(raw_lines) if is_stream else json.loads(b"".join(raw_lines))
        )
    except urllib.error.HTTPError as exc:
        message = exc.read(8192).decode(errors="replace").replace(key, "[REDACTED]")
        save_json(
            folder / "error.json",
            dict(
                status=exc.code, message=message, seconds=time.perf_counter() - started
            ),
        )
        raise RuntimeError(f"LLM API returned HTTP {exc.code}") from None
    elapsed = time.perf_counter() - started
    save_json(folder / "response.json", response)
    prediction = extract(response)
    save_json(folder / "prediction.json", prediction)
    checked = validate(prediction)
    usage = response.get("usage") or {}
    metrics = dict(
        llm_api_seconds=elapsed,
        llm_cache_hits=0,
        first_byte_seconds=first_byte or 0.0,
        llm_prompt_tokens=usage.get("prompt_tokens", 0),
        llm_completion_tokens=usage.get("completion_tokens", 0),
    )
    save_json(
        folder / "call.json",
        dict(
            base_url=base,
            requested_model=config.llm_model,
            returned_model=response.get("model"),
            transport="direct SSE",
            seconds=elapsed,
            usage=usage,
            request_sha256=hashlib.sha256(
                json.dumps(request, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest(),
        ),
    )
    return checked, metrics
