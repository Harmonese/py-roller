"""OpenAI-compatible transport and content-addressed, validated response cache."""

import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request
import urllib.error

from ..hybrid.io import atomic_write, save_json, read_json
from ..errors import InvalidInput, OperationFailed


def key_for(config):
    try:
        value = (
            config.llm_api_key_file.read_text(encoding="utf-8-sig").strip()
            if config.llm_api_key_file is not None
            else os.environ.get(config.llm_api_key_env, "")
        )
    except (OSError, UnicodeError) as exc:
        raise InvalidInput(
            "LLM API key file is unreadable; check llm_api_key_file", kind="llm_credentials",
            hint="Point --llm-api-key-file to a readable single-line key file, or unset it and use the configured key environment variable."
        ) from exc
    if (
        not value
        or not value.isascii()
        or any(ord(c) < 33 or ord(c) == 127 for c in value)
    ):
        raise InvalidInput(
            "LLM API key missing or invalid; configure llm_api_key_file or llm_api_key_env", kind="llm_credentials",
            hint=f"Set the {config.llm_api_key_env} environment variable or configure a readable llm_api_key_file."
        )
    return value


def preflight(config):
    """Return whether a credential-free online job must use existing caches only.

    The exact response identity needs CTC evidence. If some response is present,
    defer that exact check but forbid new model/separation work. No task index or
    weaker cache identity is used, and the final response is still validated.
    Explicit offline mode may compute local evidence without credentials.
    """
    if not config.llm_base_url or not config.llm_model:
        raise InvalidInput("LLM backend requires llm_base_url and llm_model", kind="llm_configuration",
            hint="Set llm_base_url and llm_model with py-roller config set, or pass --llm-base-url and --llm-model.")
    if config.offline:
        return False
    try:
        key_for(config)
    except ValueError:
        if not any((config.cache_dir / "llm").glob("*/response.json")):
            raise
        return True
    return False


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, code, "LLM API redirects are disabled", headers, fp
        )


def open_request(request, *, timeout):
    # A private opener preserves normal proxy/TLS handling without changing the
    # process-wide opener or forwarding Authorization to a redirected endpoint.
    return urllib.request.build_opener(_NoRedirect()).open(request, timeout=timeout)


def extract(response):
    try:
        choice = response["choices"][0]
        content = choice["message"].get("content")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("LLM response lacks a completion") from exc
    if choice.get("finish_reason") not in ("stop", None):
        raise InvalidInput(
            "LLM completion ended before a complete result: "
            + str(choice.get("finish_reason")), kind="llm_truncated",
            hint="Inspect llm/response.json. The provider did not return a complete answer; select a model or provider with sufficient output capacity."
        )
    if isinstance(content, list):
        content = "".join(x.get("text", "") for x in content if x.get("type") == "text")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM returned no final content")
    if content.strip().startswith("```"):
        import re

        content = re.sub(r"^```(?:json)?\s*", "", content.strip())
        content = re.sub(r"\s*```$", "", content)

    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError("Duplicate LLM JSON field: " + k)
            result[k] = v
        return result

    return json.loads(
        content,
        object_pairs_hook=pairs,
        parse_constant=lambda v: (_ for _ in ()).throw(
            ValueError("Invalid JSON number")
        ),
    )


def complete(config, request, output, validate, *, on_progress=None):
    if not config.llm_base_url or not config.llm_model:
        raise ValueError("LLM backend requires llm_base_url and llm_model")
    base = config.llm_base_url.rstrip("/")
    identity = dict(format=1, base_url=base, request=request)
    digest = hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    cache = Path(config.cache_dir) / "llm" / digest / "response.json"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "request.json", request)
    tick = time.perf_counter()
    cached = cache.exists()
    if on_progress is not None:
        on_progress(dict(type="progress", stage="llm", cached=cached, operation="replaying response" if cached else "requesting response"))
    if cached:
        response = read_json(cache)
    else:
        if config.offline:
            raise FileNotFoundError(
                "LLM response is not cached; offline mode makes no API requests"
            )
        key = key_for(config)
        url = base if base.endswith("/chat/completions") else base + "/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(request, ensure_ascii=False).encode(),
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with open_request(req, timeout=config.llm_timeout) as stream:
                raw = stream.read(16 * 1024 * 1024 + 1)
            if len(raw) > 16 * 1024 * 1024:
                raise ValueError("LLM response exceeds 16 MiB")
            response = json.loads(raw.decode().replace(key, "[REDACTED]"))
        except urllib.error.HTTPError as exc:
            try:
                body = (
                    exc.read(8192).decode(errors="replace").replace(key, "[REDACTED]")
                )
            except OSError:
                body = "HTTP error response body could not be read"
            finally:
                exc.close()
            save_json(output / "error.json", dict(status=exc.code, message=body))
            if 300 <= exc.code < 400:
                raise OperationFailed(
                    f"LLM API redirect (HTTP {exc.code}) refused; configure the final llm_base_url", kind="llm_redirect",
                    hint="Configure the final API base URL directly. Redirects are refused to protect credentials."
                ) from None
            hints = {
                401: ("llm_authentication", "Check your API key and the selected provider; inspect llm/error.json."),
                403: ("llm_authentication", "Check API key permissions and access to the selected model; inspect llm/error.json."),
                429: ("llm_rate_limit", "Check provider quota or rate limits, then start a new task; completed local evidence remains cached."),
            }
            kind, hint = hints.get(exc.code, ("llm_http", "Inspect llm/error.json and check the API base URL, model ID and provider status."))
            raise OperationFailed(
                f"LLM API returned HTTP {exc.code}; see llm/error.json", kind=kind, hint=hint
            ) from None
        except TimeoutError:
            raise OperationFailed("LLM API request timed out", kind="llm_timeout",
                hint="Check connectivity or increase --llm-timeout (maximum 1800 seconds), then start a new task to reuse local evidence.") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise OperationFailed("LLM API request timed out", kind="llm_timeout",
                    hint="Check connectivity or increase --llm-timeout, then start a new task to reuse local evidence.") from None
            raise OperationFailed(
                "LLM API connection failed: "
                + str(exc.reason).replace(key, "[REDACTED]"), kind="llm_connection",
                hint="Check the API URL, network, proxy environment variables and TLS certificates. Then retry as a new task."
            ) from None
        except (ValueError, UnicodeError) as exc:
            raise InvalidInput(f"Invalid LLM API response: {str(exc).replace(key, '[REDACTED]')}", kind="llm_response",
                hint="Check the endpoint and inspect the provider response. A complete JSON chat-completions response is required.") from None
    seconds = time.perf_counter() - tick
    save_json(output / "response.json", response)
    try:
        prediction = extract(response)
        save_json(output / "prediction.json", prediction)
        checked = validate(prediction)
    except InvalidInput:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise InvalidInput(f"Invalid LLM response: {exc}", kind="llm_response",
            hint="Inspect llm/response.json and llm/prediction.json if present. Check that the provider/model supports the requested structured result.") from exc
    if not cached:
        atomic_write(cache, json.dumps(response, ensure_ascii=False))
    usage = response.get("usage", {})
    metrics = dict(
        llm_api_seconds=0.0 if cached else seconds,
        llm_cache_hits=int(cached),
        llm_prompt_tokens=usage.get("prompt_tokens", 0),
        llm_completion_tokens=usage.get("completion_tokens", 0),
    )
    save_json(
        output / "call.json",
        dict(
            request_sha256=digest,
            base_url=base,
            requested_model=config.llm_model,
            returned_model=response.get("model"),
            cached=cached,
            seconds=seconds,
            usage=usage,
        ),
    )
    return checked, metrics
