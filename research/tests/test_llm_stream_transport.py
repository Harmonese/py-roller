import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from llm_stream_transport import decode_sse


def event(**kwargs):
    return "data: " + json.dumps(kwargs)


def test_stream_reassembles_content_usage_and_finish():
    result = decode_sse(
        [
            ": keepalive",
            event(model="test", choices=[dict(delta=dict(content='{"instances":'))]),
            event(choices=[dict(delta=dict(content="[]}"), finish_reason="stop")]),
            event(choices=[], usage=dict(prompt_tokens=5)),
            "data: [DONE]",
        ]
    )
    assert result["choices"][0]["message"]["content"] == '{"instances":[]}'
    assert result["usage"]["prompt_tokens"] == 5 and result["model"] == "test"


def test_missing_finish_is_not_a_completed_result():
    with pytest.raises(ValueError):
        decode_sse([event(choices=[dict(delta=dict(content="{}"))]), "data: [DONE]"])


def test_stream_error_is_preserved():
    with pytest.raises(ValueError, match="overloaded"):
        decode_sse([event(error=dict(message="overloaded"))])
