"""Tests for the Gemini provider. Uses the REAL google-genai SDK types (not fakes)
for constructing test data wherever practical -- Gemini's Content/Part/FunctionCall
shapes are different enough from Anthropic/OpenAI's (role name is "model" not
"assistant", tool_result needs a function *name* looked up from the id, error
classes are structured differently) that hand-rolled fakes would risk silently
drifting from what the real SDK actually returns.
"""

import sys
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors
from google.genai import types

from mazu.llm.errors import (
    MazuAuthError,
    MazuContextLengthError,
    MazuRateLimitError,
    MazuTransientError,
)
from mazu.llm.providers.gemini_provider import (
    GeminiProvider,
    _classify_gemini_error,
    _parse_gemini_response,
    _to_gemini_contents,
    _to_gemini_tools,
)

# ---------------------------------------------------------------------------
# _to_gemini_contents
# ---------------------------------------------------------------------------


def test_plain_user_text_message():
    contents = _to_gemini_contents([{"role": "user", "content": "hello"}])
    assert len(contents) == 1
    assert contents[0].role == "user"
    assert contents[0].parts[0].text == "hello"


def test_assistant_role_becomes_model():
    contents = _to_gemini_contents(
        [{"role": "assistant", "content": [{"type": "text", "text": "hi there"}]}]
    )
    assert contents[0].role == "model"
    assert contents[0].parts[0].text == "hi there"


def test_tool_use_converts_to_function_call():
    contents = _to_gemini_contents(
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a.py"}}
                ],
            }
        ]
    )
    assert contents[0].role == "model"
    fc = contents[0].parts[0].function_call
    assert fc.name == "read_file"
    assert fc.args == {"path": "a.py"}


def test_tool_result_looks_up_function_name_from_prior_tool_use():
    """The core correctness risk in this conversion: Anthropic's tool_result block
    only carries a tool_use_id, but Gemini's function_response needs the function's
    *name* -- it must be looked up from the matching tool_use block seen earlier.
    """
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "call_abc", "name": "read_file", "input": {"path": "a.py"}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "call_abc", "content": "file contents"}],
        },
    ]
    contents = _to_gemini_contents(messages)
    assert contents[1].role == "user"
    fr = contents[1].parts[0].function_response
    assert fr.name == "read_file"
    assert fr.response == {"result": "file contents"}


def test_multiple_tool_calls_track_names_independently():
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "call_a", "name": "read_file", "input": {"path": "a.py"}},
                {"type": "tool_use", "id": "call_b", "name": "list_dir", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call_b", "content": "dir listing"},
                {"type": "tool_result", "tool_use_id": "call_a", "content": "file contents"},
            ],
        },
    ]
    contents = _to_gemini_contents(messages)
    responses = contents[1].parts
    assert responses[0].function_response.name == "list_dir"
    assert responses[1].function_response.name == "read_file"


# ---------------------------------------------------------------------------
# _to_gemini_tools
# ---------------------------------------------------------------------------


def test_empty_tools_returns_none():
    assert _to_gemini_tools([]) is None


def test_tool_schema_conversion():
    tools = _to_gemini_tools(
        [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
            }
        ]
    )
    assert len(tools) == 1
    decl = tools[0].function_declarations[0]
    assert decl.name == "read_file"
    assert decl.description == "Read a file"
    assert decl.parameters_json_schema == {
        "type": "object",
        "properties": {"path": {"type": "string"}},
    }


# ---------------------------------------------------------------------------
# _parse_gemini_response
# ---------------------------------------------------------------------------


def _make_response(parts, usage=None):
    content = types.Content(role="model", parts=parts)
    candidate = types.Candidate(content=content)
    return types.GenerateContentResponse(candidates=[candidate], usage_metadata=usage)


def test_parse_text_only_response():
    response = _make_response([types.Part.from_text(text="hello world")])
    result = _parse_gemini_response(response)
    assert result.stop_reason == "end_turn"
    assert result.content == [{"type": "text", "text": "hello world"}]


def test_parse_function_call_response():
    response = _make_response(
        [types.Part.from_function_call(name="read_file", args={"path": "a.py"})]
    )
    result = _parse_gemini_response(response)
    assert result.stop_reason == "tool_use"
    assert len(result.content) == 1
    block = result.content[0]
    assert block["type"] == "tool_use"
    assert block["name"] == "read_file"
    assert block["input"] == {"path": "a.py"}
    assert block["id"]  # synthesized id is non-empty


def test_parse_usage_metadata():
    usage = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100, candidates_token_count=50
    )
    response = _make_response([types.Part.from_text(text="hi")], usage=usage)
    result = _parse_gemini_response(response)
    assert result.usage == {
        "input_tokens": 100,
        "output_tokens": 50,
        "cached_content_token_count": 0,
    }


def test_parse_usage_metadata_with_cached_content():
    """Gemini's implicit prompt-prefix caching reports a real, non-zero
    cached_content_token_count -- must be surfaced, not dropped, so cost/usage
    reporting can see it (see mazu.llm.client.extract_cache_tokens)."""
    usage = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=1000, candidates_token_count=50, cached_content_token_count=800
    )
    response = _make_response([types.Part.from_text(text="hi")], usage=usage)
    result = _parse_gemini_response(response)
    assert result.usage == {
        "input_tokens": 1000,
        "output_tokens": 50,
        "cached_content_token_count": 800,
    }


def test_parse_missing_usage_metadata_does_not_crash():
    response = _make_response([types.Part.from_text(text="hi")], usage=None)
    result = _parse_gemini_response(response)
    assert result.usage == {}


# ---------------------------------------------------------------------------
# _classify_gemini_error
# ---------------------------------------------------------------------------


def _make_api_error(code: int, message: str = "error") -> genai_errors.APIError:
    return genai_errors.APIError(code=code, response_json={"error": {"message": message}})


def test_401_maps_to_auth_error():
    assert isinstance(_classify_gemini_error(_make_api_error(401)), MazuAuthError)


def test_403_maps_to_auth_error():
    assert isinstance(_classify_gemini_error(_make_api_error(403)), MazuAuthError)


def test_429_maps_to_rate_limit_error():
    assert isinstance(_classify_gemini_error(_make_api_error(429)), MazuRateLimitError)


def test_500_maps_to_transient_error():
    assert isinstance(_classify_gemini_error(_make_api_error(500)), MazuTransientError)


def test_context_length_hint_in_message_maps_to_context_length_error():
    err = _make_api_error(400, "the request exceeds the maximum context length allowed")
    assert isinstance(_classify_gemini_error(err), MazuContextLengthError)


def test_non_api_error_still_wrapped():
    from mazu.llm.errors import MazuAPIError

    result = _classify_gemini_error(RuntimeError("something else"))
    assert isinstance(result, MazuAPIError)
    assert not isinstance(result, (MazuAuthError, MazuRateLimitError, MazuTransientError))


# ---------------------------------------------------------------------------
# GeminiProvider._get_client()
# ---------------------------------------------------------------------------


def test_missing_package_raises_clean_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-fake")
    monkeypatch.setitem(sys.modules, "google.genai", None)
    monkeypatch.setitem(sys.modules, "google", None)
    provider = GeminiProvider()
    with pytest.raises(MazuAuthError, match="google-genai package isn't installed"):
        provider._get_client()


def test_missing_api_key_raises_clean_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    provider = GeminiProvider()
    with pytest.raises(MazuAuthError, match="GEMINI_API_KEY"):
        provider._get_client()


def test_non_ascii_key_raises_clean_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sənin-key-in")
    provider = GeminiProvider()
    with pytest.raises(MazuAuthError, match="non-ASCII"):
        provider._get_client()


# ---------------------------------------------------------------------------
# GeminiProvider.run_turn / run_forced_tool (mocked client, real response shapes)
# ---------------------------------------------------------------------------


def test_run_turn_returns_parsed_response(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-fake")
    provider = GeminiProvider()
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = _make_response(
        [types.Part.from_text(text="hello")]
    )
    provider._client = fake_client

    response = provider.run_turn([{"role": "user", "content": "hi"}], "sys", [], "gemini-2.0-flash")

    assert response.stop_reason == "end_turn"
    assert response.content == [{"type": "text", "text": "hello"}]


def test_run_turn_wraps_sdk_errors(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-fake")
    provider = GeminiProvider()
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = _make_api_error(401)
    provider._client = fake_client

    with pytest.raises(MazuAuthError):
        provider.run_turn([{"role": "user", "content": "hi"}], "sys", [], "gemini-2.0-flash")


def test_run_forced_tool_extracts_matching_call(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-fake")
    provider = GeminiProvider()
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = _make_response(
        [types.Part.from_function_call(name="my_tool", args={"x": 1})]
    )
    provider._client = fake_client

    tool = {"name": "my_tool", "description": "d", "input_schema": {}}
    result, usage = provider.run_forced_tool([{"role": "user", "content": "hi"}], "sys", tool, "gemini-2.0-flash")

    assert result == {"x": 1}
    assert isinstance(usage, dict)


# ---------------------------------------------------------------------------
# Live Gemini streaming
# ---------------------------------------------------------------------------


@pytest.fixture
def streaming_provider():
    provider = GeminiProvider()
    provider._client = MagicMock()
    return provider


def test_stream_delivers_visible_parts_before_advancing(streaming_provider):
    received = []
    early = types.GenerateContentResponseUsageMetadata(prompt_token_count=10)
    final = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=12, candidates_token_count=5, cached_content_token_count=7
    )

    def chunks():
        yield _make_response([types.Part(text="plan", thought=True)], early)
        assert received == []
        yield _make_response([types.Part(text="ning", thought=True), types.Part(text="Hel")])
        assert received == ["Hel"]
        yield types.GenerateContentResponse(candidates=[types.Candidate()])
        yield _make_response([types.Part(text="lo"), types.Part(text="!"), types.Part(text="")])
        assert received == ["Hel", "lo", "!"]
        yield types.GenerateContentResponse(usage_metadata=final)
        yield types.GenerateContentResponse()

    models = streaming_provider._client.models
    models.generate_content_stream.return_value = chunks()
    messages = [{"role": "user", "content": "hi"}]
    tool = {"name": "read", "description": "read file", "input_schema": {}}
    response = streaming_provider.run_turn_stream(
        messages, "sys", [tool], "gemini-3-flash", received.append, effort="high"
    )
    assert response.content == [
        {"type": "reasoning", "text": "planning"},
        {"type": "text", "text": "Hello!"},
    ]
    assert response.stop_reason == "end_turn"
    assert response.usage == {
        "input_tokens": 12,
        "output_tokens": 5,
        "cached_content_token_count": 7,
    }
    request = models.generate_content_stream.call_args.kwargs
    assert request["model"] == "gemini-3-flash"
    assert request["contents"] == _to_gemini_contents(messages)
    assert request["config"].system_instruction == "sys"
    assert request["config"].tools == _to_gemini_tools([tool])
    assert request["config"].thinking_config.thinking_level == types.ThinkingLevel.HIGH
    models.generate_content.assert_not_called()


@pytest.mark.parametrize("metadata_only", [False, True])
def test_stream_without_content(streaming_provider, metadata_only):
    usage = types.GenerateContentResponseUsageMetadata(prompt_token_count=8)
    chunks = [types.GenerateContentResponse(usage_metadata=usage)] if metadata_only else []
    streaming_provider._client.models.generate_content_stream.return_value = iter(chunks)
    received = []
    result = streaming_provider.run_turn_stream([], "", [], "model", received.append)
    assert received == []
    assert result.stop_reason == "end_turn"
    assert result.content == []
    expected = {"input_tokens": 8, "output_tokens": 0, "cached_content_token_count": 0}
    assert result.usage == (expected if metadata_only else {})


def test_stream_matches_complete_tool_calls(streaming_provider):
    def call(path, call_id=None):
        return types.Part(function_call=types.FunctionCall(id=call_id, name="read", args={"path": path}))

    parts = [types.Part(text="Checking"), call("a", "explicit"), call("b"), call("c")]
    models = streaming_provider._client.models
    models.generate_content.return_value = _make_response(parts)
    models.generate_content_stream.return_value = iter(
        [
            _make_response([types.Part(text="Check")]),
            _make_response([types.Part(text="ing"), parts[1]]),
            _make_response(parts[2:]),
        ]
    )
    received = []
    result = streaming_provider.run_turn_stream([], "", [], "model", received.append)
    assert result == streaming_provider.run_turn([], "", [], "model")
    assert received == ["Check", "ing"]
    assert result.stop_reason == "tool_use"
    assert [block["id"] for block in result.content[1:]] == ["explicit", "read_2", "read_3"]
    assert [block["input"]["path"] for block in result.content[1:]] == ["a", "b", "c"]


def test_stream_combines_arguments_for_same_call_id(streaming_provider):
    streaming_provider._client.models.generate_content_stream.return_value = (
        _make_response(
            [
                types.Part(
                    function_call=types.FunctionCall(
                        id="one",
                        name="write",
                        args=args,
                    )
                )
            ]
        )
        for args in ({"path": "x"}, {"content": "hello"})
    )
    received = []
    result = streaming_provider.run_turn_stream([], "", [], "model", received.append)
    assert received == []
    assert result.content == [
        {
            "type": "tool_use",
            "id": "one",
            "name": "write",
            "input": {"path": "x", "content": "hello"},
        }
    ]


@pytest.mark.parametrize("visible", [False, True])
def test_stream_retries_only_before_visible_text(streaming_provider, monkeypatch, visible):
    from mazu.llm import client

    monkeypatch.setattr(client, "_resolve_provider", lambda _: ("gemini", streaming_provider, "model"))
    monkeypatch.setattr(client.time, "sleep", lambda _: None)

    def interrupted():
        yield _make_response([types.Part(text="first", thought=not visible)])
        raise _make_api_error(503)

    stream = streaming_provider._client.models.generate_content_stream
    stream.side_effect = [interrupted(), iter([_make_response([types.Part(text="retry")])])]
    received = []
    if visible:
        with pytest.raises(MazuTransientError):
            client.run_turn_stream([], "", [], received.append)
        assert received == ["first"]
        assert stream.call_count == 1
    else:
        result = client.run_turn_stream([], "", [], received.append)
        assert result.content == [{"type": "text", "text": "retry"}]
        assert received == ["retry"]
        assert stream.call_count == 2


def test_stream_maps_open_error_and_propagates_callback_error(streaming_provider):
    stream = streaming_provider._client.models.generate_content_stream
    stream.side_effect = _make_api_error(429)
    with pytest.raises(MazuRateLimitError):
        streaming_provider.run_turn_stream([], "", [], "model", print)

    stream.side_effect = None
    stream.return_value = iter([_make_response([types.Part(text="hi")])])
    callback = MagicMock(side_effect=ValueError("callback failed"))
    with pytest.raises(ValueError, match="callback failed"):
        streaming_provider.run_turn_stream([], "", [], "model", callback)


# ---------------------------------------------------------------------------
# GeminiProvider.list_models()
# ---------------------------------------------------------------------------


def _make_model(name: str, supported_actions=("generateContent",)) -> types.Model:
    return types.Model(name=name, supported_actions=list(supported_actions))


def test_list_models_strips_models_prefix_and_sorts(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-fake")
    provider = GeminiProvider()
    fake_client = MagicMock()
    fake_client.models.list.return_value = [
        _make_model("models/gemini-2.0-flash"),
        _make_model("models/gemini-2.5-pro"),
    ]
    provider._client = fake_client

    assert provider.list_models() == ["gemini-2.0-flash", "gemini-2.5-pro"]


def test_list_models_excludes_models_without_generate_content(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-fake")
    provider = GeminiProvider()
    fake_client = MagicMock()
    fake_client.models.list.return_value = [
        _make_model("models/gemini-2.0-flash", supported_actions=("generateContent",)),
        _make_model("models/text-embedding-004", supported_actions=("embedContent",)),
    ]
    provider._client = fake_client

    assert provider.list_models() == ["gemini-2.0-flash"]


def test_list_models_wraps_sdk_errors(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-fake")
    provider = GeminiProvider()
    fake_client = MagicMock()
    fake_client.models.list.side_effect = _make_api_error(401)
    provider._client = fake_client

    with pytest.raises(MazuAuthError):
        provider.list_models()
