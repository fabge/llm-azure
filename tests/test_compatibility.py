"""Compatibility tests against upstream llm (>=0.36) and llm-anthropic (>=0.30)."""

import asyncio
from types import SimpleNamespace

import httpx2
import llm
from openai.types.chat import ChatCompletion

import llm_azure
from llm_azure.anthropic import AsyncAzureAnthropicChat, AzureAnthropicChat
from llm_azure.openai import AsyncAzureOpenAIChat, AzureOpenAIChat


def _anthropic_events_and_final():
    events = [
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="thinking"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="thinking_delta", thinking="Reasoning"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="signature_delta", signature="sig-1"),
        ),
        SimpleNamespace(
            type="content_block_start",
            index=1,
            content_block=SimpleNamespace(type="tool_use", id="call-1", name="double"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=1,
            delta=SimpleNamespace(type="input_json_delta", partial_json='{"value": 2}'),
        ),
        SimpleNamespace(
            type="content_block_start",
            index=2,
            content_block=SimpleNamespace(type="text"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=2,
            delta=SimpleNamespace(type="text_delta", text="The result is 4"),
        ),
    ]

    class FinalMessage:
        def model_dump(self):
            return {
                "id": "message-1",
                "type": "message",
                "role": "assistant",
                "model": "claude-test",
                "content": [
                    {"type": "thinking", "thinking": "Reasoning", "signature": "sig-1"},
                    {
                        "type": "tool_use",
                        "id": "call-1",
                        "name": "double",
                        "input": {"value": 2},
                    },
                    {"type": "text", "text": "The result is 4"},
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }

    return events, FinalMessage()


def test_openai_structured_messages(monkeypatch):
    completion = ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-test",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Hello back"},
                },
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    )
    requests = []

    class Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            return completion

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    model = AzureOpenAIChat(
        model_id="azure-gpt",
        model_name="gpt-test",
        endpoint="https://example.com",
        api_key_name="azure",
    )
    monkeypatch.setattr(model, "get_client", lambda key=None, *, async_=False: client)

    response = model.prompt(
        messages=[llm.system("Be concise"), llm.user("Hello")],
        stream=False,
        key="test",
    )

    assert response.text() == "Hello back"
    assert requests[0]["messages"] == [
        {"role": "system", "content": "Be concise"},
        {"role": "user", "content": "Hello"},
    ]
    assert response.usage().input == 5
    assert response.usage().output == 2


def test_openai_get_client_inherits_upstream_httpx2_and_entra_auth(monkeypatch):
    monkeypatch.setattr("llm_azure.openai._get_entra_token", lambda: "entra-jwt")

    sync_model = AzureOpenAIChat(
        model_id="azure-gpt",
        model_name="gpt-test",
        endpoint="https://example.com/openai/v1/",
    )
    sync_client = sync_model.get_client()
    assert sync_client.api_key == "entra-jwt"
    assert sync_client.auth_headers == {"Authorization": "Bearer entra-jwt"}
    assert isinstance(sync_client._client, httpx2.Client)

    async_model = AsyncAzureOpenAIChat(
        model_id="azure-gpt",
        model_name="gpt-test",
        endpoint="https://example.com/openai/v1/",
    )
    async_client = async_model.get_client(async_=True)
    assert async_client.api_key == "entra-jwt"
    assert isinstance(async_client._client, httpx2.AsyncClient)

    keyed_model = AzureOpenAIChat(
        model_id="azure-gpt-key",
        model_name="gpt-test",
        endpoint="https://example.com/openai/v1/",
        api_key_name="azure",
    )
    keyed_client = keyed_model.get_client(key="explicit-key")
    assert keyed_client.api_key == "explicit-key"


def test_anthropic_delegates_structured_response_and_count_tokens(monkeypatch):
    events, final_message = _anthropic_events_and_final()
    requests = []

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            return iter(events)

        def get_final_message(self):
            return final_message

    class Messages:
        def stream(self, **kwargs):
            requests.append(kwargs)
            return Stream()

        def count_tokens(self, **kwargs):
            return SimpleNamespace(input_tokens=42)

    messages = Messages()
    client = SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages))
    model = AzureAnthropicChat(
        model_id="azure-claude",
        model_name="claude-test",
        endpoint="https://example.com",
    )
    monkeypatch.setattr(
        model,
        "_get_azure_client",
        lambda key=None, *, async_=False: client,
    )

    def double(value: int):
        return value * 2

    response = model.prompt(
        messages=[llm.user("Double 2")],
        tools=[double],
        stream=False,
    )

    assert response.text().strip() == "The result is 4"
    assert requests[0]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Double 2"}]},
    ]
    assert [type(part).__name__ for part in response.messages()[0].parts] == [
        "ReasoningPart",
        "ToolCallPart",
        "TextPart",
    ]
    assert response.messages()[0].parts[0].provider_metadata == {
        "anthropic": {"signature": "sig-1"},
    }
    assert response.tool_calls()[0].arguments == {"value": 2}
    assert response.usage().input == 10
    assert response.usage().output == 5
    assert model.count_tokens("Hello") == 42


def test_async_anthropic_delegates_structured_response(monkeypatch):
    events, final_message = _anthropic_events_and_final()

    class AsyncStream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def __aiter__(self):
            async def gen():
                for event in events:
                    yield event

            return gen()

        async def get_final_message(self):
            return final_message

    class AsyncMessages:
        def stream(self, **kwargs):
            return AsyncStream()

        async def count_tokens(self, **kwargs):
            return SimpleNamespace(input_tokens=17)

    messages = AsyncMessages()
    client = SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages))
    model = AsyncAzureAnthropicChat(
        model_id="azure-claude",
        model_name="claude-test",
        endpoint="https://example.com",
    )
    monkeypatch.setattr(
        model,
        "_get_azure_client",
        lambda key=None, *, async_=False: client,
    )

    def double(value: int):
        return value * 2

    async def run():
        response = model.prompt(
            messages=[llm.user("Double 2")],
            tools=[double],
            stream=False,
        )
        text = await response.text()
        tokens = await model.count_tokens("Hello")
        return text, tokens, await response.usage()

    text, tokens, usage = asyncio.run(run())
    assert text.strip() == "The result is 4"
    assert tokens == 17
    assert usage.input == 10
    assert usage.output == 5


def test_register_models_registers_sync_and_async(monkeypatch):
    monkeypatch.setattr(
        llm_azure,
        "_load_config",
        lambda: [
            {
                "model_id": "az-gpt",
                "model_name": "gpt-4o",
                "provider": "openai",
                "endpoint": "https://example.com/openai/v1/",
                "aliases": ["g"],
            },
            {
                "model_id": "az-claude",
                "model_name": "claude-opus",
                "provider": "anthropic",
                "endpoint": "https://example.com/anthropic/",
                "aliases": ["c"],
            },
        ],
    )
    registered = []
    llm_azure.register_models(lambda *args, **kwargs: registered.append((args, kwargs)))

    assert len(registered) == 2
    assert isinstance(registered[0][0][0], AzureOpenAIChat)
    assert isinstance(registered[0][0][1], AsyncAzureOpenAIChat)
    assert registered[0][1] == {"aliases": ["g"]}
    assert isinstance(registered[1][0][0], AzureAnthropicChat)
    assert isinstance(registered[1][0][1], AsyncAzureAnthropicChat)
    assert registered[1][1] == {"aliases": ["c"]}
