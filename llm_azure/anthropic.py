"""Azure AI Foundry Anthropic provider for LLM."""

from types import FunctionType

from llm_anthropic import AsyncClaudeMessages, ClaudeMessages


def _bind_client(upstream_fn, symbol: str, client):
    """Bind upstream's inline Anthropic client constructor to our Azure client.

    llm-anthropic builds its client inline (``Anthropic(...)`` / ``AsyncAnthropic(...)``)
    and offers no seam to supply our own, so we execute upstream's code object with
    that global bound to a factory returning our ``AnthropicFoundry`` client.
    """
    if symbol not in upstream_fn.__code__.co_names:
        raise RuntimeError(
            f"llm-anthropic no longer references {symbol} in {upstream_fn.__name__}()",
        )

    used = False

    def factory(*args, **kwargs):
        nonlocal used
        used = True
        return client

    bound_globals = dict(upstream_fn.__globals__)
    bound_globals[symbol] = factory
    bound = FunctionType(
        upstream_fn.__code__,
        bound_globals,
        upstream_fn.__name__,
        upstream_fn.__defaults__,
        upstream_fn.__closure__,
    )
    bound.__kwdefaults__ = upstream_fn.__kwdefaults__
    return bound, lambda: used


class AzureAnthropicShared:
    """Shared functionality for Anthropic models on Azure AI Foundry."""

    model_type = "Azure Anthropic"
    needs_key = None
    key_env_var = None

    def __str__(self):
        return f"{self.model_type}: {self.model_id}"

    def __init__(
        self,
        model_id: str,
        model_name: str,
        endpoint: str,
        api_key_name: str | None = None,
    ):
        super().__init__(
            model_id=model_id,
            claude_model_id=model_name,
            supports_images=True,
            supports_pdf=True,
            base_url=endpoint,
        )
        # Override parent's model_id (which adds "anthropic/" prefix)
        self.model_id = model_id
        self.endpoint = endpoint
        self.api_key_name = api_key_name
        if api_key_name:
            self.needs_key = api_key_name
            self.key_env_var = f"LLM_{api_key_name.upper()}_KEY"

    def _get_azure_client(self, key=None, *, async_=False):
        """Get AnthropicFoundry client with API key or Entra ID auth."""
        if async_:
            from anthropic import AsyncAnthropicFoundry as ClientClass
        else:
            from anthropic import AnthropicFoundry as ClientClass

        if self.api_key_name and key:
            return ClientClass(api_key=key, base_url=self.endpoint)

        from azure.identity import DefaultAzureCredential, get_bearer_token_provider

        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(),
            "https://cognitiveservices.azure.com/.default",
        )
        return ClientClass(
            azure_ad_token_provider=token_provider,
            base_url=self.endpoint,
        )


class AzureAnthropicChat(AzureAnthropicShared, ClaudeMessages):
    """Sync chat model for Anthropic models on Azure AI Foundry."""

    def execute(self, prompt, stream, response, conversation, key=None):
        client = self._get_azure_client(
            self.get_key(key) if self.api_key_name else None,
        )
        fn, was_used = _bind_client(ClaudeMessages.execute, "Anthropic", client)
        yield from fn(self, prompt, stream, response, conversation, key)
        if not was_used():
            raise RuntimeError("llm-anthropic no longer builds its client in execute()")

    def count_tokens(self, prompt=None, *, conversation=None, key=None, **kwargs):
        client = self._get_azure_client(
            self.get_key(key) if self.api_key_name else None,
        )
        fn, was_used = _bind_client(ClaudeMessages.count_tokens, "Anthropic", client)
        result = fn(self, prompt=prompt, conversation=conversation, key=key, **kwargs)
        if not was_used():
            raise RuntimeError(
                "llm-anthropic no longer builds its client in count_tokens()",
            )
        return result


class AsyncAzureAnthropicChat(AzureAnthropicShared, AsyncClaudeMessages):
    """Async chat model for Anthropic models on Azure AI Foundry."""

    async def execute(self, prompt, stream, response, conversation, key=None):
        client = self._get_azure_client(
            self.get_key(key) if self.api_key_name else None,
            async_=True,
        )
        fn, was_used = _bind_client(
            AsyncClaudeMessages.execute,
            "AsyncAnthropic",
            client,
        )
        async for chunk in fn(self, prompt, stream, response, conversation, key):
            yield chunk
        if not was_used():
            raise RuntimeError(
                "llm-anthropic no longer builds its client in async execute()",
            )

    async def count_tokens(self, prompt=None, *, conversation=None, key=None, **kwargs):
        client = self._get_azure_client(
            self.get_key(key) if self.api_key_name else None,
            async_=True,
        )
        fn, was_used = _bind_client(
            AsyncClaudeMessages.count_tokens,
            "AsyncAnthropic",
            client,
        )
        result = await fn(
            self,
            prompt=prompt,
            conversation=conversation,
            key=key,
            **kwargs,
        )
        if not was_used():
            raise RuntimeError(
                "llm-anthropic no longer builds its client in async count_tokens()",
            )
        return result
