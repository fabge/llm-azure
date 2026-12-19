"""Azure AI Foundry OpenAI provider for LLM with Entra ID auth."""

from llm.default_plugins.openai_models import AsyncChat, Chat, _Shared


def _get_entra_token() -> str:
    from azure.identity import DefaultAzureCredential, get_bearer_token_provider

    return get_bearer_token_provider(
        DefaultAzureCredential(),
        "https://cognitiveservices.azure.com/.default",
    )()


class AzureOpenAIShared(_Shared):
    """Shared functionality for Azure OpenAI models with Entra ID auth."""

    model_type = "Azure OpenAI Chat"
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
            model_name=model_name,
            api_base=endpoint,
            vision=True,
            supports_schema=True,
            supports_tools=True,
        )
        self.endpoint = endpoint
        self.api_key_name = api_key_name
        if api_key_name:
            self.needs_key = api_key_name
            self.key_env_var = f"LLM_{api_key_name.upper()}_KEY"

    def get_client(self, key=None, *, async_=False):
        client = super().get_client(key, async_=async_)
        if not self.api_key_name:
            client.api_key = _get_entra_token()
        return client


class AzureOpenAIChat(AzureOpenAIShared, Chat):
    """Sync chat model for OpenAI models on Azure AI Foundry."""


class AsyncAzureOpenAIChat(AzureOpenAIShared, AsyncChat):
    """Async chat model for OpenAI models on Azure AI Foundry."""
