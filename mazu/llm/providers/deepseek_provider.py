import json
import os
import urllib.error
import urllib.request

from mazu.llm.errors import MazuAPIError, MazuAuthError
from mazu.llm.providers.openai_compatible import OpenAICompatibleProvider


class DeepSeekProvider(OpenAICompatibleProvider):
    # DeepSeek's chat-completions API officially supports `reasoning_effort`
    # ("none", "low", "high", "max"; "medium" maps to "high" upstream) to
    # control Thinking Mode depth.
    supports_reasoning_effort = True

    def __init__(self):
        super().__init__(
            base_url="https://api.deepseek.com",
            api_key_env="DEEPSEEK_API_KEY",
            provider_label="deepseek:",
        )

    def get_balance(self, timeout: float = 10.0) -> dict:
        """Queries DeepSeek's official free `GET /user/balance` endpoint and returns
        the live account balance JSON (`is_available`, `balance_infos`).
        """
        from mazu.config import load_config

        load_config()
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise MazuAuthError(f"{self.api_key_env} is not set.")
        req = urllib.request.Request(
            f"{self.base_url}/user/balance",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise MazuAuthError(f"DeepSeek balance auth failed (HTTP {e.code}).") from e
            raise MazuAPIError(f"DeepSeek balance request failed (HTTP {e.code}).") from e
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            raise MazuAPIError(f"DeepSeek balance request failed: {e}") from e

    def supports_vision_for(self, model_name: str) -> bool:
        # DeepSeek's naming convention marks its vision-capable models explicitly
        # (e.g. "deepseek-v4-flash-vision-exp", seen live in its own /v1/models
        # response) -- its mainline chat/reasoner models are text-only. Real bug
        # found live: attaching an image while chatting with a plain
        # deepseek:deepseek-chat session produced a raw provider error instead of
        # any upfront warning; this is a best-effort, UI-only signal (see
        # Provider.supports_vision_for's docstring), not a request gate.
        return "vision" in model_name.lower()
