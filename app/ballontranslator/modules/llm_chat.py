"""Chat Completions transport for the bundled Ollama service."""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .context.errors import provider_error_message
from .context.token_usage import format_completion_token_usage
from .exceptions import (
    LLMAuthenticationError,
    LLMOutputLimitError,
    LLMRequestStopped,
    LLMUserActionRequiredError,
)
from ballontranslator.utils.llm_profiles import (
    LLMProfile,
    PROVIDER_DEFAULTS,
    THINKING_AUTO,
    THINKING_DISABLED,
    normalize_thinking_level,
)

from ballontranslator.utils.portable_models import LOCAL_OLLAMA_URL, QWEN_MODEL, QWEN_PROFILE

OPENAI_MAX_TOKENS_MODELS = frozenset({
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4o",
    "gpt-4o-mini",
})
_CHAT_COMPLETIONS_SUFFIX = '/chat/completions'


def _normalized_base_url(url: str) -> str:
    return str(url or '').strip().rstrip('/')


def _openai_sdk_base_url(url: str) -> str:
    """Return the API base expected by the OpenAI SDK chat resource.

    Provider documentation often presents the complete HTTP endpoint, while
    ``client.chat.completions.create`` adds that endpoint path itself.

    >>> _openai_sdk_base_url('https://example.test/v1/chat/completions/')
    'https://example.test/v1'
    >>> _openai_sdk_base_url('https://example.test/v1')
    'https://example.test/v1'
    """
    base_url = str(url or '').strip()
    endpoint_url = base_url.rstrip('/')
    if endpoint_url.endswith(_CHAT_COMPLETIONS_SUFFIX):
        parent_url = endpoint_url[:-len(_CHAT_COMPLETIONS_SUFFIX)]
        if parent_url:
            return parent_url
    return base_url


def _uses_provider_base_url(base_url: str, provider: str) -> bool:
    provider_url = _normalized_base_url(
        PROVIDER_DEFAULTS[provider]['base_url']
    ).lower()
    base_url = _normalized_base_url(base_url).lower()
    return base_url == provider_url or base_url.startswith(
        f'{provider_url}/'
    )


def gpt_model_version(model: str) -> Optional[Tuple[int, int]]:
    """Recognize GPT IDs, including gateway namespaces and model suffixes.

    >>> gpt_model_version('openai/gpt-5.6-luna')
    (5, 6)
    >>> gpt_model_version('gpt-4o-mini')
    (4, 0)
    >>> gpt_model_version('custom-gpt-6') is None
    True
    """
    name = str(model or '').strip().rsplit('/', 1)[-1].lower()
    match = re.match(r'^gpt-(\d+)(?:\.(\d+)|o)?(?:[-:]|$)', name)
    return (int(match[1]), int(match[2] or 0)) if match else None


def openai_chat_completion_args(
    profile: LLMProfile,
    model: str,
) -> Dict[str, Any]:
    """Map provider-neutral profile values to OpenAI chat API arguments.

    Native OpenAI models default to ``max_completion_tokens`` so future model
    names do not need version-pattern guesses. Only explicitly listed older
    models and compatibility endpoints retain ``max_tokens``. GPT-5.5+ models
    omit temperature and top_p regardless of the endpoint, including gateways.

    >>> profile = LLMProfile.from_provider('OpenAI')
    >>> openai_chat_completion_args(profile, 'gpt-5.5')
    {'max_completion_tokens': 8192}
    >>> openai_chat_completion_args(profile, 'gpt-4o')['temperature']
    0.1
    """
    base_url = _normalized_base_url(_openai_sdk_base_url(profile.base_url))
    openai_base_url = _normalized_base_url(
        PROVIDER_DEFAULTS['OpenAI']['base_url']
    )
    model_name = str(model or '').strip().rsplit('/', 1)[-1].lower()
    is_native_openai = not base_url or base_url == openai_base_url
    args: Dict[str, Any] = {}
    gpt_version = gpt_model_version(model)
    if gpt_version is None or gpt_version < (5, 5):
        args['top_p'] = float(profile.top_p)
        args['temperature'] = float(profile.temperature)
    token_limit_key = (
        'max_completion_tokens'
        if is_native_openai and model_name not in OPENAI_MAX_TOKENS_MODELS
        else 'max_tokens'
    )
    args[token_limit_key] = int(profile.max_tokens)

    thinking_level = normalize_thinking_level(profile.thinking_level)
    if thinking_level == THINKING_AUTO:
        return args
    if thinking_level != THINKING_DISABLED:
        args['reasoning_effort'] = thinking_level
        return args
    if _uses_provider_base_url(base_url, 'DeepSeek'):
        args['extra_body'] = {'thinking': {'type': 'disabled'}}
    elif _uses_provider_base_url(base_url, 'OpenRouter'):
        args['extra_body'] = {'reasoning': {'effort': 'none'}}
    else:
        args['reasoning_effort'] = 'none'
    return args


def openai_json_response_format(
    profile: LLMProfile,
    name: str,
    schema: Dict[str, Any],
) -> Dict[str, Any]:
    """Build the profile-compatible JSON response format.

    >>> profile = LLMProfile.from_provider('LM Studio')
    >>> openai_json_response_format(profile, 'demo', {'type': 'object'})['type']
    'json_schema'
    >>> profile.json_schema_response_format = False
    >>> openai_json_response_format(profile, 'demo', {})
    {'type': 'json_object'}
    """
    if not profile.json_schema_response_format:
        return {'type': 'json_object'}
    return {
        'type': 'json_schema',
        'json_schema': {
            'name': name,
            'strict': True,
            'schema': schema,
        },
    }


@dataclass(frozen=True)
class LLMChatResult:
    content: str
    usage: Any = None
    finish_reason: str = ''
    prompt_cache_diagnostics: object = None


class LLMChatRequestError(RuntimeError):
    """A normalized provider status error from Chat Completions."""

    def __init__(self, provider_error: Exception) -> None:
        self.provider_error = provider_error
        super().__init__(provider_error_message(provider_error))


class LLMChatRequester:
    """Issue a local Qwen request. The translator owns prompts and retries.

    >>> LLMChatRequester().client is None
    True
    """

    dummy_api_key = 'dummy-key'

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.client: Any = None
        self.stop_event: Optional[threading.Event] = None

    def set_stop_event(
        self,
        stop_event: Optional[threading.Event],
    ) -> None:
        self.stop_event = stop_event

    def _wait(self, seconds: float) -> None:
        if seconds <= 0:
            return
        if self.stop_event is not None:
            if self.stop_event.wait(seconds):
                raise LLMRequestStopped()
            return
        time.sleep(seconds)

    @staticmethod
    def _openai_module() -> Any:
        import openai  # type: ignore

        return openai

    @staticmethod
    def _http_client() -> Any:
        import httpx

        return httpx.Client(trust_env=False, follow_redirects=False)

    def _initialize_client(self, profile: LLMProfile) -> Any:
        # Never forward credentials from an older profile to the local service.
        if self.client is None:
            self.client = self._openai_module().OpenAI(
                api_key=self.dummy_api_key,
                base_url=LOCAL_OLLAMA_URL + '/v1',
                http_client=self._http_client(),
            )
        return self.client

    def _check_request_current(self, stop_event: Optional[threading.Event]) -> None:
        if stop_event is not self.stop_event or (stop_event is not None and stop_event.is_set()):
            raise LLMRequestStopped()

    def _check_local_request(self, profile: LLMProfile, api_args: Dict[str, Any]) -> None:
        """Validate the actual request, including per-call model overrides, before creating a client."""
        if profile.id != QWEN_PROFILE or profile.backend != 'openai':
            raise LLMUserActionRequiredError('便携版 Qwen 仅支持 local-manga 的 OpenAI 兼容接口。')
        base_url = _openai_sdk_base_url(profile.base_url).rstrip('/')
        if base_url != LOCAL_OLLAMA_URL + '/v1':
            raise LLMUserActionRequiredError(f'便携版 Qwen 的接口地址须为 {LOCAL_OLLAMA_URL}/v1。')
        model = api_args.get('model')
        if (model != QWEN_MODEL or profile.model != QWEN_MODEL
                or (api_args.get('extra_body') or {}).get('model', model) != QWEN_MODEL):
            raise LLMUserActionRequiredError(f'便携版 Qwen 的模型须为 {QWEN_MODEL}。')
        if self.get_param_value('proxy'):
            raise LLMUserActionRequiredError('请清空 Qwen 的代理设置，以便直接连接随包的 Ollama。')

    def request_chat_completion(
        self,
        profile: LLMProfile,
        api_args: Dict[str, Any],
    ) -> LLMChatResult:
        """Perform one request; feature owners decide whether to retry it."""
        # A new job can replace the cancellation token during client setup.
        stop_event = self.stop_event
        self._check_request_current(stop_event)
        self._check_local_request(profile, api_args)
        client = self._initialize_client(profile)
        # Ollama uses the SDK's ordinary /chat/completions endpoint directly.
        self._check_request_current(stop_event)
        try:
            completion = client.chat.completions.create(**api_args)
        except Exception as error:
            self._check_request_current(stop_event)
            openai = self._openai_module()
            if isinstance(error, getattr(openai, 'AuthenticationError')):
                raise LLMAuthenticationError(profile.id, profile.name) from error
            if isinstance(error, getattr(openai, 'APIStatusError')):
                raise LLMChatRequestError(error) from error
            if os.environ.get('BT_STAGE_PAGES') and isinstance(error, getattr(openai, 'APIConnectionError', ())):
                raise LLMUserActionRequiredError('无法连接本机 Ollama 或请求超时，请检查翻译服务。') from error
            raise

        self._check_request_current(stop_event)
        choice = next(iter(getattr(completion, 'choices', ())), None)
        message = getattr(choice, 'message', None)
        content = getattr(message, 'content', None)
        if content is None:
            content = getattr(choice, 'text', '')
        result = LLMChatResult(
            content=str(content or ''),
            usage=getattr(completion, 'usage', None),
            finish_reason=str(
                getattr(choice, 'finish_reason', '') or ''
            ),
            prompt_cache_diagnostics=getattr(completion, 'prompt_cache_diagnostics', None),
        )
        if result.finish_reason.strip().lower() == 'length':
            usage = format_completion_token_usage(result)
            model = str(api_args.get('model', '')).replace(
                '\r', ' '
            ).replace('\n', ' ')
            details = ', '.join(
                part for part in (
                    f'profile_id={profile.id!r}',
                    f'model={model!r}',
                    usage,
                    'finish_reason=length',
                    f'chars={len(result.content)}',
                    f'content={result.content!r}',
                )
                if part
            )
            self.logger.debug(f'LLM output-limited response: {details}')
            raise LLMOutputLimitError(
                profile.id,
                profile.name,
                profile.max_tokens,
                str(profile.thinking_level or THINKING_AUTO),
            )
        return result
