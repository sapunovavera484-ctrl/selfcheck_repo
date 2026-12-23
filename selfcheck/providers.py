"""Адаптеры ИИ-ассистентов с единым интерфейсом. Ключи берутся только из переменных окружения."""
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .prompts import TASK_SCHEMA


class ProviderError(RuntimeError):
    """Ошибка обращения к внешнему сервису (сеть, HTTP-статус, неверный формат ответа API)."""


class TruncatedError(ProviderError):
    """Ответ обрезан по лимиту токенов (finishReason=MAX_TOKENS). Повтор с теми же параметрами бессмысленен."""

    def __init__(self, message, input_tokens=None, output_tokens=None, latency_s=0.0):
        super().__init__(message)
        self.input_tokens, self.output_tokens, self.latency_s = input_tokens, output_tokens, latency_s


@dataclass
class LLMResponse:
    text: str
    model: str
    latency_s: float
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMProvider(ABC):
    name = "base"
    model = ""
    params: dict = {}

    @abstractmethod
    def complete(self, prompt: str, mode: str = "json", schema: dict | None = None) -> LLMResponse:
        """mode: 'prompt' – JSON только в тексте запроса; 'json' – режим JSON; 'schema' – JSON + схема."""


def http_post(url, headers, body, timeout=120):
    import requests
    return requests.post(url, headers=headers, json=body, timeout=timeout)


def post_with_retries(url, headers, body, post=http_post, retries=3, backoff=1.0, sleep=time.sleep):
    last = "нет ответа"
    for attempt in range(retries + 1):
        try:
            resp = post(url, headers, body)
        except Exception as exc:  # сетевые ошибки и таймауты
            last = f"сетевая ошибка: {type(exc).__name__}"
        else:
            if resp.status_code == 200:
                return resp.json()
            last = f"HTTP {resp.status_code}"
            if resp.status_code not in (408, 429, 500, 502, 503, 504):
                raise ProviderError(last)
        if attempt < retries:
            sleep(backoff * 2 ** attempt)
    raise ProviderError(f"запрос не выполнен после {retries + 1} попыток: {last}")


class GeminiProvider(LLMProvider):
    name = "gemini"
    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"

    def __init__(self, api_key, model, temperature=0.2, max_output_tokens=4096,
                 base_url=None, post=http_post, sleep=time.sleep):
        if not api_key:
            raise ProviderError("не задан GEMINI_API_KEY")
        self._key, self.model, self._post, self._sleep = api_key, model, post, sleep
        self.base_url = (base_url or self.DEFAULT_BASE_URL).rstrip("/")
        self.params = {"temperature": temperature, "maxOutputTokens": max_output_tokens}
        self.meta = {"base_url": self.base_url, "via_proxy": self.base_url != self.DEFAULT_BASE_URL}

    def complete(self, prompt, mode="json", schema=None):
        cfg = dict(self.params)
        if mode in ("json", "schema"):
            cfg["responseMimeType"] = "application/json"
        if mode == "schema":
            cfg["responseSchema"] = schema or TASK_SCHEMA
        url = f"{self.base_url}/v1beta/models/{self.model}:generateContent"
        t0 = time.time()
        data = post_with_retries(url, {"x-goog-api-key": self._key, "Content-Type": "application/json"},
                                 {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": cfg},
                                 post=self._post, sleep=self._sleep)
        u = data.get("usageMetadata", {})
        # токены «размышления» тарифицируются как выходные, поэтому учитываются вместе с ответом
        out_tok = (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0)
        in_tok = u.get("promptTokenCount")
        try:
            cand = data["candidates"][0]
            reason = cand.get("finishReason")
            text = "".join(p.get("text", "") for p in cand["content"]["parts"] if not p.get("thought"))
        except (KeyError, IndexError, TypeError) as exc:
            if (data.get("candidates") or [{}])[0].get("finishReason") == "MAX_TOKENS":
                raise TruncatedError("ответ обрезан: MAX_TOKENS (лимит исчерпан до вывода текста)",
                                     in_tok, out_tok, time.time() - t0) from exc
            raise ProviderError("в ответе Gemini нет текста (возможна блокировка или пустой ответ)") from exc
        if reason == "MAX_TOKENS":
            raise TruncatedError(f"ответ обрезан: MAX_TOKENS (maxOutputTokens={self.params['maxOutputTokens']})",
                                 in_tok, out_tok, time.time() - t0)
        return LLMResponse(text, self.model, time.time() - t0, in_tok, out_tok or None)


class YandexProvider(LLMProvider):
    """Yandex Cloud AI Studio, нативный метод completion. Модель задаётся URI gpt://<каталог>/<модель>."""
    name = "yandex"
    DEFAULT_ENDPOINT = "https://ai.api.cloud.yandex.net/foundationModels/v1/completion"

    def __init__(self, api_key, folder_id, model="aliceai-llm", temperature=0.2, max_tokens=4096,
                 endpoint=None, post=http_post, sleep=time.sleep):
        if not api_key or not folder_id:
            raise ProviderError("не заданы YANDEX_API_KEY и YANDEX_FOLDER_ID")
        self._key, self._post, self._sleep = api_key, post, sleep
        self.model = model
        self.model_uri = f"gpt://{folder_id}/{model}"
        self.endpoint = endpoint or self.DEFAULT_ENDPOINT
        self.params = {"temperature": temperature, "maxTokens": max_tokens}

    def complete(self, prompt, mode="json", schema=None):
        body = {"modelUri": self.model_uri,
                "completionOptions": {"stream": False, "temperature": self.params["temperature"],
                                      "maxTokens": str(self.params["maxTokens"])},
                "messages": [{"role": "user", "text": prompt}]}
        t0 = time.time()
        data = post_with_retries(self.endpoint, {"Authorization": f"Api-Key {self._key}",
                                                 "Content-Type": "application/json"}, body,
                                 post=self._post, sleep=self._sleep)
        res = data.get("result", data)
        try:
            text = res["alternatives"][0]["message"]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("в ответе Yandex Cloud нет текста") from exc
        u = res.get("usage", {})
        to_int = lambda v: int(v) if v not in (None, "") else None
        return LLMResponse(text, self.model, time.time() - t0, to_int(u.get("inputTextTokens")), to_int(u.get("completionTokens")))


def make_provider(name, env=None, **kw):
    env = os.environ if env is None else env
    if name == "offline":
        from .baseline import OfflineProvider
        return OfflineProvider()
    if name == "gemini":
        kw.setdefault("max_output_tokens", int(env.get("GEMINI_MAX_OUTPUT_TOKENS") or 8192))
        return GeminiProvider(env.get("GEMINI_API_KEY"), env.get("GEMINI_MODEL", "gemini-3.1-pro-preview"),
                              base_url=env.get("GEMINI_BASE_URL"), **kw)
    if name == "yandex":
        return YandexProvider(env.get("YANDEX_API_KEY"), env.get("YANDEX_FOLDER_ID"),
                              env.get("YANDEX_MODEL", "aliceai-llm"), endpoint=env.get("YANDEX_ENDPOINT"), **kw)
    raise ValueError(f"неизвестный провайдер: {name}")
