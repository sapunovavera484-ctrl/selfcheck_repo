"""Генерация заданий и опорных материалов с валидацией, повторными попытками и журналом."""
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import prompts
from .providers import ProviderError, TruncatedError
from .schema import ValidationError, extract_json, validate_materials, validate_tasks


@dataclass
class GenResult:
    ok: bool
    items: object = None
    requested: int = 0
    received: int = 0
    attempts: int = 0
    first_try_valid: bool = False
    latency_first_s: float | None = None
    latency_total_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    errors: list = field(default_factory=list)
    raw: list = field(default_factory=list)   # сырые ответы по попыткам
    model: str = ""
    prompt_sha1: str = ""


class RequestLog:
    """Журнал запросов в формате JSON Lines. Тексты промптов и ключи в журнал не пишутся."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, **rec):
        if self.path:
            rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_request(provider, prompt, validate, requested=0, kind="tasks", max_retries=2,
                mode="json", schema=None, log=None) -> GenResult:
    res = GenResult(ok=False, requested=requested, model=provider.model,
                    prompt_sha1=hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:12])
    for attempt in range(1, max_retries + 2):
        res.attempts = attempt
        err, resp = None, None
        try:
            resp = provider.complete(prompt, mode=mode, schema=schema)
            res.raw.append(resp.text)
            res.latency_total_s += resp.latency_s
            res.input_tokens += resp.input_tokens or 0
            res.output_tokens += resp.output_tokens or 0
            if res.latency_first_s is None:
                res.latency_first_s = resp.latency_s
            data = extract_json(resp.text)
            res.items = validate(data)
            res.ok = True
        except TruncatedError as exc:
            # обрезанный ответ уже оплачен; повтор с теми же параметрами даст то же самое
            err = f"API: {exc}"
            res.raw.append(None)
            res.latency_total_s += exc.latency_s
            res.input_tokens += exc.input_tokens or 0
            res.output_tokens += exc.output_tokens or 0
            if res.latency_first_s is None:
                res.latency_first_s = exc.latency_s
            if log:
                log.write(provider=provider.name, model=provider.model, kind=kind, attempt=attempt, mode=mode,
                          ok=False, error=err, latency_s=round(exc.latency_s, 3), prompt_sha1=res.prompt_sha1)
            res.errors.append(err)
            break
        except ProviderError as exc:
            err = f"API: {exc}"
            res.raw.append(None)
        except ValidationError as exc:
            err = f"валидация: {exc}"
        if log:
            log.write(provider=provider.name, model=provider.model, kind=kind, attempt=attempt, mode=mode,
                      ok=res.ok, error=err, latency_s=round(resp.latency_s, 3) if resp else None,
                      prompt_sha1=res.prompt_sha1)
        if res.ok:
            res.first_try_valid = attempt == 1
            break
        res.errors.append(err)
    return res


def generate_tasks(provider, fragment, n=10, max_retries=2, mode="json", log=None) -> GenResult:
    prompt = prompts.tasks_prompt(fragment.topic, fragment.text, n)
    res = run_request(provider, prompt, validate_tasks, requested=n, kind="tasks",
                      max_retries=max_retries, mode=mode,
                      schema=prompts.TASK_SCHEMA if mode == "schema" else None, log=log)
    res.received = len(res.items) if res.ok else 0
    return res


def generate_materials(provider, fragment, max_retries=2, mode="json", log=None) -> GenResult:
    prompt = prompts.materials_prompt(fragment.topic, fragment.text)
    res = run_request(provider, prompt, validate_materials, requested=1, kind="materials",
                      max_retries=max_retries, mode=mode, log=log)
    res.received = 1 if res.ok else 0
    return res
