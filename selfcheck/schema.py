"""Строгая проверка структуры ответов ИИ-ассистента."""
import json
import re

LEVELS = ("запоминание", "понимание", "применение", "анализ")
TASK_KEYS = ("topic", "level", "question", "options", "answer", "explanation")


class ValidationError(ValueError):
    """Ответ модели не соответствует ожидаемой схеме."""


def extract_json(raw: str):
    """Достаёт JSON из ответа; допускает обрамление ```json ... ```."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValidationError("пустой ответ модели")
    text = raw.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"ответ не является корректным JSON: {exc.msg}") from exc


def _nonempty_str(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"поле «{name}» должно быть непустой строкой")


def validate_task(item, index=0):
    if not isinstance(item, dict):
        raise ValidationError(f"задание {index}: элемент должен быть объектом")
    missing = [k for k in TASK_KEYS if k not in item]
    if missing:
        raise ValidationError(f"задание {index}: нет полей {missing}")
    for k in ("topic", "question", "explanation"):
        _nonempty_str(item[k], f"{k} (задание {index})")
    if item["level"] not in LEVELS:
        raise ValidationError(f"задание {index}: недопустимый уровень {item['level']!r}")
    opts = item["options"]
    if not isinstance(opts, list) or len(opts) != 4:
        raise ValidationError(f"задание {index}: нужно ровно 4 варианта ответа")
    for o in opts:
        _nonempty_str(o, f"options (задание {index})")
    if len({o.strip().lower() for o in opts}) != 4:
        raise ValidationError(f"задание {index}: варианты ответа повторяются")
    ans = item["answer"]
    if isinstance(ans, bool) or not isinstance(ans, int) or not 0 <= ans <= 3:
        raise ValidationError(f"задание {index}: answer должен быть целым числом 0..3")


def validate_tasks(data, expected_count=None):
    """Проверяет корневой массив заданий; возвращает его при успехе."""
    if not isinstance(data, list):
        raise ValidationError("корневой элемент должен быть массивом")
    if not data:
        raise ValidationError("массив заданий пуст")
    if expected_count is not None and len(data) != expected_count:
        raise ValidationError(f"получено {len(data)} заданий, запрошено {expected_count}")
    for i, item in enumerate(data):
        validate_task(item, i)
    questions = [t["question"].strip().lower() for t in data]
    if len(set(questions)) != len(questions):
        raise ValidationError("в ответе есть повторяющиеся вопросы")
    return data


def validate_materials(data):
    """Опорные материалы: summary (строка), glossary, cards."""
    if not isinstance(data, dict):
        raise ValidationError("корневой элемент должен быть объектом")
    for k in ("summary", "glossary", "cards"):
        if k not in data:
            raise ValidationError(f"нет поля {k!r}")
    _nonempty_str(data["summary"], "summary")
    if not isinstance(data["glossary"], list) or not data["glossary"]:
        raise ValidationError("glossary должен быть непустым массивом")
    for g in data["glossary"]:
        if not isinstance(g, dict):
            raise ValidationError("элемент glossary должен быть объектом")
        _nonempty_str(g.get("term"), "term")
        _nonempty_str(g.get("definition"), "definition")
    if not isinstance(data["cards"], list) or not data["cards"]:
        raise ValidationError("cards должен быть непустым массивом")
    for c in data["cards"]:
        if not isinstance(c, dict):
            raise ValidationError("элемент cards должен быть объектом")
        _nonempty_str(c.get("question"), "question")
        _nonempty_str(c.get("answer"), "answer")
    return data
