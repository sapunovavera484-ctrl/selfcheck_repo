"""Шаблоны промптов. Фрагмент всегда передаётся между явными маркерами."""
from .schema import LEVELS

FRAG_OPEN, FRAG_CLOSE = "<<<ФРАГМЕНТ", "ФРАГМЕНТ>>>"

TASK_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "topic": {"type": "STRING"},
            "level": {"type": "STRING", "enum": list(LEVELS)},
            "question": {"type": "STRING"},
            "options": {"type": "ARRAY", "items": {"type": "STRING"}},
            "answer": {"type": "INTEGER"},
            "explanation": {"type": "STRING"},
        },
        "required": ["topic", "level", "question", "options", "answer", "explanation"],
    },
}


def tasks_prompt(topic: str, text: str, n: int) -> str:
    return (
        "Ты – методист университета. Используя ТОЛЬКО приведённый фрагмент учебного "
        "текста и не привлекая внешних сведений, составь тестовые вопросы для самопроверки.\n"
        f"Режим: задания\nКоличество заданий: {n}\n"
        f"Допустимые значения level: {', '.join(LEVELS)}.\n"
        "Верни только JSON-массив объектов с полями: topic (строка), level (строка), "
        "question (строка), options (массив из 4 разных строк), answer (целый индекс верного "
        "варианта от 0 до 3), explanation (строка). Один вопрос – один верный ответ. "
        "Никакого текста вне JSON.\n"
        f"Тема: {topic}\n{FRAG_OPEN}\n{text}\n{FRAG_CLOSE}"
    )


def materials_prompt(topic: str, text: str, max_terms: int = 8, max_cards: int = 6) -> str:
    return (
        "Ты – методист университета. Используя ТОЛЬКО приведённый фрагмент, подготовь "
        "опорные материалы для студента.\n"
        f"Режим: опорные материалы\nМаксимум терминов: {max_terms}\nМаксимум карточек: {max_cards}\n"
        "Верни только JSON-объект с полями: summary (краткий конспект, не более 5 предложений), "
        "glossary (массив объектов {term, definition}), cards (массив объектов {question, answer}). "
        "Не добавляй сведений, которых нет во фрагменте. Никакого текста вне JSON.\n"
        f"Тема: {topic}\n{FRAG_OPEN}\n{text}\n{FRAG_CLOSE}"
    )
