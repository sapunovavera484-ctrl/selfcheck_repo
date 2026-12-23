import json
from selfcheck.providers import LLMProvider, LLMResponse, ProviderError


def good_task(i=0):
    return {"topic": "Т", "level": "понимание", "question": f"Вопрос {i}?",
            "options": ["а", "б", "в", "г"], "answer": 1, "explanation": "потому что"}


def good_tasks(n=3):
    return [good_task(i) for i in range(n)]


class ScriptedProvider(LLMProvider):
    """Возвращает заранее заданные ответы по очереди; Exception в списке выбрасывается."""
    name = "scripted"
    model = "scripted-1"

    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def complete(self, prompt, mode="json", schema=None):
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        text = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        return LLMResponse(text, self.model, 0.01, 10, 20)
