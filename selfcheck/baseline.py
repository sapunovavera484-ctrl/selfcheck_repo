"""Правиловый (не ИИ) генератор для офлайн-режима, тестов и контрольной линии в эксперименте.

Работает по тому же интерфейсу, что и провайдеры LLM, но использует только поиск
определений вида «Термин – это ...» в тексте фрагмента.
"""
import json
import re
import time

from .prompts import FRAG_CLOSE, FRAG_OPEN
from .providers import LLMProvider, LLMResponse

_DEF = re.compile(r"^(?P<term>[A-ZА-ЯЁ][^–—:\n]{2,70}?)\s+[–—]\s+(?:это\s+)?(?P<def>[^\n]{20,320})$")


def sentences(text):
    flat = re.sub(r"\s+", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", flat) if s.strip()]


def definitions(text):
    out, seen = [], set()
    for s in sentences(text):
        m = _DEF.match(s.rstrip("."))
        if m and m["term"].lower() not in seen:
            seen.add(m["term"].lower())
            out.append((m["term"].strip(), m["def"].strip().rstrip(".")))
    return out


def _short(s, k=150):
    return s if len(s) <= k else s[:k].rsplit(" ", 1)[0] + "…"


def make_tasks(topic, text, n):
    defs = definitions(text)
    tasks = []
    for i, (term, d) in enumerate(defs):
        others = [x for j, x in enumerate(defs) if j != i]
        if len(others) < 3:
            break
        rot = [others[(i + k) % len(others)] for k in range(3)]
        if i % 2 == 0:
            opts = [_short(d)] + [_short(o[1]) for o in rot]
            q, lvl = f"Что такое «{term}»?", "запоминание"
        else:
            opts = [term] + [o[0] for o in rot]
            q, lvl = f"Какому понятию соответствует описание: «{_short(d, 200)}»?", "понимание"
        shift = i % 4
        opts = opts[-shift:] + opts[:-shift] if shift else opts
        correct = opts.index(_short(d) if i % 2 == 0 else term)
        tasks.append({"topic": topic, "level": lvl, "question": q, "options": opts,
                      "answer": correct, "explanation": f"{term} – {d}."})
        if len(tasks) == n:
            break
    return tasks


def make_materials(topic, text, max_terms=8, max_cards=6):
    defs = definitions(text)
    sents = sentences(text)
    return {
        "summary": " ".join(sents[:4]) if sents else topic,
        "glossary": [{"term": t, "definition": d} for t, d in defs[:max_terms]],
        "cards": [{"question": f"Что такое «{t}»?", "answer": d} for t, d in defs[:max_cards]],
    }


class OfflineProvider(LLMProvider):
    name = "offline"
    model = "rule-based-v1"

    def complete(self, prompt, mode="json", schema=None):
        t0 = time.time()
        m = re.search(re.escape(FRAG_OPEN) + r"\n(.*?)\n" + re.escape(FRAG_CLOSE), prompt, re.S)
        text = m.group(1) if m else ""
        topic = (re.search(r"Тема: (.*)", prompt) or [None, "Тема"])[1]
        if "Режим: опорные материалы" in prompt:
            payload = make_materials(topic, text)
        else:
            n = int((re.search(r"Количество заданий: (\d+)", prompt) or [None, "5"])[1])
            payload = make_tasks(topic, text, n)
        return LLMResponse(json.dumps(payload, ensure_ascii=False), self.model, time.time() - t0)
