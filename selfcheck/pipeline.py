"""Сквозной сценарий: материал -> фрагменты -> задания -> проверка -> опорные материалы."""
import json
from pathlib import Path

from .chunker import load_fragments, split_text
from .generator import generate_materials, generate_tasks
from .retriever import BM25


def run_pipeline(provider, path=None, text=None, n=5, mode="json", log=None, out_dir=None,
                 max_fragments=None, with_materials=True, max_retries=2, query=None, top_k=3):
    frags = load_fragments(path) if path else split_text(text or "", source="text")
    if query:  # упрощённый RAG: в промпт попадают только найденные по запросу фрагменты
        frags = [f for _, f in BM25(frags).search(query, top_k=top_k)]
    if max_fragments:
        frags = frags[:max_fragments]
    out = {"provider": provider.name, "model": provider.model, "tasks": [], "materials": [], "stats": []}
    for fr in frags:
        t = generate_tasks(provider, fr, n=n, max_retries=max_retries, mode=mode, log=log)
        if t.ok:
            out["tasks"].extend(t.items)
        out["stats"].append({"fragment": fr.id, "topic": fr.topic, "requested": t.requested,
                             "received": t.received, "attempts": t.attempts, "ok": t.ok, "errors": t.errors})
        if with_materials:
            m = generate_materials(provider, fr, max_retries=max_retries, mode="json" if mode == "schema" else mode, log=log)
            if m.ok:
                out["materials"].append({"fragment": fr.id, "topic": fr.topic, **m.items})
    if out_dir:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        (d / "result.md").write_text(render_markdown(out), encoding="utf-8")
    return out


def render_markdown(out):
    L = [f"# Результат генерации ({out['provider']}, {out['model']})", "", "## Задания для самопроверки", ""]
    for i, t in enumerate(out["tasks"], 1):
        L += [f"**{i}. {t['question']}** _({t['level']}, {t['topic']})_", ""]
        L += [f"{chr(97 + j)}) {o}" for j, o in enumerate(t["options"])]
        L += ["", f"Ответ: {chr(97 + t['answer'])}. {t['explanation']}", ""]
    L += ["## Опорные материалы", ""]
    for m in out["materials"]:
        L += [f"### {m['topic']}", "", f"**Конспект.** {m['summary']}", "", "**Глоссарий**", ""]
        L += [f"- {g['term']} – {g['definition']}" for g in m["glossary"]]
        L += ["", "**Карточки**", ""]
        L += [f"- {c['question']} → {c['answer']}" for c in m["cards"]]
        L.append("")
    return "\n".join(L)
