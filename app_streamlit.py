"""Веб-интерфейс на Streamlit. Запуск: streamlit run app_streamlit.py"""
import tempfile
from pathlib import Path

import streamlit as st

from selfcheck.chunker import load_fragments, split_text
from selfcheck.generator import RequestLog, generate_materials, generate_tasks
from selfcheck.providers import ProviderError, make_provider
from selfcheck.session import grade

st.set_page_config(page_title="Самопроверка с ИИ-ассистентами", layout="wide")
st.title("Задания для самопроверки и опорные материалы")

with st.sidebar:
    provider_name = st.selectbox("Модель", ["offline", "yandex", "gemini"],
                                 help="offline – правиловый режим без ИИ; yandex – Alice AI LLM; gemini – Gemini")
    n = st.slider("Количество вопросов на фрагмент", 3, 10, 5)
    mode = st.selectbox("Режим JSON", ["json", "prompt", "schema"],
                        help="prompt – формат только в тексте запроса; json – режим JSON; schema – JSON + схема (Gemini)")
    st.caption("Ключи API задаются переменными окружения, см. README.md")

up = st.file_uploader("Загрузите материал (txt, md, docx, pdf)", type=["txt", "md", "docx", "pdf"])
pasted = st.text_area("…или вставьте текст", height=160)
query = st.text_input("Тема запроса (необязательно): будут выбраны наиболее релевантные фрагменты")

if st.button("Сгенерировать"):
    try:
        provider = make_provider(provider_name)
    except ProviderError as exc:
        st.error(f"Ошибка конфигурации: {exc}")
        st.stop()
    if up is not None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / up.name
            p.write_bytes(up.getvalue())
            frags = load_fragments(p)
    elif pasted.strip():
        frags = split_text(pasted, source="text")
    else:
        st.warning("Загрузите файл или вставьте текст")
        st.stop()
    if query.strip():
        from selfcheck.retriever import BM25
        frags = [f for _, f in BM25(frags).search(query, top_k=3)]
        if not frags:
            st.warning("По запросу ничего не найдено")
            st.stop()
    log = RequestLog("logs/requests.jsonl")
    tasks, mats, rows = [], [], []
    with st.spinner("Генерация…"):
        for fr in frags:
            r = generate_tasks(provider, fr, n=n, mode=mode, log=log)
            rows.append({"фрагмент": fr.topic, "запрошено": r.requested, "получено": r.received,
                         "попыток": r.attempts, "ошибки": "; ".join(r.errors)})
            if r.ok:
                tasks += r.items
            m = generate_materials(provider, fr, mode="json" if mode == "schema" else mode, log=log)
            if m.ok:
                mats.append({"topic": fr.topic, **m.items})
    st.session_state.update(tasks=tasks, mats=mats, rows=rows, graded=None)

if st.session_state.get("rows"):
    st.subheader("Статистика генерации")
    st.dataframe(st.session_state["rows"], use_container_width=True)

tasks = st.session_state.get("tasks", [])
if tasks:
    st.subheader("Самопроверка")
    answers = []
    for i, t in enumerate(tasks):
        choice = st.radio(f"{i + 1}. {t['question']}", t["options"], index=None, key=f"q{i}")
        answers.append(t["options"].index(choice) if choice is not None else None)
    if st.button("Проверить"):
        st.session_state["graded"] = grade(tasks, answers)
    g = st.session_state.get("graded")
    if g:
        st.success(f"Результат: {g['correct']} из {g['total']} ({g['percent']} %)")
        for d in g["details"]:
            if not d["correct"]:
                st.write(f"Вопрос {d['n']}: верный ответ – {tasks[d['n'] - 1]['options'][d['right']]}. {d['explanation']}")
        if g["weak_topics"]:
            st.info("Темы для повторения: " + "; ".join(g["weak_topics"]))

mats = st.session_state.get("mats", [])
if mats:
    st.subheader("Опорные материалы")
    weak = (st.session_state.get("graded") or {}).get("weak_topics", [])
    for m in mats:
        with st.expander(m["topic"] + ("  ← повторить" if m["topic"] in weak else ""), expanded=m["topic"] in weak):
            st.markdown(f"**Конспект.** {m['summary']}")
            st.markdown("**Глоссарий**\n" + "\n".join(f"- {g['term']} – {g['definition']}" for g in m["glossary"]))
            st.markdown("**Карточки**\n" + "\n".join(f"- {c['question']} → {c['answer']}" for c in m["cards"]))
