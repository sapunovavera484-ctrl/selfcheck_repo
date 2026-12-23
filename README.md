# selfcheck – задания для самопроверки и опорные материалы с ИИ-ассистентами

Учебный проект: по тексту курса система формирует тестовые задания для самопроверки и опорные
материалы (конспект, глоссарий, карточки), проверяет ответы студента и сравнивает два ассистента:
**Alice AI LLM** (Yandex Cloud AI Studio) и **Gemini** (Gemini API).

## Что реализовано
| Компонент | Статус |
|---|---|
| Загрузка материала (txt, md, docx, pdf) и разбиение на фрагменты | реализовано |
| Лексический поиск релевантных фрагментов (BM25) | реализовано |
| Генерация заданий и опорных материалов | реализовано (offline, Gemini, Yandex) |
| Строгая валидация JSON, повторные попытки, журнал запросов | реализовано |
| Проверка ответов студента, темы для повторения | реализовано |
| Интерфейс Streamlit | реализовано (запускается вручную) |
| Эксперимент (5 фрагментов × 10 заданий × повторы), экспертная таблица, расчёт оценок | реализовано |
| Постоянная база данных, REST API, роли и модерация | не реализовано (перспектива) |

Режим `offline` – **не ИИ**, а правиловый генератор по определениям «Термин – это …». Он нужен для
запуска без ключей, для тестов и как контрольная линия. **Тесты на нём не подтверждают работу
внешних сервисов**: интеграции с Gemini и Yandex проверяются только реальными запросами.

## Установка и запуск
```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate.bat

pip install -r requirements.txt
```
Без ключей (офлайн):
```
python -m selfcheck.cli run --file data/fragments/01_ml_basics.txt --provider offline --n 5
python -m selfcheck.cli check --result output/result.json
```
С ключами (задайте переменные окружения из `.env.example`; ключи никогда не коммитятся):
```
copy .env.example .env
for /f "usebackq tokens=1,* delims==" %A in (".env") do set "%A=%B"


python -m selfcheck.cli run --file data/fragments/01_ml_basics.txt --provider yandex --n 5
python -m selfcheck.cli run --file data/fragments/01_ml_basics.txt --provider gemini --n 5 --mode schema
streamlit run app_streamlit.py
```
Режимы JSON: `prompt` – формат описан только в тексте запроса; `json` – включён режим JSON
(`responseMimeType` у Gemini); `schema` – режим JSON и явная схема `responseSchema` (только Gemini).

## Эксперимент
```
python -m selfcheck.experiment --providers yandex gemini --n 10 --repeats 3
```
Создаёт в `results/`: `runs.csv` (каждый запрос), `raw/` (сырые ответы), `models.json` (версии моделей и
параметры), `requests.jsonl` (журнал), `summary.md` (автоматические метрики), `expert_sheet.csv` (таблица для
двух экспертов). После заполнения таблицы и `results/checklists.json` выполните `python -m selfcheck.report`.
Перед запуском убедитесь, что идентификаторы моделей в `.env` актуальны. Если Yandex возвращает модель,
отличную от Alice AI LLM, название и выводы работы нужно скорректировать.

## Тесты
```
python -m unittest discover -s tests -v
```

## Структура
`selfcheck/` – код; `data/fragments/` – 5 учебных фрагментов; `tests/` – тесты; `examples/` – примеры
результатов офлайн-режима; `results/` – результаты эксперимента.
