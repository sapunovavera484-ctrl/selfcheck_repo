"""Экспертная оценка: согласование оценок, перевод измерений в шкалу 0–5, интегральная оценка Q."""
import csv

WEIGHTS = {"language": 0.20, "format": 0.20, "reliability": 0.20, "context": 0.15, "integration": 0.15, "multimodal": 0.10}
CHECKLISTS = {
    "context": ["контекст не менее 32 тыс. токенов", "загрузка файлов через API", "кэширование контекста",
                "самый длинный фрагмент обработан без усечения", "прямой ввод PDF/DOCX"],
    "integration": ["официальный REST API", "SDK или OpenAI-совместимый интерфейс", "публичная тарификация",
                    "доступен из РФ без обходных путей", "вывод по JSON-схеме"],
    "multimodal": ["ввод изображений", "ввод аудио или видео", "ввод документов", "генерация изображений",
                   "режим реального времени / голос"],
}


def cohen_kappa(a, b):
    """Каппа Коэна для двух списков бинарных (или категориальных) оценок."""
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("списки оценок пусты или разной длины")
    cats = set(a) | set(b)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def reconcile(rows):
    """Заполняет final_* там, где эксперты согласны; возвращает список строк, требующих обсуждения."""
    disputed = []
    for r in rows:
        for c in ("correct", "unambiguous", "source"):
            a, b = r.get(f"e1_{c}", ""), r.get(f"e2_{c}", "")
            if a != "" and a == b:
                r[f"final_{c}"] = a
            elif not r.get(f"final_{c}"):
                disputed.append((r["task_id"], c))
        la, lb = r.get("e1_language", ""), r.get("e2_language", "")
        if la and lb and not r.get("final_language"):
            if abs(num(la) - num(lb)) <= 1:
                r["final_language"] = str((num(la) + num(lb)) / 2)
            else:
                disputed.append((r["task_id"], "language"))
    return disputed


def read_csv(path):
    """Читает CSV, сохранённый Python или Excel: допускает BOM (UTF-8), разделитель «,» или «;»."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    first = text.splitlines()[0] if text else ""
    delim = ";" if first.count(";") > first.count(",") else ","
    rows = list(csv.DictReader(text.splitlines(), delimiter=delim))
    return [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in rows]


def read_sheet(path, key_path=None):
    """Читает таблицу экспертов; при указании key_path добавляет provider/model по task_id."""
    rows = read_csv(path)
    if key_path:
        key = {r["task_id"]: r for r in read_csv(key_path)}
        for r in rows:
            r["provider"], r["model"] = key[r["task_id"]]["provider"], key[r["task_id"]]["model"]
    return rows


def num(value):
    """Число из ячейки Excel: допускает десятичную запятую."""
    return float(str(value).replace(",", "."))


def expert_metrics(rows, provider):
    rs = [r for r in rows if r["provider"] == provider]
    def mean(c):
        v = [num(r[f"final_{c}"]) for r in rs if r.get(f"final_{c}", "") != ""]
        return sum(v) / len(v) if v else None
    return {"K": mean("correct"), "U": mean("unambiguous"), "S": mean("source"), "L": mean("language"), "n": len(rs)}


def to_scale(V, K, U, S, L, checks):
    """Правила перевода в шкалу 0–5. V, K, U, S – доли 0..1, L – средняя оценка 1..5, checks – словарь списков bool."""
    return {
        "language": round(5 * (L - 1) / 4, 2),
        "format": round(5 * V, 2),
        "reliability": round(5 * (K + U + S) / 3, 2),
        "context": float(sum(checks["context"])),
        "integration": float(sum(checks["integration"])),
        "multimodal": float(sum(checks["multimodal"])),
    }


def integral(scores, weights=WEIGHTS):
    assert abs(sum(weights.values()) - 1) < 1e-9, "сумма весов должна быть равна 1"
    return round(sum(weights[k] * scores[k] for k in weights), 3)


def sensitivity(all_scores):
    """Q при базовых весах, при равных весах и при сдвиге веса каждого критерия на ±0,05 (с перенормировкой)."""
    out = {"базовые": {p: integral(s) for p, s in all_scores.items()},
           "равные": {p: integral(s, {k: 1 / 6 for k in WEIGHTS}) for p, s in all_scores.items()}}
    for k in WEIGHTS:
        for d in (0.05, -0.05):
            w = dict(WEIGHTS); w[k] = max(0.0, w[k] + d)
            tot = sum(w.values()); w = {x: v / tot for x, v in w.items()}
            out[f"{k}{d:+.2f}"] = {p: integral(s, w) for p, s in all_scores.items()}
    leaders = {name: max(v, key=v.get) for name, v in out.items()}
    return out, len(set(leaders.values())) == 1
