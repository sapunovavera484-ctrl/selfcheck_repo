"""Сравнительный эксперимент: одинаковые фрагменты и промпты, несколько повторов, фиксация параметров.

Запуск: python -m selfcheck.experiment --providers yandex gemini --n 10 --repeats 3
"""
import argparse
import csv
import json
import random
import statistics as st
import sys
from pathlib import Path

from .chunker import load_fragments
from .generator import RequestLog, generate_tasks
from .providers import ProviderError, make_provider

RUN_FIELDS = ["provider", "model", "fragment", "repeat", "requested", "received", "attempts",
              "first_try_valid", "ok", "latency_first_s", "latency_total_s", "input_tokens", "output_tokens", "errors"]


def run_experiment(provider_names, frag_dir, n=10, repeats=3, out="results", mode="json", max_retries=2, env=None):
    outp = Path(out)
    (outp / "raw").mkdir(parents=True, exist_ok=True)
    frags = []
    for p in sorted(Path(frag_dir).glob("*.txt")):
        frags += load_fragments(p, max_chars=100000)[:1]
    log = RequestLog(outp / "requests.jsonl")
    rows, tasks_for_experts, meta = [], [], {"n": n, "repeats": repeats, "mode": mode,
                                              "max_retries": max_retries, "fragments": [f.id for f in frags], "models": {}}
    for name in provider_names:
        try:
            prov = make_provider(name, env=env)
        except ProviderError as exc:
            print(f"[{name}] пропущен: {exc}", file=sys.stderr)
            meta["models"][name] = {"error": str(exc)}
            continue
        meta["models"][name] = {"model": prov.model, "params": prov.params, **getattr(prov, "meta", {})}
        for fr in frags:
            for rep in range(1, repeats + 1):
                r = generate_tasks(prov, fr, n=n, max_retries=max_retries, mode=mode, log=log)
                rows.append({"provider": name, "model": prov.model, "fragment": fr.id, "repeat": rep,
                             "requested": r.requested, "received": r.received, "attempts": r.attempts,
                             "first_try_valid": int(r.first_try_valid), "ok": int(r.ok),
                             "latency_first_s": r.latency_first_s, "latency_total_s": round(r.latency_total_s, 3),
                             "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                             "errors": " | ".join(r.errors)})
                (outp / "raw" / f"{name}_{fr.id}_{rep}.json").write_text(json.dumps(
                    {"prompt_sha1": r.prompt_sha1, "model": prov.model, "raw": r.raw, "errors": r.errors},
                    ensure_ascii=False, indent=1), encoding="utf-8")
                if rep == 1 and r.ok:
                    for i, t in enumerate(r.items, 1):
                        tasks_for_experts.append((name, prov.model, fr, i, t))
    with (outp / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, RUN_FIELDS)
        w.writeheader(); w.writerows(rows)
    (outp / "models.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    write_expert_sheet(outp / "expert_sheet.csv", tasks_for_experts)
    (outp / "summary.md").write_text(summarize(rows), encoding="utf-8")
    return rows


EXPERT_FIELDS = ["task_id", "fragment", "topic", "level", "question", "option_a", "option_b",
                 "option_c", "option_d", "answer", "explanation"] + \
    [f"{e}_{c}" for e in ("e1", "e2") for c in ("correct", "unambiguous", "source", "language")] + \
    [f"final_{c}" for c in ("correct", "unambiguous", "source", "language")]


def write_expert_sheet(path, items, seed=2026):
    """Слепая выборка: задания перемешаны, провайдер скрыт; соответствие хранится в expert_key.csv."""
    items = list(items)
    random.Random(seed).shuffle(items)
    path = Path(path)
    key_path = path.with_name("expert_key.csv")
    with path.open("w", newline="", encoding="utf-8") as f, key_path.open("w", newline="", encoding="utf-8") as k:
        w = csv.DictWriter(f, EXPERT_FIELDS)
        kw = csv.DictWriter(k, ["task_id", "provider", "model", "fragment"])
        w.writeheader(); kw.writeheader()
        for idx, (name, model, fr, i, t) in enumerate(items, 1):
            tid = f"T{idx:03d}"
            kw.writerow({"task_id": tid, "provider": name, "model": model, "fragment": fr.id})
            w.writerow({"task_id": tid, "fragment": fr.id, "topic": t["topic"], "level": t["level"],
                        "question": t["question"], "option_a": t["options"][0], "option_b": t["options"][1],
                        "option_c": t["options"][2], "option_d": t["options"][3],
                        "answer": "abcd"[t["answer"]], "explanation": t["explanation"]})


def summarize(rows):
    by = {}
    for r in rows:
        by.setdefault(r["provider"], []).append(r)
    L = ["| Показатель | " + " | ".join(by) + " |", "|---|" + "---|" * len(by)]
    def cell(fn): return " | ".join(fn(v) for v in by.values())
    f = lambda x: f"{x:.2f}"
    L.append("| Запросов (фрагмент × повтор) | " + cell(lambda v: str(len(v))) + " |")
    L.append("| Запрошено заданий | " + cell(lambda v: str(sum(r["requested"] for r in v))) + " |")
    L.append("| Получено заданий | " + cell(lambda v: str(sum(r["received"] for r in v))) + " |")
    L.append("| Доля валидных ответов с 1-й попытки V | " + cell(lambda v: f(sum(r["first_try_valid"] for r in v) / len(v))) + " |")
    L.append("| Полнота (получено/запрошено) | " + cell(lambda v: f(sum(r["received"] for r in v) / max(1, sum(r["requested"] for r in v)))) + " |")
    lat = lambda v: [float(r["latency_first_s"]) for r in v if r["latency_first_s"] is not None]
    L.append("| Среднее время 1-й попытки, с | " + cell(lambda v: f(st.mean(lat(v))) if lat(v) else "–") + " |")
    L.append("| Сумма входных / выходных токенов | " + cell(lambda v: f"{sum(r['input_tokens'] for r in v)} / {sum(r['output_tokens'] for r in v)}") + " |")
    def rep_std(v):
        reps = {}
        for r in v: reps.setdefault(r["repeat"], []).append(r["first_try_valid"])
        vals = [sum(x) / len(x) for x in reps.values()]
        return f(st.pstdev(vals)) if len(vals) > 1 else "–"
    L.append("| Разброс V между повторами (σ) | " + cell(rep_std) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--providers", nargs="+", default=["yandex", "gemini"])
    ap.add_argument("--fragments", default="data/fragments")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--mode", default="json", choices=["prompt", "json", "schema"])
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    run_experiment(a.providers, a.fragments, a.n, a.repeats, a.out, a.mode)
    print(open(Path(a.out) / "summary.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
