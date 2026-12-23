"""Командная строка: python -m selfcheck.cli run --file data/fragments/01_ml_basics.txt --provider offline"""
import argparse
import json
import sys

from .generator import RequestLog
from .pipeline import render_markdown, run_pipeline
from .providers import ProviderError, make_provider
from .session import grade


def main(argv=None):
    ap = argparse.ArgumentParser(prog="selfcheck")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="сгенерировать задания и опорные материалы")
    r.add_argument("--file", required=True)
    r.add_argument("--provider", default="offline", choices=["offline", "gemini", "yandex"])
    r.add_argument("--n", type=int, default=5)
    r.add_argument("--mode", default="json", choices=["prompt", "json", "schema"])
    r.add_argument("--out", default="output")
    r.add_argument("--log", default="logs/requests.jsonl")
    r.add_argument("--max-fragments", type=int, default=None)
    r.add_argument("--query", default=None, help="тема запроса: поиск BM25 выберет релевантные фрагменты")
    r.add_argument("--top-k", type=int, default=3)
    c = sub.add_parser("check", help="пройти самопроверку по result.json")
    c.add_argument("--result", default="output/result.json")
    c.add_argument("--answers", help="ответы через запятую (1-4), без интерактива")
    a = ap.parse_args(argv)

    if a.cmd == "run":
        try:
            prov = make_provider(a.provider)
        except ProviderError as exc:
            print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
            return 2
        out = run_pipeline(prov, path=a.file, n=a.n, mode=a.mode, log=RequestLog(a.log),
                           out_dir=a.out, max_fragments=a.max_fragments, query=a.query, top_k=a.top_k)
        for s in out["stats"]:
            print(f"{s['fragment']}: запрошено {s['requested']}, получено {s['received']}, "
                  f"попыток {s['attempts']}, {'ок' if s['ok'] else 'ОШИБКА ' + str(s['errors'])}")
        print(f"Заданий: {len(out['tasks'])}; конспектов: {len(out['materials'])}; результат: {a.out}/result.md")
        return 0 if out["tasks"] else 1

    with open(a.result, encoding="utf-8") as fh:
        data = json.load(fh)
    tasks = data["tasks"]
    if a.answers:
        ans = [int(x) - 1 for x in a.answers.split(",")]
    else:
        ans = []
        for i, t in enumerate(tasks, 1):
            print(f"\n{i}. {t['question']}")
            for j, o in enumerate(t["options"], 1):
                print(f"  {j}) {o}")
            raw = input("Ваш ответ (1-4): ").strip()
            ans.append(int(raw) - 1 if raw.isdigit() else None)
    g = grade(tasks, ans)
    print(f"\nРезультат: {g['correct']} из {g['total']} ({g['percent']} %)")
    if g["weak_topics"]:
        print("Темы для повторения: " + "; ".join(g["weak_topics"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
