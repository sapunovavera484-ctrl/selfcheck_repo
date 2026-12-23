"""Итоговый расчёт: python -m selfcheck.report  (после заполнения expert_sheet.csv и checklists.json)."""
import csv
import json
import sys
from pathlib import Path

from .scoring import (CHECKLISTS, WEIGHTS, cohen_kappa, expert_metrics, integral, read_csv, read_sheet,
                      reconcile, sensitivity, to_scale)


def main(res="results"):
    res = Path(res)
    rows = read_sheet(res / "expert_sheet.csv", res / "expert_key.csv")
    disputed = reconcile(rows)
    if disputed:
        print(f"Не согласовано оценок: {len(disputed)}. Заполните для них столбцы final_* в таблице и запустите снова.")
        print("Примеры (задание, критерий):", disputed[:20], "…" if len(disputed) > 20 else "")
        return 1
    runs = read_csv(res / "runs.csv")
    ck_path = res / "checklists.json"
    if not ck_path.exists():
        ck_path.write_text(json.dumps({"<провайдер>": {k: [False] * len(v) for k, v in CHECKLISTS.items()}},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Создан шаблон {ck_path}: заполните и запустите снова")
        return 1
    ck = json.loads(ck_path.read_text(encoding="utf-8"))
    scores, table = {}, []
    for p in sorted({r["provider"] for r in rows}):
        pr = [r for r in runs if r["provider"] == p]
        V = sum(int(r["first_try_valid"]) for r in pr) / len(pr)
        m = expert_metrics(rows, p)
        kap = {c: round(cohen_kappa([r[f"e1_{c}"] for r in rows if r["provider"] == p],
                                    [r[f"e2_{c}"] for r in rows if r["provider"] == p]), 2)
               for c in ("correct", "unambiguous", "source")}
        scores[p] = to_scale(V, m["K"], m["U"], m["S"], m["L"], ck[p])
        table.append((p, V, m, kap))
    out, stable = sensitivity(scores)
    (res / "report.json").write_text(json.dumps({"weights": WEIGHTS, "scores": scores, "Q": out,
                                                 "ranking_stable": stable}, ensure_ascii=False, indent=2), encoding="utf-8")
    for p, V, m, kap in table:
        print(f"{p}: V={V:.2f} K={m['K']:.2f} U={m['U']:.2f} S={m['S']:.2f} L={m['L']:.2f} κ={kap} Q={integral(scores[p])}")
    print("Устойчивость лидера при изменении весов:", stable)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
