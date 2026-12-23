"""Слияние оценок двух экспертов: python -m selfcheck.merge файл_эксперта1.csv файл_эксперта2.csv итог.csv"""
import csv
import sys

from .scoring import read_csv

E1 = ["e1_correct", "e1_unambiguous", "e1_source", "e1_language"]
E2 = [c.replace("e1_", "e2_") for c in E1]


def merge(path1, path2, out):
    a, b = read_csv(path1), read_csv(path2)
    if [r["task_id"] for r in a] != [r["task_id"] for r in b]:
        raise SystemExit("Наборы или порядок заданий (task_id) в файлах не совпадают")
    for cols, rows, who in ((E1, a, "эксперта 1"), (E2, b, "эксперта 2")):
        empty = [r["task_id"] for r in rows if any(r.get(c, "") == "" for c in cols)]
        if empty:
            print(f"Внимание: у {who} не заполнено заданий: {len(empty)} (например, {empty[:5]})", file=sys.stderr)
    fields = list(a[0].keys())
    for c in E2:
        if c not in fields:
            fields.append(c)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for ra, rb in zip(a, b):
            row = dict(ra)
            for c in E2:
                row[c] = rb.get(c, "")
            w.writerow(row)
    print(f"Записано {len(a)} строк: {out}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    merge(*sys.argv[1:])
