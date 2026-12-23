import csv
import json
import tempfile
import unittest
from pathlib import Path
from selfcheck import cli
from selfcheck.baseline import OfflineProvider, definitions
from selfcheck.chunker import load_fragments, split_text
from selfcheck.experiment import run_experiment
from selfcheck.pipeline import run_pipeline
from selfcheck.retriever import BM25
from selfcheck.schema import validate_materials, validate_tasks
from selfcheck.session import grade

FR = "data/fragments"


class TestChunkerRetriever(unittest.TestCase):
    def test_split_by_headings(self):
        fr = split_text("# А\nтекст один\n\n# Б\nтекст два", "t")
        self.assertEqual([f.topic for f in fr], ["А", "Б"])

    def test_split_by_size(self):
        text = "# Т\n" + "\n\n".join(["слово " * 100] * 6)
        self.assertGreater(len(split_text(text, "t", max_chars=1200)), 1)

    def test_bm25_finds_relevant(self):
        frs = [f for p in sorted(Path(FR).glob("*.txt")) for f in load_fragments(p)]
        hits = BM25(frs).search("переобучение и регуляризация модели", top_k=2)
        self.assertEqual(hits[0][1].topic, "Переобучение и регуляризация")
        self.assertEqual(BM25(frs).search("квантовая хромодинамика"), [])


class TestPipeline(unittest.TestCase):
    def test_definitions_found(self):
        self.assertGreaterEqual(len(definitions(open(f"{FR}/01_ml_basics.txt", encoding="utf-8").read())), 7)

    def test_end_to_end_offline(self):
        with tempfile.TemporaryDirectory() as d:
            out = run_pipeline(OfflineProvider(), path=f"{FR}/03_metrics.txt", n=6, out_dir=d)
            self.assertEqual(len(out["tasks"]), 6)
            validate_tasks(out["tasks"], 6)
            validate_materials({k: out["materials"][0][k] for k in ("summary", "glossary", "cards")})
            self.assertTrue((Path(d) / "result.json").exists() and (Path(d) / "result.md").exists())

    def test_correct_answer_matches_explanation(self):
        out = run_pipeline(OfflineProvider(), path=f"{FR}/02_supervised.txt", n=9, with_materials=False)
        for t in out["tasks"]:
            right = t["options"][t["answer"]]
            self.assertTrue(right.rstrip("…") in t["explanation"] or t["explanation"].startswith(right) or right.split(" ")[0] in t["explanation"])

    def test_query_selects_fragments(self):
        import glob
        text = "\n\n".join(open(p, encoding="utf-8").read() for p in sorted(glob.glob(f"{FR}/*.txt")))
        out = run_pipeline(OfflineProvider(), text=text, n=3, query="температура и промпты языковой модели", top_k=1, with_materials=False)
        self.assertEqual({t["topic"] for t in out["tasks"]}, {"Большие языковые модели и промпты"})
        self.assertEqual(run_pipeline(OfflineProvider(), text=text, query="квантовая хромодинамика")["tasks"], [])

    def test_grading_and_weak_topics(self):
        out = run_pipeline(OfflineProvider(), path=f"{FR}/01_ml_basics.txt", n=4, with_materials=False)
        tasks = out["tasks"]
        perfect = grade(tasks, [t["answer"] for t in tasks])
        self.assertEqual((perfect["correct"], perfect["percent"], perfect["weak_topics"]), (4, 100.0, []))
        wrong = grade(tasks, [(t["answer"] + 1) % 4 for t in tasks])
        self.assertEqual(wrong["correct"], 0); self.assertEqual(wrong["weak_topics"], ["Основы машинного обучения"])
        self.assertEqual(grade(tasks, [])["correct"], 0)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            code = cli.main(["run", "--file", f"{FR}/04_overfitting.txt", "--n", "3", "--out", d, "--log", f"{d}/l.jsonl"])
            self.assertEqual(code, 0)
            self.assertEqual(cli.main(["check", "--result", f"{d}/result.json", "--answers", "1,1,1"]), 0)

    def test_cli_missing_keys(self):
        import os
        for k in ("GEMINI_API_KEY",): os.environ.pop(k, None)
        self.assertEqual(cli.main(["run", "--file", f"{FR}/01_ml_basics.txt", "--provider", "gemini"]), 2)


class TestExperimentDryRun(unittest.TestCase):
    def test_offline_dry_run_creates_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            rows = run_experiment(["offline", "gemini"], FR, n=10, repeats=2, out=d, env={})
            self.assertEqual(len(rows), 10)  # 5 фрагментов × 2 повтора; gemini пропущен из-за отсутствия ключа
            for name in ("runs.csv", "models.json", "expert_sheet.csv", "summary.md", "requests.jsonl", "expert_key.csv"):
                self.assertTrue((Path(d) / name).exists(), name)
            self.assertTrue(all(int(r["received"]) <= int(r["requested"]) for r in rows))
            hdr = (Path(d) / "expert_sheet.csv").read_text(encoding="utf-8").splitlines()[0]
            self.assertNotIn("provider", hdr)  # слепая оценка: провайдер скрыт
            models = json.loads((Path(d) / "models.json").read_text(encoding="utf-8"))["models"]
            self.assertIn("error", models["gemini"])


if __name__ == "__main__":
    unittest.main()
