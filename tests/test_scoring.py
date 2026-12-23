import unittest
from selfcheck.scoring import read_sheet, WEIGHTS, cohen_kappa, expert_metrics, integral, reconcile, sensitivity, to_scale

CK = {"context": [True, True, False, True, False], "integration": [True] * 5, "multimodal": [True, False, False, False, False]}


class TestScoring(unittest.TestCase):
    def test_weights_sum(self): self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0)

    def test_kappa(self):
        self.assertEqual(cohen_kappa(["1", "0", "1", "0"], ["1", "0", "1", "0"]), 1.0)
        self.assertAlmostEqual(cohen_kappa(["1", "1", "0", "0"], ["1", "0", "1", "0"]), 0.0)
        with self.assertRaises(ValueError): cohen_kappa([], [])

    def test_reconcile(self):
        rows = [{"task_id": "a", "provider": "p", "e1_correct": "1", "e2_correct": "1", "e1_unambiguous": "1", "e2_unambiguous": "0",
                 "e1_source": "1", "e2_source": "1", "e1_language": "4", "e2_language": "5"}]
        disputed = reconcile(rows)
        self.assertEqual(rows[0]["final_correct"], "1"); self.assertEqual(rows[0]["final_language"], "4.5")
        self.assertEqual(disputed, [("a", "unambiguous")])
        rows[0]["final_unambiguous"] = "1"
        self.assertEqual(expert_metrics(rows, "p")["U"], 1.0)

    def test_scale_bounds(self):
        top = to_scale(1, 1, 1, 1, 5, {k: [True] * 5 for k in CK})
        low = to_scale(0, 0, 0, 0, 1, {k: [False] * 5 for k in CK})
        self.assertEqual(integral(top), 5.0); self.assertEqual(integral(low), 0.0)

    def test_scale_example(self):
        s = to_scale(0.8, 0.9, 0.6, 0.6, 4.0, CK)
        self.assertEqual((s["language"], s["format"], s["reliability"], s["context"]), (3.75, 4.0, 3.5, 3.0))

    def test_bad_weights(self):
        with self.assertRaises(AssertionError): integral({"language": 1}, {"language": 0.5})

    def test_sensitivity(self):
        a = {k: 4.0 for k in WEIGHTS}; b = {k: 2.0 for k in WEIGHTS}
        out, stable = sensitivity({"A": a, "B": b})
        self.assertTrue(stable); self.assertEqual(out["базовые"]["A"], 4.0)



class TestBlindSheet(unittest.TestCase):
    def test_key_merge(self):
        import csv, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "s.csv").write_text("task_id,question\nT001,q\n", encoding="utf-8")
            (Path(d) / "k.csv").write_text("task_id,provider,model,fragment\nT001,gemini,m,f\n", encoding="utf-8")
            rows = read_sheet(Path(d) / "s.csv", Path(d) / "k.csv")
            self.assertEqual((rows[0]["provider"], rows[0]["model"]), ("gemini", "m"))



class TestExcelCsv(unittest.TestCase):
    def test_bom_semicolon_and_decimal_comma(self):
        import tempfile
        from pathlib import Path
        from selfcheck.scoring import read_csv
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_bytes("\ufefftask_id;final_language;question\r\nT001;4,5;Что такое «признак»?\r\n".encode("utf-8"))
            rows = read_csv(p)
            self.assertEqual(rows[0]["task_id"], "T001")
            self.assertEqual(expert_metrics([{**rows[0], "provider": "p"}], "p")["L"], 4.5)

    def test_merge(self):
        import tempfile
        from pathlib import Path
        from selfcheck.merge import merge
        from selfcheck.scoring import read_csv
        with tempfile.TemporaryDirectory() as d:
            h = "task_id,e1_correct,e1_unambiguous,e1_source,e1_language,e2_correct,e2_unambiguous,e2_source,e2_language\n"
            (Path(d) / "a.csv").write_text(h + "T001,1,1,1,5,,,,\nT002,0,1,1,3,,,,\n", encoding="utf-8")
            (Path(d) / "b.csv").write_text(h + "T001,,,,,1,0,1,4\nT002,,,,,0,1,1,3\n", encoding="utf-8-sig")
            merge(Path(d) / "a.csv", Path(d) / "b.csv", Path(d) / "m.csv")
            m = read_csv(Path(d) / "m.csv")
            self.assertEqual((m[0]["e1_language"], m[0]["e2_unambiguous"], m[1]["e2_language"]), ("5", "0", "3"))
            (Path(d) / "c.csv").write_text(h + "T001,,,,,,,,\n", encoding="utf-8")
            with self.assertRaises(SystemExit): merge(Path(d) / "a.csv", Path(d) / "c.csv", Path(d) / "x.csv")


if __name__ == "__main__":
    unittest.main()
