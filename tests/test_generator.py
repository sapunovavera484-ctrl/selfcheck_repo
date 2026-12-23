import json
import tempfile
import unittest
from pathlib import Path
from selfcheck.chunker import Fragment
from selfcheck.generator import RequestLog, generate_materials, generate_tasks
from selfcheck.providers import ProviderError, TruncatedError
from tests.helpers import ScriptedProvider, good_tasks

FR = Fragment("f1", "Тема", "Текст фрагмента.")


class TestGenerator(unittest.TestCase):
    def test_first_try_valid(self):
        r = generate_tasks(ScriptedProvider([good_tasks(3)]), FR, n=3)
        self.assertTrue(r.ok and r.first_try_valid)
        self.assertEqual((r.attempts, r.received, r.requested), (1, 3, 3))

    def test_retry_after_invalid_json(self):
        p = ScriptedProvider(["это не JSON", good_tasks(3)])
        r = generate_tasks(p, FR, n=3)
        self.assertTrue(r.ok); self.assertFalse(r.first_try_valid)
        self.assertEqual((r.attempts, p.calls), (2, 2))
        self.assertEqual(len(r.errors), 1)

    def test_retry_after_empty_array(self):
        r = generate_tasks(ScriptedProvider(["[]", good_tasks(2)]), FR, n=2)
        self.assertTrue(r.ok); self.assertEqual(r.attempts, 2)

    def test_all_attempts_fail(self):
        p = ScriptedProvider(["плохо"])
        r = generate_tasks(p, FR, n=3, max_retries=2)
        self.assertFalse(r.ok); self.assertEqual((r.attempts, p.calls, r.received), (3, 3, 0))

    def test_fewer_tasks_than_requested_is_recorded(self):
        r = generate_tasks(ScriptedProvider([good_tasks(2)]), FR, n=5)
        self.assertTrue(r.ok); self.assertEqual((r.requested, r.received), (5, 2))

    def test_api_unavailable(self):
        p = ScriptedProvider([ProviderError("HTTP 503")])
        r = generate_tasks(p, FR, n=3, max_retries=1)
        self.assertFalse(r.ok); self.assertEqual(r.attempts, 2)
        self.assertTrue(all("API" in e for e in r.errors))

    def test_api_recovers(self):
        r = generate_tasks(ScriptedProvider([ProviderError("HTTP 429"), good_tasks(3)]), FR, n=3)
        self.assertTrue(r.ok); self.assertEqual(r.attempts, 2)

    def test_truncation_is_not_retried_but_tokens_counted(self):
        p = ScriptedProvider([TruncatedError("MAX_TOKENS", 100, 4000, 20.0), good_tasks(3)])
        r = generate_tasks(p, FR, n=3, max_retries=2)
        self.assertFalse(r.ok); self.assertEqual((r.attempts, p.calls), (1, 1))
        self.assertEqual((r.input_tokens, r.output_tokens, r.latency_first_s), (100, 4000, 20.0))

    def test_log_has_no_prompt_text(self):
        with tempfile.TemporaryDirectory() as d:
            log = RequestLog(Path(d) / "r.jsonl")
            generate_tasks(ScriptedProvider(["x", good_tasks(3)]), FR, n=3, log=log)
            lines = (Path(d) / "r.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            rec = json.loads(lines[0])
            self.assertFalse(rec["ok"]); self.assertNotIn("Текст фрагмента", lines[0])

    def test_materials(self):
        good = {"summary": "s", "glossary": [{"term": "t", "definition": "d"}], "cards": [{"question": "q", "answer": "a"}]}
        self.assertTrue(generate_materials(ScriptedProvider([good]), FR).ok)
        self.assertFalse(generate_materials(ScriptedProvider([{"summary": "s"}]), FR, max_retries=0).ok)


if __name__ == "__main__":
    unittest.main()
