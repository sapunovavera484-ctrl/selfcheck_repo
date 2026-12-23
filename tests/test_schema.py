import json
import unittest
from selfcheck.schema import ValidationError, extract_json, validate_materials, validate_tasks
from tests.helpers import good_task, good_tasks


class TestValidateTasks(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(len(validate_tasks(good_tasks(3), expected_count=3)), 3)

    def test_root_not_list(self):
        with self.assertRaises(ValidationError): validate_tasks({"a": 1})

    def test_empty_array(self):
        with self.assertRaises(ValidationError): validate_tasks([])

    def test_wrong_count(self):
        with self.assertRaises(ValidationError): validate_tasks(good_tasks(2), expected_count=3)

    def test_item_not_object(self):
        with self.assertRaises(ValidationError): validate_tasks(["вопрос"])

    def test_missing_field(self):
        t = good_task(); del t["explanation"]
        with self.assertRaises(ValidationError): validate_tasks([t])

    def test_empty_strings(self):
        for k in ("topic", "question", "explanation"):
            t = good_task(); t[k] = "  "
            with self.assertRaises(ValidationError, msg=k): validate_tasks([t])

    def test_bad_level(self):
        t = good_task(); t["level"] = "создание"
        with self.assertRaises(ValidationError): validate_tasks([t])

    def test_options_count_and_duplicates(self):
        t = good_task(); t["options"] = ["а", "б", "в"]
        with self.assertRaises(ValidationError): validate_tasks([t])
        t = good_task(); t["options"] = ["а", "А", "в", "г"]
        with self.assertRaises(ValidationError): validate_tasks([t])
        t = good_task(); t["options"] = ["а", "б", "", "г"]
        with self.assertRaises(ValidationError): validate_tasks([t])

    def test_answer_type_and_range(self):
        for bad in (4, -1, "1", 1.0, True, None):
            t = good_task(); t["answer"] = bad
            with self.assertRaises(ValidationError, msg=repr(bad)): validate_tasks([t])

    def test_duplicate_questions(self):
        t = good_task()
        with self.assertRaises(ValidationError): validate_tasks([t, dict(t)])


class TestExtractJson(unittest.TestCase):
    def test_plain_and_fenced(self):
        self.assertEqual(extract_json('[1]'), [1])
        self.assertEqual(extract_json('```json\n[1, 2]\n```'), [1, 2])

    def test_invalid(self):
        for raw in ("", "   ", None, "не json", "[1, 2"):
            with self.assertRaises(ValidationError, msg=repr(raw)): extract_json(raw)


class TestMaterials(unittest.TestCase):
    def good(self):
        return {"summary": "кратко", "glossary": [{"term": "a", "definition": "b"}],
                "cards": [{"question": "q", "answer": "a"}]}

    def test_valid(self): validate_materials(self.good())

    def test_invalid(self):
        for mutate in (lambda d: d.pop("cards"), lambda d: d.update(summary=""),
                       lambda d: d.update(glossary=[]), lambda d: d.update(cards=[{"question": "q"}])):
            d = self.good(); mutate(d)
            with self.assertRaises(ValidationError): validate_materials(d)
        with self.assertRaises(ValidationError): validate_materials([])


if __name__ == "__main__":
    unittest.main()
