import unittest
from selfcheck.providers import GeminiProvider, ProviderError, TruncatedError, YandexProvider, make_provider, post_with_retries


class Resp:
    def __init__(self, status, data=None): self.status_code, self._d = status, data or {}
    def json(self): return self._d


def seq_post(*responses):
    calls = []
    it = iter(responses)
    def post(url, headers, body):
        calls.append((url, headers, body))
        r = next(it)
        if isinstance(r, Exception): raise r
        return r
    post.calls = calls
    return post


GEM_OK = {"candidates": [{"content": {"parts": [{"text": "[]"}]}}], "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 7}}
YA_OK = {"result": {"alternatives": [{"message": {"text": "[]"}}], "usage": {"inputTextTokens": "11", "completionTokens": "13"}}}
nosleep = lambda s: None


class TestHttp(unittest.TestCase):
    def test_retry_on_429_then_ok(self):
        post = seq_post(Resp(429), Resp(500), Resp(200, {"a": 1}))
        self.assertEqual(post_with_retries("u", {}, {}, post=post, sleep=nosleep), {"a": 1})
        self.assertEqual(len(post.calls), 3)

    def test_persistent_failure(self):
        with self.assertRaises(ProviderError): post_with_retries("u", {}, {}, post=seq_post(*[Resp(503)] * 4), sleep=nosleep)

    def test_no_retry_on_401(self):
        post = seq_post(Resp(401))
        with self.assertRaises(ProviderError): post_with_retries("u", {}, {}, post=post, sleep=nosleep)
        self.assertEqual(len(post.calls), 1)

    def test_network_error_then_ok(self):
        post = seq_post(TimeoutError(), Resp(200, {"ok": 1}))
        self.assertEqual(post_with_retries("u", {}, {}, post=post, sleep=nosleep), {"ok": 1})


class TestGemini(unittest.TestCase):
    def test_modes(self):
        for mode, mime, schema in (("prompt", False, False), ("json", True, False), ("schema", True, True)):
            post = seq_post(Resp(200, GEM_OK))
            r = GeminiProvider("K", "m", post=post, sleep=nosleep).complete("p", mode=mode)
            cfg = post.calls[0][2]["generationConfig"]
            self.assertEqual(("responseMimeType" in cfg, "responseSchema" in cfg), (mime, schema), mode)
            self.assertEqual((r.input_tokens, r.output_tokens), (5, 7))

    def test_key_in_header_only(self):
        post = seq_post(Resp(200, GEM_OK))
        GeminiProvider("SECRET", "m", post=post, sleep=nosleep).complete("p")
        url, headers, body = post.calls[0]
        self.assertNotIn("SECRET", url); self.assertNotIn("SECRET", str(body)); self.assertEqual(headers["x-goog-api-key"], "SECRET")

    def test_blocked_response(self):
        with self.assertRaises(ProviderError):
            GeminiProvider("K", "m", post=seq_post(Resp(200, {"candidates": []})), sleep=nosleep).complete("p")

    def test_missing_key(self):
        with self.assertRaises(ProviderError): GeminiProvider("", "m")


class TestGeminiExtras(unittest.TestCase):
    def test_truncated_response_raises(self):
        data = {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "[{\"a\": \"неза"}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 100, "thoughtsTokenCount": 3900}}
        p = GeminiProvider("K", "m", max_output_tokens=4096, post=seq_post(Resp(200, data)), sleep=nosleep)
        with self.assertRaises(TruncatedError) as cm: p.complete("p")
        self.assertEqual(cm.exception.output_tokens, 4000)

    def test_thought_tokens_counted_and_thought_parts_skipped(self):
        data = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "думаю", "thought": True}, {"text": "[]"}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 10, "thoughtsTokenCount": 90}}
        r = GeminiProvider("K", "m", post=seq_post(Resp(200, data)), sleep=nosleep).complete("p")
        self.assertEqual((r.text, r.output_tokens), ("[]", 100))

    def test_base_url_and_meta(self):
        post = seq_post(Resp(200, GEM_OK))
        p = GeminiProvider("K", "m", base_url="https://proxy.example/", post=post, sleep=nosleep)
        p.complete("x")
        self.assertTrue(post.calls[0][0].startswith("https://proxy.example/v1beta/models/m:"))
        self.assertTrue(p.meta["via_proxy"])
        self.assertFalse(GeminiProvider("K", "m").meta["via_proxy"])

    def test_factory_max_tokens(self):
        env = {"GEMINI_API_KEY": "k"}
        self.assertEqual(make_provider("gemini", env=env).params["maxOutputTokens"], 8192)
        self.assertEqual(make_provider("gemini", env={**env, "GEMINI_MAX_OUTPUT_TOKENS": "16384"}).params["maxOutputTokens"], 16384)


class TestYandex(unittest.TestCase):
    def test_request_and_parse(self):
        post = seq_post(Resp(200, YA_OK))
        p = YandexProvider("K", "folder1", "aliceai-llm", post=post, sleep=nosleep)
        r = p.complete("привет")
        body = post.calls[0][2]
        self.assertEqual(body["modelUri"], "gpt://folder1/aliceai-llm")
        self.assertEqual(post.calls[0][1]["Authorization"], "Api-Key K")
        self.assertEqual((r.text, r.input_tokens, r.output_tokens), ("[]", 11, 13))

    def test_response_without_result_wrapper(self):
        post = seq_post(Resp(200, YA_OK["result"]))
        self.assertEqual(YandexProvider("K", "f", post=post, sleep=nosleep).complete("p").text, "[]")

    def test_missing_config(self):
        with self.assertRaises(ProviderError): YandexProvider("K", "")

    def test_factory(self):
        env = {"YANDEX_API_KEY": "k", "YANDEX_FOLDER_ID": "f"}
        self.assertEqual(make_provider("yandex", env=env).model, "aliceai-llm")
        with self.assertRaises(ProviderError): make_provider("gemini", env={})
        with self.assertRaises(ValueError): make_provider("nope", env={})


if __name__ == "__main__":
    unittest.main()
