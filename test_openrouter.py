import os, json, io, unittest, urllib.request, urllib.error
import lecture
MODELS = {"data": [
 {"id": "a/free-text:free", "pricing": {"prompt": "0", "completion": "0"}, "architecture": {"modality": "text->text"}, "context_length": 262144, "supported_parameters": ["response_format"]},
 {"id": "b/paid-text", "pricing": {"prompt": "0.000001", "completion": "0.000002"}, "architecture": {"modality": "text->text"}, "context_length": 262144},
 {"id": "c/audio:free", "pricing": {"prompt": "0", "completion": "0"}, "architecture": {"modality": "text+audio->text"}, "context_length": 262144},
 {"id": "d/audioout", "pricing": {"prompt": "0", "completion": "0"}, "architecture": {"modality": "text+image->text+audio"}, "context_length": 262144},
 {"id": "~e/alias:free", "pricing": {"prompt": "0", "completion": "0"}, "architecture": {"modality": "text->text"}, "context_length": 262144},
 {"id": "f/small:free", "pricing": {"prompt": "0", "completion": "0"}, "architecture": {"modality": "text->text"}, "context_length": 4096},
 {"id": "liquid/lfm-3-1.7b:free", "pricing": {"prompt": "0", "completion": "0"}, "architecture": {"modality": "text->text"}, "context_length": 262144, "supported_parameters": ["response_format"]},
 {"id": "x/mid-9b-it:free", "pricing": {"prompt": "0", "completion": "0"}, "architecture": {"modality": "text->text"}, "context_length": 262144, "supported_parameters": ["response_format"]},
 {"id": "n/big-70b-it:free", "pricing": {"prompt": "0", "completion": "0"}, "architecture": {"modality": "text->text"}, "context_length": 262144},
 {"id": "g/free-nojson:free", "pricing": {"prompt": "0", "completion": "0"}, "architecture": {"modality": "text->text"}, "context_length": 128000}]}
class R:
    def __init__(s, o): s.b = json.dumps(o).encode()
    def read(s): return s.b
class T(unittest.TestCase):
    def setUp(s):
        s.calls = []; lecture._OR_MODELS.clear(); s.old = urllib.request.urlopen
        os.environ.pop("GROQ_API_KEY", None); os.environ.pop("OPENROUTER_API_KEY", None)
    def tearDown(s): urllib.request.urlopen = s.old
    def test_only_free_text_models(self):
        urllib.request.urlopen = lambda req, timeout=0: R(MODELS)
        self.assertEqual(sorted(lecture.openrouter_free_models(False)), sorted(["a/free-text:free", "g/free-nojson:free", "n/big-70b-it:free"]))
        self.assertTrue(lecture._or_size_ok("nvidia/nemotron-3-ultra-550b-a55b:free")); self.assertFalse(lecture._or_size_ok("liquid/lfm-3-1.7b:free")); self.assertFalse(lecture._or_size_ok("x/mid-9b-it:free")); self.assertTrue(lecture._or_size_ok("baidu/ernie-5.5-flash-preview:free"))
    def test_disabled_without_key(self):
        with self.assertRaises(RuntimeError): lecture.openrouter_chat("hi")
        with self.assertRaises(RuntimeError): lecture.groq_chat("hi")   # no groq key and no openrouter key: unchanged behaviour
    def test_takes_over_when_groq_fails(self):
        os.environ["GROQ_API_KEY"] = "x"; os.environ["OPENROUTER_API_KEY"] = "y"
        seen = []
        def fake(req, timeout=0):
            u = req.full_url; seen.append(u)
            if "groq.com" in u: raise urllib.error.HTTPError(u, 429, "x", {}, io.BytesIO(b'{"error":{"message":"per day limit"}}'))
            if u.endswith("/models"): return R(MODELS)
            body = json.loads(req.data); assert body["model"] in ("a/free-text:free", "g/free-nojson:free", "n/big-70b-it:free")
            return R({"choices": [{"message": {"content": "```json\n" + json.dumps({"ok": 1}) + "\n```"}}]})
        urllib.request.urlopen = fake
        out = lecture.groq_chat("x", as_json=True)
        self.assertEqual(json.loads(out), {"ok": 1}); self.assertTrue(any("openrouter.ai/api/v1/chat" in u for u in seen))
    def test_audio_path_never_calls_openrouter(self):
        import inspect
        for fn in (lecture.groq, lecture.gemini_ts, lecture._transcribe_chunk_impl, lecture.transcribe_chunk):
            self.assertNotIn("openrouter", inspect.getsource(fn).lower())
if __name__ == "__main__": unittest.main()
