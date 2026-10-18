#!/usr/bin/env python3
import http.server
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading

ask_bin = pathlib.Path(sys.argv[1])
rag_bin = pathlib.Path(sys.argv[2])
model_dir = os.environ.get("RAG_MODEL_DIR", "")
if not model_dir:
    raise SystemExit("RAG_MODEL_DIR is required")

requests = []


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        requests.append(payload)
        answer = {
            "model": payload.get("model", "fake"),
            "message": {
                "role": "assistant",
                "content": "Audio playback is implemented in [src/audio.rs:1-3].",
            },
            "done": True,
        }
        body = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()

try:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "src").mkdir()
        (root / "src" / "audio.rs").write_text(
            "pub struct Audio;\nimpl Audio { pub fn play(&self) {} }\n",
            encoding="utf-8")
        db = root / "index.db"
        subprocess.run(
            [str(rag_bin), "index", str(root), "--db", str(db),
             "--model-dir", model_dir, "--quiet"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        result = subprocess.run(
            [str(ask_bin), "How does audio playback work?",
             "--db", str(db), "--model-dir", model_dir,
             "--ollama-url", f"http://127.0.0.1:{server.server_port}",
             "--llm-model", "fake", "--json"],
            check=True, text=True, capture_output=True)
        payload = json.loads(result.stdout)
        assert payload["answer"], payload
        assert payload["sources"], payload
        assert any(item["path"] == "src/audio.rs" for item in payload["sources"])
        chat_requests = [item for item in requests if "messages" in item]
        assert chat_requests, "Ollama chat was not called"
        messages = chat_requests[0]["messages"]
        assert any("Sources:" in message["content"] for message in messages)
        assert any("src/audio.rs" in message["content"] for message in messages)
        assert chat_requests[0]["options"]["num_predict"] > 0
finally:
    server.shutdown()
    server.server_close()

print("ask smoke test passed")
