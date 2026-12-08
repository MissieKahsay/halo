"""The evaluator against a local fake API: a 429 is waited out, and a 400 is raised at once."""

import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from testwriter import evaluate, generate, prompt
from testwriter.families import FAMILIES, split_of

FAMILY = next(f for f in sorted(FAMILIES) if split_of(f) == "train")


def _serve(script):
    """A server answering each POST with the next (status, body) of `script`; the last entry repeats."""
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, body = script[min(len(seen), len(script)) - 1]
            self.send_response(status)
            if status == 429:
                self.send_header("Retry-After", "0")
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


def _args(tmp_path, url, items_path, **kw):
    a = evaluate.parser().parse_args(
        [
            "run",
            "--items",
            str(items_path),
            "--out",
            str(tmp_path / "out"),
            "--model",
            "m",
            "--base-url",
            url,
            "--seeds",
            "1",
            "--concurrency",
            "1",
        ]
    )
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def _reply(item):
    content = "```json\n" + json.dumps(item["witness"]) + "\n```"
    return {
        "choices": [{"message": {"content": content, "reasoning_content": "r"}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": 5},
    }


def test_rate_limit_is_waited_out_and_effort_reaches_the_template(tmp_path):
    item = generate.build_item(FAMILIES[FAMILY], 21)
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(item) + "\n")
    srv, seen = _serve([(429, {"error": "slow down"}), (200, _reply(item))])
    try:
        summary = evaluate.run(_args(tmp_path, f"http://127.0.0.1:{srv.server_port}/v1", items))
    finally:
        srv.shutdown()
    assert len(seen) == 2 and summary["mean"]["strict"] == 1.0
    assert seen[-1]["chat_template_kwargs"] == {"reasoning_effort": "medium"} and seen[-1]["seed"] == 0


def test_a_prompt_variant_reaches_the_request_and_its_summary(tmp_path):
    item = generate.build_item(FAMILIES[FAMILY], 23)
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(item) + "\n")
    srv, seen = _serve([(200, _reply(item))])
    url = f"http://127.0.0.1:{srv.server_port}/v1"
    try:
        standard = evaluate.run(_args(tmp_path / "s", url, items))
        variant = evaluate.run(_args(tmp_path / "c", url, items, prompt="checklist"))
    finally:
        srv.shutdown()
    assert seen[0]["messages"] == prompt.messages(item) != seen[1]["messages"] == prompt.messages(item, "checklist")
    assert "prompt" not in standard["sampling"] and "prompt_sha256" not in standard["sampling"]
    assert variant["sampling"]["prompt"] == "checklist" and variant["sampling"]["prompt_sha256"] == (
        "b8a03392acef4011c8e9efcc898ad00460eba07413c2066d692d35ee685295cd"
    )
    assert json.loads((tmp_path / "c" / "out" / "summary.json").read_text())["sampling"] == variant["sampling"]


def test_client_error_is_raised_at_once(tmp_path):
    item = generate.build_item(FAMILIES[FAMILY], 22)
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(item) + "\n")
    srv, seen = _serve([(400, {"error": "bad"})])
    try:
        with pytest.raises(urllib.error.HTTPError):
            evaluate.run(_args(tmp_path, f"http://127.0.0.1:{srv.server_port}/v1", items))
    finally:
        srv.shutdown()
    assert len(seen) == 1
