"""Local, read-only coursework workbench. Start with python -m enterprise_agent.app."""
import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

from .io import ROOT, read_json
from .request import DEFAULT_REQUESTS
from .workflow import NOT_APPLICABLE, run_case, search, SCENARIOS, WORKFLOWS

STATIC = Path(__file__).with_name("ui")


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, mime="application/json", status=200):
        if mime == "application/json":
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        p = {k: v[0] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
        assets = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript"),
                  "/style.css": ("style.css", "text/css")}
        try:
            if url.path in assets:
                name, mime = assets[url.path]
                return self.reply((STATIC / name).read_bytes(), mime)
            if url.path == "/api/options":
                return self.reply(dict(cases=WORKFLOWS, scenarios=SCENARIOS, requests=DEFAULT_REQUESTS,
                                       not_applicable={k: list(v) for k, v in NOT_APPLICABLE.items()},
                                       roles=list(read_json(ROOT / "data/policies.json")["role_permissions"])))
            if url.path == "/api/run":
                seed = int(p.get("seed", "7"))
                if p.get("solver", "mrv") not in ("mrv", "plain"):
                    raise ValueError("Unknown solver")
                text = p.get("request", "").strip()[:1000]
                return self.reply(run_case(None if text else p.get("case", "onboarding"), p.get("scenario", "normal"),
                                           p.get("policy", "q_learning"), seed, improved=p.get("solver") != "plain",
                                           external_decision=p.get("decision") or None, request=text or None,
                                           requester_role=p.get("requester") or None))
            if url.path == "/api/search":
                return self.reply(search(p.get("q", "")[:500], p.get("role", "IT_ADMIN"),
                                         p.get("method", "tfidf"), p.get("graph", "bfs")))
            if url.path == "/api/results":
                metrics = {name: read_json(ROOT / "results" / (name + "_metrics.json"))
                           for name in ("search", "csp", "uncertainty", "planning", "rl", "integrated")}
                metrics["integrated"].pop("generated_reports", None)
                return self.reply(metrics)
            if url.path == "/curve.png":
                return self.reply((ROOT / "results/rl_training.png").read_bytes(), "image/png")
            return self.reply({"error": "Unknown resource"}, status=404)
        except ValueError as exc:
            self.reply({"error": str(exc)}, status=400)
        except Exception as exc:
            logging.exception("Request failed")
            self.reply({"error": str(exc)}, status=500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Workbench at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

