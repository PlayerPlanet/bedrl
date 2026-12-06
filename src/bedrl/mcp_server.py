"""MCP server for any bedrl environment, plus a token-protected grading endpoint.

    pip install "bedrl[mcp]"
    BEDRL_ENV=spec:reactor_fault BEDRL_SEED=0 GRADER_TOKEN=... python -m bedrl.mcp_server

Ports: 8000 MCP (streamable HTTP), the agent's only interface; 8001 GET /grade with
``Authorization: Bearer $GRADER_TOKEN``, for the verifier only.

Flow: get_rules -> run_experiment (up to the budget) -> stop_experiments (reveals the
evaluation designs) -> submit (once). The budget, the single submission and the salt are
enforced here, not in the instructions. The salt is random per process unless BEDRL_SALT pins
it, so theta* cannot be recomputed from the public code and the seed.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .task import Task
from .text import submission_format


def build(env_name: str, seed: int, salt: str | None = None):
    from fastmcp import FastMCP
    from fastmcp.exceptions import ToolError

    task = Task(env_name, seed, salt=salt or secrets.token_hex(16))
    ep = task.episode()
    lock = threading.Lock()
    state: dict = {"eval_x": None}
    mcp = FastMCP("bedrl")

    @mcp.tool()
    def get_rules() -> str:
        """Describe the system, the budget and the answer format."""
        return (
            f"{task.env.describe()}\n\n{task.env.model_card()}\n\nYou may run up to "
            f"{task.budget} experiments with run_experiment. Call stop_experiments when done; "
            f"then call submit once with {submission_format(task)}. You are scored by the "
            "expected log probability your answer assigns to the truth: be calibrated."
        )

    @mcp.tool()
    def run_experiment(design: list[float]) -> dict:
        """Run one experiment at the given design; returns the observed outcome."""
        with lock:
            try:
                y = ep.observe(design)
            except (ValueError, RuntimeError) as e:
                raise ToolError(str(e)) from e
            return {"outcome": y, "experiments_remaining": ep.remaining}

    @mcp.tool()
    def stop_experiments() -> dict:
        """End the experiment phase; reveals the evaluation designs (predict targets)."""
        with lock:
            if state["eval_x"] is None:
                state["eval_x"] = ep.stop().tolist()
            return {"designs": state["eval_x"]}

    @mcp.tool()
    def submit(answer: dict | list) -> str:
        """Submit the answer (only once)."""
        with lock:
            if ep.result is not None:
                raise ToolError("already submitted")
            try:
                ep.submit(answer if isinstance(answer, dict) else _from_list(task, answer))
            except (ValueError, KeyError) as e:
                raise ToolError(str(e)) from e
            return "submitted"

    return mcp, task, ep, lock


def _from_list(task: Task, a: list) -> dict:
    import numpy as np

    a = np.asarray(a, dtype=float)
    fam = getattr(task.env, "submit_family", task.env.family)
    if task.target == "identify":
        return {"q": a}
    if fam == "gaussian":
        return {"mean": a[:, 0], "sd": a[:, 1]}
    return {{"bernoulli": "p", "poisson": "rate", "binned": "probs"}[fam]: a}


def serve() -> None:  # pragma: no cover - needs the mcp extra and a network
    token = os.environ.get("GRADER_TOKEN", "")
    if not token:
        sys.exit("GRADER_TOKEN is not set; refusing to start without a protected grader")
    mcp, task, ep, lock = build(
        os.environ["BEDRL_ENV"],
        int(os.environ.get("BEDRL_SEED", "0")),
        os.environ.get("BEDRL_SALT"),
    )

    class Grade(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            given = self.headers.get("Authorization", "").removeprefix("Bearer ")
            if self.path != "/grade" or not hmac.compare_digest(given, token):
                self.send_response(404)
                self.end_headers()
                return
            with lock:
                if ep.result is None:
                    out = {"reward": 0.0, "reward_raw": 0.0, "submitted": False}
                else:
                    out = {
                        k: v for k, v in ep.result.items() if isinstance(v, (int, float, str, bool))
                    }
                    out["submitted"] = True
            body = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a) -> None:
            pass

    threading.Thread(
        target=ThreadingHTTPServer(("0.0.0.0", 8001), Grade).serve_forever, daemon=True
    ).start()
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8000)


if __name__ == "__main__":  # pragma: no cover
    serve()
