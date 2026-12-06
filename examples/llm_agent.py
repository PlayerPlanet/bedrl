"""Play a task with any chat model through the text protocol.

    OPENAI_BASE_URL=... OPENAI_API_KEY=... MODEL=... uv run --with openai python examples/llm_agent.py

The protocol is provider-agnostic: `run_text_episode` only needs `chat(messages) -> reply`.
"""

import os

from openai import OpenAI

import bedrl
from bedrl.rows import run_text_episode

client = OpenAI()
model = os.environ.get("MODEL", "gpt-4o-mini")


def chat(messages):
    r = client.chat.completions.create(model=model, messages=messages, max_tokens=1024)
    return r.choices[0].message.content or ""


task = bedrl.Task("spec:dose_response#3", seed=0, salt=os.urandom(8).hex())
out = run_text_episode(task, chat)
g = out["grade"]
print(f"reward_raw {g['reward_raw']:+.3f} after {g['n_obs']} experiments (tier {g['tier']})")
