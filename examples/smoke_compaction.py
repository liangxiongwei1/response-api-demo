"""Smoke: session compaction against the real gateway.

Strategy:
1. Build a persisted session pre-loaded with N=42 synthetic user/assistant
   pairs (enough to exceed the default threshold=40).
2. Ask `ragent run --session <id> --json --no-mcp` a follow-up question.
3. Assert the JSON payload's `compaction` block reports `ran=true` and
   items_after=21 (1 note + 20 tail).
4. Verify the session now literally contains a `[history-summary] ...`
   system item at index 0.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

from agents import SQLiteSession

from ragent.config import bootstrap
from ragent.sessions.compaction import SYSTEM_NOTE_PREFIX

ROOT = Path(__file__).resolve().parent.parent
RAGENT = ROOT / ".venv" / "bin" / "ragent"
SESSION_ID = "smoke-compact-1"


async def _seed_session() -> None:
    settings = bootstrap()
    db = settings.sessions_db_path()
    s = SQLiteSession(session_id=SESSION_ID, db_path=str(db))
    await s.clear_session()
    items = []
    for i in range(21):
        items.append({"role": "user", "content": f"背景资料 {i}: 我的宠物狗名字叫豆豆。"})
        items.append({"role": "assistant", "content": f"知道了 (turn {i}),豆豆是你的狗。"})
    await s.add_items(items)
    print(f"[seed] session '{SESSION_ID}' primed with {len(items)} items", file=sys.stderr)


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(RAGENT), *args],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        check=False,
    )


def main() -> None:
    asyncio.run(_seed_session())

    # Follow-up question after compaction should run.
    r = _run(
        "run",
        "我的狗叫什么名字?只回答名字。",
        "--session",
        SESSION_ID,
        "--json",
        "--no-mcp",
    )
    print("[exit]", r.returncode, file=sys.stderr)
    if r.stderr:
        print("[stderr]", r.stderr.rstrip(), file=sys.stderr)
    assert r.returncode == 0, r.stderr

    payload = json.loads(r.stdout.strip().splitlines()[-1])
    print("[payload]", json.dumps(payload, ensure_ascii=False, indent=2))

    comp = payload.get("compaction")
    assert comp is not None, "compaction block missing from --json payload"
    assert comp["ran"] is True, f"expected compaction to run, got {comp}"
    assert comp["reason"] == "compacted"
    assert comp["items_before"] == 42
    assert comp["items_after"] == 21, f"items_after should be 1+keep_tail=21, got {comp}"
    assert comp["summary_chars"] > 0

    # Poke at the session state to confirm the note landed.
    async def _verify():
        settings = bootstrap()
        s = SQLiteSession(session_id=SESSION_ID, db_path=str(settings.sessions_db_path()))
        items = await s.get_items()
        # After this run: [note, *tail_20, user_question, assistant_answer]
        # = 21 pre-turn items + 2 new = 23.
        assert len(items) == 23, f"expected 23 items post-turn, got {len(items)}"
        note = items[0]
        assert note["role"] == "system"
        assert note["content"].startswith(SYSTEM_NOTE_PREFIX)
        print("[note]", note["content"][:200] + ("..." if len(note["content"]) > 200 else ""))

    asyncio.run(_verify())

    # Clean up.
    _run("sessions", "delete", SESSION_ID)
    print("\n[ok] smoke_compaction: pre-turn hook compacted 42 → 21 items", file=sys.stderr)


if __name__ == "__main__":
    main()
