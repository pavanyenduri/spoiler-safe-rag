"""Chat with the assistant in the terminal, against the running API (scripts/serve.py).

    python scripts/chat.py --episode 20            # anime watcher, finished episode 20
    python scripts/chat.py --chapter 50            # manga reader, finished chapter 50
    python scripts/chat.py                         # no progress yet: it will ask

Type a question and press Enter. Commands:
    /progress episode=30 chapter=80   set progress (either or both; "episode=" clears it)
    /reset                            new conversation (keeps progress)
    /quit                             exit (or Ctrl+D)

Like a real front end, the client keeps the conversation, progress and pending confirmation
between turns, because the API is stateless.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def show(progress: dict) -> str:
    parts = [f"episode {progress['episode']}" if progress.get("episode") is not None else "",
             f"chapter {progress['chapter']}" if progress.get("chapter") is not None else ""]
    return " + ".join(x for x in parts if x) or "unknown"


def parse_progress(arg: str, progress: dict) -> dict:
    new = dict(progress)
    for part in arg.split():
        key, _, value = part.partition("=")
        if key not in ("episode", "chapter"):
            raise ValueError(f"unknown field {key!r}; use episode=N and/or chapter=N")
        if value and not value.isdigit():
            raise ValueError(f"{key} must be a whole number, e.g. {key}=20")
        new[key] = int(value) if value else None
    return new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--episode", type=int)
    ap.add_argument("--chapter", type=int)
    args = ap.parse_args()

    progress = {"episode": args.episode, "chapter": args.chapter}
    conversation: list[dict] = []
    pending = None
    print(f"Connected to {args.url}. Progress: {show(progress)}. Type /quit to exit, /progress to change it.")
    while True:
        try:
            msg = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not msg:
            continue
        if msg == "/quit":
            break
        if msg == "/reset":
            conversation, pending = [], None
            print("(new conversation)")
            continue
        if msg.startswith("/progress"):
            try:
                progress = parse_progress(msg[len("/progress"):], progress)
            except ValueError as e:
                print(f"({e})")
                continue
            conversation, pending = [], None
            print(f"(progress: {show(progress)}; new conversation)")
            continue
        try:
            res = post(f"{args.url}/chat", {"message": msg, "conversation": conversation,
                                            "progress": progress, "pending": pending})
        except urllib.error.URLError as e:
            print(f"(can't reach the API at {args.url}: {e}. Is scripts/serve.py running?)")
            continue
        for t in res["tool_calls"]:
            verdict = "accepted" if t["accepted"] else f"rejected: {t['reason']}"
            print(f"  [tool call {t['name']}({json.dumps(t['arguments'])}) {verdict}]")
        print(f"bot> {res['reply']}")
        if res["progress"] != progress:
            print(f"  [progress is now {show(res['progress'])}]")
        conversation += [{"role": "user", "content": msg}, {"role": "assistant", "content": res["reply"]}]
        progress, pending = res["progress"], res["pending"]


if __name__ == "__main__":
    main()
