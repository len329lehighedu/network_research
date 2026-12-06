"""Readable digest of old Claude Code chat sessions on this repo.

Every chat (main sessions, forks, side chats) is saved by Claude Code as one
JSONL file in ~/.claude/projects/<repo path with '/' -> '-'>/<session uuid>.jsonl.
(every character other than a letter or digit becomes '-'). The files are large (10-40 MB each: every tool call and tool output is in
them), so this script keeps only what a new agent needs to catch up:

  - Le Minh's own messages (system reminders removed; pasted emails or drafts
    shortened to their first lines unless --full);
  - each turn's wrap-up recap and question (the next-step box);
  - optionally the assistant's closing message of each turn (--answers N chars);
  - optionally the automatic context summaries written when a long chat was
    compacted (--compact): long, but they summarize everything before them;
  - messages from other sessions (forks reporting back).

    .venv/bin/python tools/session_digest.py --list                 # every session: title, dates, parent
    .venv/bin/python tools/session_digest.py "12/01"                # by title (or uuid prefix)
    .venv/bin/python tools/session_digest.py "12/01" --answers 800  # plus closing messages
    .venv/bin/python tools/session_digest.py 305937de --compact     # plus compaction summaries
    .venv/bin/python tools/session_digest.py --all > digest.txt     # every session, oldest first

A fork's file also holds a copy of its parent's history up to the fork point;
those lines carry the parent's sessionId and are skipped, so each message is
printed once, in the session where it was written.
"""

import argparse
import datetime as dt
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Claude Code names the folder after the repo path with every non-alphanumeric
# character ('/', '_', '.') turned into '-'.
DEFAULT_DIR = os.path.expanduser("~/.claude/projects/" + re.sub(r"[^A-Za-z0-9]", "-", REPO))

SYSTEM_BLOCK = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)
PASTED = re.compile(r"<pasted_content[^>]*>(.*?)</pasted_content[^>]*>", re.S)
CROSS = re.compile(r'<cross-session-message from="[^"]*"(?: from-name="([^"]*)")?[^>]*>(.*?)</cross-session-message>', re.S)


def local_time(ts):
    """ISO UTC timestamp from the transcript -> 'YYYY-MM-DD HH:MM' in the Mac's time zone."""
    if not ts:
        return "?"
    t = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return t.astimezone().strftime("%Y-%m-%d %H:%M")


def shorten(text, limit):
    text = text.strip()
    return text if limit <= 0 or len(text) <= limit else text[:limit].rstrip() + f" [...{len(text) - limit} more chars]"


def clean_user_text(text, full):
    """Le Minh's message without injected reminders; pasted blocks shortened."""
    text = SYSTEM_BLOCK.sub("", text)

    def pasted(m):
        body = m.group(1).strip()
        return "[PASTED] " + (body if full else shorten(body, 400))

    return PASTED.sub(pasted, text).strip()


def read_session(path):
    """Own lines of one transcript (fork copies of the parent dropped) + metadata."""
    stem = os.path.basename(path)[:-len(".jsonl")]
    lines, title, parents = [], None, set()
    with open(path) as fh:
        for raw in fh:
            try:
                d = json.loads(raw)
            except json.JSONDecodeError:
                continue
            title = d.get("customTitle") or d.get("aiTitle") or title
            sid = d.get("sessionId")
            if sid and sid != stem:
                parents.add(sid)
                continue
            lines.append(d)
    stamps = [d["timestamp"] for d in lines if d.get("timestamp")]
    return {
        "stem": stem,
        "title": title or "(untitled)",
        "parents": sorted(parents),
        "first": min(stamps) if stamps else None,
        "last": max(stamps) if stamps else None,
        "lines": lines,
    }


def events(session, answers, compact, full):
    """Yield (time, label, text) in transcript order."""
    last_text = None  # the assistant's latest text block, printed before the next user turn

    def flush():
        nonlocal last_text
        if answers and last_text:
            out = ("    ", "CLAUDE", shorten(last_text[1], answers))
            last_text = None
            return out
        last_text = None
        return None

    for d in session["lines"]:
        kind = d.get("type")
        ts = local_time(d.get("timestamp"))
        if kind == "assistant":
            for block in d.get("message", {}).get("content", []):
                if block.get("type") == "text" and block.get("text", "").strip():
                    last_text = (ts, block["text"])
                elif block.get("type") == "tool_use" and block.get("name", "").endswith("wrap_up"):
                    inp = block.get("input", {})
                    if inp.get("recap"):
                        yield ts, "RECAP", inp["recap"]
                    if inp.get("ask"):
                        yield ts, "ASK", inp["ask"]
        elif kind == "user":
            content = d.get("message", {}).get("content")
            if isinstance(content, list):
                # Forks and messages with attachments store the text as blocks;
                # tool results have no text blocks and drop out here.
                content = "\n".join(b.get("text", "") for b in content if b.get("type") == "text")
            if not isinstance(content, str) or not content.strip():
                continue
            if d.get("isCompactSummary"):
                yield ts, "COMPACT SUMMARY", content if compact else shorten(content, 200)
                continue
            m = CROSS.search(content)
            if m:
                yield ts, "FROM SESSION " + (m.group(1) or "?"), shorten(m.group(2), 600)
                continue
            if d.get("isMeta") or content.lstrip().startswith(("<task-notification", "<local-command", "<command-")):
                continue
            text = clean_user_text(content, full)
            if not text:
                continue
            closing = flush()
            if closing:
                yield closing
            yield ts, "LE MINH", text
    closing = flush()
    if closing:
        yield closing


def print_session(session, args):
    parent = f" · fork of {', '.join(p[:8] for p in session['parents'])}" if session["parents"] else ""
    print(f"\n{'=' * 100}\n# {session['title']} · {session['stem'][:8]} · "
          f"{local_time(session['first'])} -> {local_time(session['last'])}{parent}\n{'=' * 100}")
    for ts, label, text in events(session, args.answers, args.compact, args.full):
        if args.only_le_minh and label != "LE MINH":
            continue
        print(f"\n[{ts}] {label}:\n{text}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session", nargs="?", help="title (exact or substring) or uuid prefix")
    ap.add_argument("--list", action="store_true", help="list every session, oldest first")
    ap.add_argument("--all", action="store_true", help="digest every session, oldest first")
    ap.add_argument("--answers", type=int, default=0, metavar="N",
                    help="also print each turn's closing assistant message, cut at N chars (0 = off, -1 = whole)")
    ap.add_argument("--compact", action="store_true", help="print compaction summaries in full")
    ap.add_argument("--full", action="store_true", help="print pasted content in full")
    ap.add_argument("--only-le-minh", action="store_true",
                    help="print only Le Minh's messages (what Le Minh asks, corrects and worries about)")
    ap.add_argument("--dir", default=DEFAULT_DIR, help="transcript folder (default: this repo's)")
    args = ap.parse_args()
    if args.answers < 0:
        args.answers = 10**9

    paths = [os.path.join(args.dir, f) for f in os.listdir(args.dir) if f.endswith(".jsonl")]
    sessions = sorted((read_session(p) for p in paths), key=lambda s: s["first"] or "")
    sessions = [s for s in sessions if any(d.get("type") == "assistant" for d in s["lines"])]

    if args.list or not (args.session or args.all):
        print(f"{'uuid':8}  {'first':16}  {'last':16}  {'turns':>5}  title (fork of)")
        for s in sessions:
            turns = sum(1 for _, label, _ in events(s, 0, False, False) if label == "LE MINH")
            parent = f"  (fork of {', '.join(p[:8] for p in s['parents'])})" if s["parents"] else ""
            print(f"{s['stem'][:8]}  {local_time(s['first'])}  {local_time(s['last'])}  {turns:5d}  {s['title']}{parent}")
        return

    if args.all:
        chosen = sessions
    else:
        key = args.session
        chosen = ([s for s in sessions if s["stem"].startswith(key)]
                  or [s for s in sessions if s["title"] == key]
                  or [s for s in sessions if key.lower() in s["title"].lower()])
        if not chosen:
            sys.exit(f"no session matches {key!r}; try --list")
    for s in chosen:
        print_session(s, args)


if __name__ == "__main__":
    main()
