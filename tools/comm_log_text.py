"""Plain text of the communication log (Google Doc) from the Docs connector's JSON.

The Google Doc is the only copy of the email log with Prof. Wayne; Le Minh pastes
every new email into it. The Docs connector (`read_doc`) returns the whole
document as JSON with layout data (about 2.3M characters for 86k characters of
text), too large to read directly, so the tool saves it to a file. This script
turns that file into text:

    .venv/bin/python tools/comm_log_text.py <saved read_doc file>            # last email
    .venv/bin/python tools/comm_log_text.py <saved read_doc file> --last 3   # last 3 emails
    .venv/bin/python tools/comm_log_text.py <saved read_doc file> --all      # whole log

An email starts at a line that opens with "Dear " or "Hi " (every email in the
log so far does). Tables come out one row per line with " | " between cells;
images come out as [IMAGE n]. Numbered lists lose their numbers, because Google
Docs stores list numbering as formatting, not text.
"""

import argparse
import json
import re
import sys

EMAIL_START = re.compile(r"^(Dear|Hi) [^\n]{1,60},\s*$")


def paragraph_text(paragraph, image_counter):
    """Text of one paragraph; inline images become [IMAGE n] in document order."""
    parts = []
    for element in paragraph.get("elements", []):
        if "textRun" in element:
            parts.append(element["textRun"]["content"])
        elif "inlineObjectElement" in element:
            image_counter[0] += 1
            parts.append(f"[IMAGE {image_counter[0]}]")
    return "".join(parts)


def body_lines(content, image_counter):
    """Walk the structural elements of one tab body into lines of text."""
    lines = []
    for element in content:
        if "paragraph" in element:
            lines.append(paragraph_text(element["paragraph"], image_counter).rstrip("\n"))
        elif "table" in element:
            for row in element["table"].get("tableRows", []):
                cells = []
                for cell in row.get("tableCells", []):
                    cell_text = " ".join(paragraph_text(c["paragraph"], image_counter).strip()
                                         for c in cell.get("content", []) if "paragraph" in c)
                    cells.append(cell_text.strip())
                lines.append(" | ".join(cells))
    return lines


def document_lines(document):
    """All tabs (and child tabs) in order; a tab header line separates them when there are several."""
    image_counter = [0]
    lines = []

    def walk(tabs):
        for tab in tabs:
            if len(document.get("tabs", [])) > 1 or tab.get("childTabs"):
                lines.append(f"===== TAB: {tab.get('tabProperties', {}).get('title', '')} =====")
            lines.extend(body_lines(tab.get("documentTab", {}).get("body", {}).get("content", []), image_counter))
            walk(tab.get("childTabs", []))

    walk(document.get("tabs", []))
    return lines


def main():
    parser = argparse.ArgumentParser(description="Plain text of the Google Doc communication log.")
    parser.add_argument("json_path", help="file saved by the Docs connector's read_doc")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--last", type=int, default=1, help="print the last N emails (default 1)")
    group.add_argument("--all", action="store_true", help="print the whole log")
    args = parser.parse_args()

    with open(args.json_path, encoding="utf-8") as handle:
        data = json.load(handle)
    document = data.get("content", data)
    lines = document_lines(document)

    if args.all:
        selected = lines
    else:
        starts = [i for i, line in enumerate(lines) if EMAIL_START.match(line)]
        if not starts:
            sys.exit("No line starting with 'Dear ' or 'Hi ' found; use --all.")
        selected = lines[starts[-min(args.last, len(starts))]:]
    while selected and not selected[-1].strip():
        selected = selected[:-1]
    print(f"# {document.get('title', '')} | {len(lines)} lines | revision {document.get('revisionId', '')[:12]}")
    print("\n".join(selected))


if __name__ == "__main__":
    main()
