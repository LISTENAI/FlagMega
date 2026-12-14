#!/usr/bin/env python3
"""Check relative links and heading anchors in the repository's Markdown files.

Usage:
    python scripts/check_docs_links.py [ROOT]

External links are not fetched. A link to a directory is accepted if the directory exists.
An anchor is accepted if it matches a heading slug or an explicit HTML anchor
(`<a id="...">` / `<a name="...">`) in the target Markdown file.

Exit code 0 means every relative link and anchor resolved.
Relative links in docs/ must also stay within the MkDocs documentation directory.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

SKIP_DIRS = {".git", ".local", "build", "dist", "node_modules", "__pycache__", ".venv"}
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
REFERENCE_LINK_RE = re.compile(
    r"^ {0,3}\[[^\]\n]+\]:[ \t]*(?:\n[ \t]*)?(?:<([^>\n]+)>|(\S+))",
    re.MULTILINE,
)
FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
EXPLICIT_ANCHOR_RE = re.compile(
    r"""<a\s[^>]*?(?:id|name)\s*=\s*["']([^"']+)["']""", re.IGNORECASE
)
INLINE_CODE_RE = re.compile(r"`[^`]*`")


def strip_fenced_code(content: str) -> str:
    """Blank fence delimiters and their contents while preserving line numbers."""
    lines = content.split("\n")
    fence = ""
    for index, line in enumerate(lines):
        match = FENCE_RE.match(line)
        if fence:
            lines[index] = ""
            if match and match[1].startswith(fence) and not match[2].strip(" \t"):
                fence = ""
        elif match and (match[1][0] == "~" or "`" not in match[2]):
            fence = match[1]
            lines[index] = ""
    return "\n".join(lines)


def slug(text: str) -> str:
    """Approximate GitHub's heading slug for ASCII and CJK headings."""
    text = INLINE_CODE_RE.sub("", text.strip()).lower()
    text = re.sub(r"[^\w\- ]", "", text, flags=re.UNICODE)
    return text.replace(" ", "-")


def markdown_files(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*.md")
        if not any(part in SKIP_DIRS for part in path.relative_to(root).parts)
    )


def collect_anchors(files: list[Path]) -> dict[Path, set[str]]:
    anchors: dict[Path, set[str]] = {}
    for path in files:
        try:
            content = path.read_text(encoding="utf-8")
        except OSError:
            anchors[path] = set()
            continue
        found = set()
        for line in strip_fenced_code(content).splitlines():
            match = HEADING_RE.match(line)
            if match:
                found.add(slug(match.group(2)))
            found.update(EXPLICIT_ANCHOR_RE.findall(line))
        anchors[path] = found
    return anchors


def check(root: Path) -> list[str]:
    files = markdown_files(root)
    anchors = collect_anchors(files)
    docs_dir = root / "docs"
    errors: list[str] = []
    checked = 0

    for path in files:
        rel = path.relative_to(root)
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append(f"{rel}: cannot read ({exc})")
            continue
        content = strip_fenced_code(content)
        references = (angle or bare for angle, bare in REFERENCE_LINK_RE.findall(content))
        for link in (*LINK_RE.findall(content), *references):
            target = link.removeprefix("<").removesuffix(">")
            if target.startswith(("http://", "https://", "mailto:", "tel:")):
                continue
            checked += 1
            if target.startswith("#"):
                if target[1:] and target[1:] not in anchors[path]:
                    errors.append(f"{rel}: missing anchor {target}")
                continue
            path_part, _, anchor = target.partition("#")
            dest = (path.parent / path_part).resolve()
            try:
                dest.relative_to(root)
            except ValueError:
                errors.append(f"{rel}: link escapes the repository: {target}")
                continue
            if docs_dir in path.parents and not dest.is_relative_to(docs_dir):
                errors.append(f"{rel}: link escapes docs/: {target}")
                continue
            if not dest.exists():
                errors.append(f"{rel}: missing target {target}")
                continue
            if anchor and dest.suffix == ".md" and dest in anchors:
                if anchor not in anchors[dest]:
                    errors.append(f"{rel}: missing anchor {target}")

    print(f"checked {checked} relative links across {len(files)} Markdown files")
    return errors


def main(argv: list[str]) -> int:
    root = Path(argv[1]).resolve() if len(argv) > 1 else Path(__file__).resolve().parent.parent
    errors = check(root)
    if errors:
        print("\n".join(errors))
        return 1
    print("all relative links and anchors resolve")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
