#!/usr/bin/env python3
# club-3090-managed-hook: commit-msg (installed by scripts/install-hooks.sh; --uninstall removes it)
"""club-3090 commit-msg hook (stdlib only, self-contained).

Rejects a commit message carrying a claude.ai/ link or a Claude-Session: trailer, at
commit time, so it never needs rewording at push time (the pre-push hook checks the same
thing again for commits made without this hook).

The message file is scanned up to git's scissors line (`git commit -v` appends the diff
below it, and a diff may quote these strings legitimately). Comment lines are scanned too:
with `-m` / `-F` git keeps them in the message.
"""
import re
import sys

LINK_RE = re.compile(r"claude\.ai/", re.I)
TRAILER_RE = re.compile(r"^[ \t]*Claude-Session[ \t]*:", re.I | re.M)
SCISSORS_RE = re.compile(r"^\S -{24} >8 -{24}$", re.M)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        return 0
    with open(argv[1], encoding="utf-8", errors="replace") as f:
        text = f.read()
    m = SCISSORS_RE.search(text)
    if m:
        text = text[:m.start()]
    found = [w for w, rx in (("a claude.ai/ link", LINK_RE), ("a Claude-Session: trailer", TRAILER_RE))
             if rx.search(text)]
    if not found:
        return 0
    print(f"commit-msg: the message carries {' and '.join(found)}. Session links stay out of "
          f"the history: remove the line and commit again (your message is kept in {argv[1]}).",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
