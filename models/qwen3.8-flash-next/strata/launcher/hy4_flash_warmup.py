#!/usr/bin/env python3
"""hy4_flash_warmup.py <port>: one long throwaway request before Hy4.1-Flash on Strata counts as ready.

strata-hy4 0.1.95 (Strata 0.2.44) clears a new GPU buffer without waiting for the clear, so it can land after the token
positions were written into the buffer: that pass then computes garbage, with no error (Niko1221/Strata#11780). It hit
9 of 29 starts on an RTX 3090. Strata's own 22-token warm-up is that first pass, but the server keeps its opening tokens
and reuses them for every chat, since all chats begin the same way. A prompt that begins differently makes it drop them.
0.2.45's source waits for the clear, and its server saves this request's conversation on disk, so later starts get it back
from there and read nothing. This stays until starts without it are tested there.

The prompt is a little over two read steps (1,024 tokens each), so the buffers are also at full size afterwards: a longer
prompt makes a bigger buffer, which could lose the same race. Without the warm-up, 3 of 16 growing prompts answered
differently the second time, the same 3 on each of 4 servers; with it, none did.
Run by strata-entrypoint.sh once the server answers. Standard library only (the image's python). A failure is reported and
the server stays up.
"""
import json
import os
import sys
import time
import urllib.request

TOKENS = 2500        # a little over two read steps; " the" is one token
TRIES = 30


def post(base, path, body=None):
    headers = {"Authorization": "Bearer " + os.environ.get("API_KEY", ""), "Content-Type": "application/json"}
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(base + path, data, headers), timeout=120) as r:
        return json.load(r)


def main(argv):
    base = f"http://127.0.0.1:{argv[1] if len(argv) > 1 else 8080}/v1"
    last = None
    for _ in range(TRIES):
        try:
            model = post(base, "/models")["data"][0]["id"]
            t0 = time.monotonic()
            r = post(base, "/completions", {"model": model, "prompt": "0" + " the" * TOKENS, "max_tokens": 16, "temperature": 0})
            n = (r.get("usage") or {}).get("prompt_tokens")
            print(f"[strata-recipe] warm-up done: {n} tokens read in {time.monotonic() - t0:.1f} s, ready", flush=True)
            return 0
        except Exception as e:      # not serving yet, or a refused request: try again
            last = e
            time.sleep(1)
    print(f"[strata-recipe] WARNING: the warm-up request failed ({last}). The first answers can be wrong; restart the slug "
          f"if they look off", file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
