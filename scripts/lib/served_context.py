#!/usr/bin/env python3
"""What context does this server actually serve? — one answer, for every script (#2239).

The repo asked this in three places and the ladders had drifted apart (#1846, #1537,
#2168): ``bench.sh`` read only ``/props``; ``verify-stress.sh`` walked
``/props -> /v1/models -> container flags -> boot log``; ``concurrency_probe.py``
skipped ``/props`` entirely and started at SGLang's server info. A reader comparing a
bench card with a ladder rung could get two different windows for the same boot.

This module is the ladder they now share. First answer wins; every source that
answered is also returned, so a caller can print a disagreement instead of silently
picking a side.

Order:

  1. an explicit value (``N_CTX`` / ``SERVED_CTX``) — the one way to run against a
     server that reports its window nowhere
  2. SGLang's server-info ``context_length`` (its own surface, the most specific)
  3. ``/props`` -> ``default_generation_settings.n_ctx`` — llama.cpp, and QEngine on
     1.7.x, whose ``props()`` sets it from ``max_model_len`` (``server/app.py``);
     some forks put ``n_ctx`` at the top level, so that is read too
  4. ``/v1/models`` -> ``data[0].max_model_len`` — vLLM and SGLang
  5. the container's own flags (``--max-model-len``, ``-c`` / ``--ctx-size``)
  6. the container's boot log (vLLM's ``max_seq_len=``; QEngine's ``(max context N)``
     / ``ready, context N``) — the QEngine words are read only for a QEngine image

Sources 3-4 need the URL, 5-6 need the container. A source that cannot answer
(no URL, no container, a 404, a value of 0 or -1) is skipped, never guessed.

CLI (so shell callers share the same code):

    python3 served_context.py --url http://127.0.0.1:8080                 # JSON report
    python3 served_context.py --url ... --field value                     # bare number, 0 when none
    python3 served_context.py --url ... --field source                    # props|models|argv|log|sglang|
                                                                          #   explicit|none
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_http  # the repo's own key rule, asked — never copied (#2282 review 1)

# Context flags a compose or a hand-run command may carry. ``--max-model-len -1`` is
# vLLM's auto-fit and is not an answer (#1537), so a negative is dropped everywhere.
_FLAG_PATTERNS = (
    r"--max-model-len[=\s]+(-?\d+)",
    r"--context-length[=\s]+(-?\d+)",
    r"(?:^|\s)(?:-c|--ctx-size)[=\s]+(-?\d+)",
)
_QENGINE_LOG = r"(?:max context|ready, context) (\d+)"
_VLLM_LOG = r"max_seq_len=(\d+)"
# The -w template keeps the status code separable from a mock's stdout-printed body.
_CODE_MARK = "\x01SCHTTP\x01"


def _curl_get(url, path, timeout):
    """One authenticated-enough GET through curl. -> (json_or_None, saw_401).

    The key never reaches argv: the header goes in on stdin with ``-H @-``, the same
    channel ``engine-auth.sh``'s curl wrapper uses. The status code comes out of ``-w``
    behind a marker and the body goes to a temp file — but a mock that ignores ``-o``
    prints the body to stdout instead, so both homes are read and the marker (always on
    stdout, ``-w`` being honoured by every mock that matters) is removed before parsing.
    """
    fd, body_path = tempfile.mkstemp(prefix="servedctx-")
    os.close(fd)
    try:
        k = engine_http.known(url)
        cmd = ["curl", "-sf", "-m", str(max(1, int(timeout))),
               "-w", _CODE_MARK + "%{http_code}", "-o", body_path]
        stdin_data = None
        if k:
            cmd += ["-H", "@-"]
            stdin_data = "Authorization: Bearer %s\n" % k
        try:
            cmd.append(url.rstrip("/") + path)
            out = subprocess.run(cmd, input=stdin_data, capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", timeout=timeout + 5)
        except Exception:
            return None, False
        stdout = out.stdout or ""
        m = re.search(re.escape(_CODE_MARK) + r"(\d{3})", stdout)
        code = m.group(1) if m else ""
        rest = re.sub(re.escape(_CODE_MARK) + r"\d{3}", "", stdout)
        body = ""
        try:
            with open(body_path, encoding="utf-8", errors="replace") as fh:
                body = fh.read()
        except OSError:
            pass
        if not body.strip():
            body = rest
        saw401 = code == "401"
        # -f makes any >=400 a non-zero exit (empty body); without -f honoured (a mock),
        # the code line is the only tell. Either way a 401 must reach the caller.
        if out.returncode != 0 and not saw401:
            return None, False
        if not body.strip():
            return None, saw401
        try:
            return json.loads(body), saw401
        except ValueError:
            return None, saw401
    finally:
        try:
            os.unlink(body_path)
        except OSError:
            pass


def _http_json(url, path, timeout):
    """One GET, through curl — the transport every script in this repo already uses.

    Deliberately not urllib: the test suites mock `curl` on PATH to drive the detection
    branches (test-verify-stress-ceiling mocks /props and /v1/models with a shim), and a
    urllib call slips past those mocks, so the branch would look covered while every
    assertion tested the mock's absence. curl also respects the same timeouts the rest of
    the harness uses, and is present wherever these scripts run.

    ★ #2282 review 1 — a keyed engine (Strata 0.2+ answers nothing but /health without
    its key) made an unauthenticated probe read as "source absent": master's `get_n_ctx`
    ran through the `curl` function `club_engine_auth_enable` exports, which adds the
    Bearer header, and this module called the curl *binary*, so the cover was lost and
    the ceiling ladder skipped on every keyed slug. The fix is the repo's own lazy rule
    (`engine_http`: a key already known from the env is sent at once; a 401 resolves one
    through engine-auth.sh and retries once), asked — never copied.
    """
    data, saw401 = _curl_get(url, path, timeout)
    if data is not None:
        return data
    if saw401 and engine_http.resolve_needed(url):
        k = engine_http.key(url)
        if k:
            data, _ = _curl_get(url, path, timeout)
            if data is not None:
                return data
    return None


def _positive(v):
    try:
        n = int(v)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def sglang_context(url, timeout=5):
    """SGLang's server info carries context_length; None when the surface is absent."""
    if not url:
        return None
    for path in ("/get_server_info", "/server_info"):
        try:
            info = _http_json(url, path, timeout)
        except Exception:
            continue
        if isinstance(info, dict):
            v = _positive(info.get("context_length"))
            if v:
                return v
    return None


def props_n_ctx(url, timeout=5):
    """llama.cpp's /props, nested first then top-level. QEngine 1.7.x answers here too."""
    if not url:
        return None
    try:
        d = _http_json(url, "/props", timeout)
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    nested = d.get("default_generation_settings")
    v = _positive(nested.get("n_ctx")) if isinstance(nested, dict) else None
    return v or _positive(d.get("n_ctx"))


def models_max_len(url, timeout=5):
    """vLLM and SGLang publish the window here."""
    if not url:
        return None
    try:
        d = _http_json(url, "/v1/models", timeout)
    except Exception:
        return None
    data = (d or {}).get("data") or []
    if not data or not isinstance(data[0], dict):
        return None
    return _positive(data[0].get("max_model_len"))


def _docker(args, timeout=10):
    # A strict decode (text=True alone) raises on one invalid byte anywhere in a long log,
    # the except below then returns "" and the log source is dropped with no line said —
    # the silent-failure shape #2282's review named. Replace, never raise; and `docker logs`
    # writes half its output on stderr, so merge the two streams for that verb only (an
    # `inspect`'s stderr would corrupt the JSON).
    merge = args[:1] == ["logs"]  # (not capture_output=True: stderr is ours to choose)
    try:
        out = subprocess.run(["docker", *args], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT if merge else subprocess.PIPE,
                             text=True, encoding="utf-8", errors="replace",
                             timeout=timeout)
    except Exception:
        return ""
    return out.stdout if out.returncode == 0 else ""


def container_image(container):
    if not container:
        return ""
    return _docker(["inspect", container, "--format", "{{.Config.Image}}"]).strip()


def container_ctx_flag(container):
    """The flag the container was started with, when one is there."""
    if not container:
        return None
    raw = _docker(["inspect", container])
    if not raw:
        return None
    try:
        cfg = json.loads(raw)[0]
    except Exception:
        return None
    args = " ".join(cfg.get("Config", {}).get("Cmd") or [])
    args += " " + " ".join(cfg.get("Config", {}).get("Entrypoint") or [])
    args += " " + " ".join(cfg.get("Args") or [])
    for pat in _FLAG_PATTERNS:
        m = re.search(pat, args)
        if m:
            v = _positive(m.group(1))
            if v:
                return v
    return None


def boot_log_ctx(container, image=""):
    """The last boot line that names the window. QEngine's words only for its own image."""
    if not container:
        return None
    log = _docker(["logs", container])
    if not log:
        return None
    if "qengine" in (image or container_image(container)):
        found = re.findall(_QENGINE_LOG, log)
        if found:
            return _positive(found[-1])
    found = re.findall(_VLLM_LOG, log)
    if found:
        return _positive(found[-1])
    return None


def detect(url="", container="", explicit=0, timeout=5):
    """Return {value, source, seen, disagree}.

    ``seen`` holds every source that answered (source -> value); ``disagree`` is the
    sorted list of source names whose answer differs from ``value`` — a caller prints
    it, it is never resolved silently.
    """
    # CONTAINER=none is this repo's sentinel for "no container" (the test suites and the
    # remote-URL path both use it). Read as an absent container, never as a name to probe:
    # a docker mock will happily answer for any name it is handed.
    if (container or "").strip() == "none":
        container = ""
    seen = {}
    explicit = _positive(explicit)
    if explicit:
        seen["explicit"] = explicit
    for name, fn in (("sglang", lambda: sglang_context(url, timeout)),
                     ("props", lambda: props_n_ctx(url, timeout)),
                     ("models", lambda: models_max_len(url, timeout)),
                     ("argv", lambda: container_ctx_flag(container)),
                     ("log", lambda: boot_log_ctx(container))):
        try:
            v = fn()
        except Exception:
            v = None
        if v:
            seen[name] = v
    order = ("explicit", "sglang", "props", "models", "argv", "log")
    value, source = 0, "none"
    for name in order:
        if name in seen:
            value, source = seen[name], name
            break
    disagree = sorted(n for n, v in seen.items() if v != value)
    return {"value": value, "source": source, "seen": seen, "disagree": disagree}


def main(argv=None):
    ap = argparse.ArgumentParser(description="The served-context ladder every script shares.")
    ap.add_argument("--url", default="")
    ap.add_argument("--container", default="")
    # a string, coerced by _positive(): a malformed N_CTX is "no explicit value", not a
    # usage error — the ladder must fall through to detection (#1826's contract).
    ap.add_argument("--explicit", default="0")
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--field", choices=("value", "source", "shell", "json"), default="json")
    a = ap.parse_args(argv)
    d = detect(a.url, a.container, a.explicit, a.timeout)
    if a.field == "value":
        print(d["value"])
    elif a.field == "source":
        print(d["source"])
    elif a.field == "shell":
        # one call, three fields: value \t source \t "other=source pairs that disagree".
        # A shell caller reads it with IFS=$'\t' so a disagreement is printed, never dropped.
        others = ", ".join("%s=%s" % (k, v) for k, v in sorted(d["seen"].items())
                           if k != d["source"])
        print("%s\t%s\t%s" % (d["value"], d["source"], others))
    else:
        print(json.dumps(d, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
