#!/usr/bin/env bash
# c3-test-tier: unit
# test-openwebui-gateway-key — Open WebUI's connection to the gateway gets the gateway's
# key (#1467).
#
# WHY THIS TEST EXISTS
# --------------------
# services/openwebui/docker-compose.yml gave the gateway connection the placeholder
# `sk-noauth`. The gateway refuses any key but its own (`400 No connected db.`), so a
# fresh Open WebUI listed no gateway model at all. The connection's key is now
# `${LITELLM_MASTER_KEY:-sk-litellm-master-key}` — the gateway's key from the settings,
# else its public default — and must reach compose the way the gateway's own does:
# through gpu-mode's per-call settings file (sudo strips the environment).
#   0. `owui-register.sh 4000`, which setup-ai-studio.sh runs on an existing volume,
#      hands Open WebUI that key too, and only for the gateway's port.
#   1. `docker compose config` renders the stored key into OPENAI_API_KEYS, paired with
#      the gateway URL; nothing stored → the public default; OWUI_OPENAI_API_KEYS
#      still overrides the whole list.
#   2. gpu-mode's start path (`gpu-mode upgrade` of a drifted open-webui) hands compose
#      a settings file that renders the same.
# Open WebUI v0.11 only SEEDS its database from this variable on a new volume; that is
# documented in the compose, not testable offline.
#
# Offline: `docker compose config` only renders; nothing is created. For leg 2,
# `docker` / `sudo` are PATH shims prepended INLINE: `compose … up` is turned into
# `compose … config` with the same --env-file, under a throwaway project name.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
fail=0
ok()  { echo "  ✓ $1"; }
bad() { echo "  ✗ $1" >&2; fail=1; }
DEFAULT="sk-litellm-master-key"
KEY="test-key-$(printf '%s' "$$-$RANDOM" | md5sum | cut -c1-24)"
unset LITELLM_MASTER_KEY HF_TOKEN OWUI_OPENAI_API_KEYS OWUI_OPENAI_API_BASE_URLS   # a real token in this shell stays out of anything resolved here
CFG="$T/cfg"; mkdir -p "$CFG"; printf 'LITELLM_MASTER_KEY=%s\n' "$KEY" > "$CFG/secrets.env"; chmod 600 "$CFG/secrets.env"

# ── 0. owui-register.sh 4000 (setup-ai-studio.sh, or by hand) ─────────────────
# It writes the connection's key into Open WebUI's database, replacing a different one,
# so a placeholder here disconnected a gateway that worked. Needs no docker: a shim
# answers as a running Open WebUI and records the key the script hands to it.
echo "0. scripts/lib/owui-register.sh"
mkdir -p "$T/regbin"
cat > "$T/regbin/docker" <<'EOF'
#!/usr/bin/env bash
case "$*" in
  "ps --format {{.Names}}") echo open-webui ;;
  *".webui_secret_key"*)    echo test-secret ;;
  "exec -i -e CLUB_ENGINE_API_KEY open-webui python3 - "*) cat >/dev/null; printf '%s' "${CLUB_ENGINE_API_KEY-<unset>}" > "$REG_OUT" ;;
  *) echo "unexpected: docker $*" >&2; exit 1 ;;
esac
EOF
chmod +x "$T/regbin/docker"
# registered <config dir> <port> [VAR=val] → the key owui-register.sh hands to Open WebUI
registered() {
  local cfg="$1" port="$2"; shift 2; rm -f "$T/reg-key"
  env -u CLUB_ENGINE_API_KEY CLUB3090_CONFIG_DIR="$cfg" REG_OUT="$T/reg-key" PATH="$T/regbin:$PATH" "$@" \
    bash "$ROOT/scripts/lib/owui-register.sh" "$port" > "$T/reg.log" 2>&1
  cat "$T/reg-key" 2>/dev/null || echo "<not called>"
}
got="$(registered "$CFG" 4000)"
[[ "$got" == "$KEY" ]] && ok "the gateway is registered with its stored key" || bad "gateway registered with '${got//$KEY/<key>}': $(tail -2 "$T/reg.log")"
command grep -qF "$KEY" "$T/reg.log" && bad "owui-register.sh printed the key"
got="$(registered /nonexistent/club-3090-test-config 4000)"
[[ "$got" == "$DEFAULT" ]] && ok "nothing stored → the gateway's public default" || bad "nothing stored, but registered with '$got'"
got="$(registered "$CFG" 4000 CLUB_ENGINE_API_KEY=given-by-the-caller)"
[[ "$got" == given-by-the-caller ]] && ok "a key the caller passes wins" || bad "the caller's key was replaced"
got="$(registered "$CFG" 8090)"
[[ "$got" == "<unset>" ]] && ok "no other port gets the gateway's key" || bad "port 8090 was handed '${got//$KEY/<key>}'"

if ! docker compose version >/dev/null 2>&1; then
  echo "test-openwebui-gateway-key: legs 1-2 SKIPPED (docker compose not available)"; exit "$fail"
fi
REAL_DOCKER="$(command -v docker)"
PROJECT="c3test-owui-$$-$RANDOM"

# render <dir> <env file> → "<OPENAI_API_BASE_URLS>\n<OPENAI_API_KEYS>"
render() {
  (cd "$1" && env -u LITELLM_MASTER_KEY docker compose -p "$PROJECT" --env-file "$2" -f docker-compose.yml config --format json 2>/dev/null) \
    | python3 -c 'import json,sys; e=json.load(sys.stdin)["services"]["open-webui"]["environment"]; print(e["OPENAI_API_BASE_URLS"]); print(e["OPENAI_API_KEYS"])' 2>/dev/null
}

# ── 1. the compose ───────────────────────────────────────────────────────────
echo "1. services/openwebui/docker-compose.yml"
envf="$(CLUB3090_CONFIG_DIR="$CFG" python3 "$ROOT/scripts/lib/club_config.py" compose-env-file --root "$T/no-repo")"
got="$(render "$ROOT/services/openwebui" "$envf")"; rm -f "$envf"
[[ "$got" == "http://host.docker.internal:4000/v1;http://host.docker.internal:8090/v1"$'\n'"$KEY;sk-noauth" ]] \
  && ok "a key stored only in secrets.env becomes the gateway connection's key (paired with :4000)" \
  || bad "rendered: ${got//$KEY/<key>}"
got="$(render "$ROOT/services/openwebui" /dev/null)"
[[ "$(sed -n 2p <<<"$got")" == "$DEFAULT;sk-noauth" ]] && ok "nothing stored → the gateway's public default (what the gateway itself falls back to)" \
  || bad "with nothing stored: $(sed -n 2p <<<"$got")"
printf 'OWUI_OPENAI_API_KEYS=a;b;c\nOWUI_OPENAI_API_BASE_URLS=http://x:1/v1;http://x:2/v1;http://x:3/v1\n' > "$CFG/club3090.env"
envf="$(CLUB3090_CONFIG_DIR="$CFG" python3 "$ROOT/scripts/lib/club_config.py" compose-env-file --root "$T/no-repo")"
got="$(render "$ROOT/services/openwebui" "$envf")"; rm -f "$envf" "$CFG/club3090.env"
[[ "$(sed -n 2p <<<"$got")" == "a;b;c" ]] && ok "OWUI_OPENAI_API_KEYS still overrides the whole list" || bad "override: $(sed -n 2p <<<"$got")"

# ── 2. through gpu-mode's start path ─────────────────────────────────────────
echo "2. gpu-mode (sudo docker compose + the per-call settings file)"
C="$T/club"; mkdir -p "$C/scripts/lib" "$C/services"
cp "$ROOT/scripts/gpu-mode.sh" "$C/scripts/"; cp "$ROOT/scripts/lib/club-config.sh" "$ROOT/scripts/lib/club_config.py" "$C/scripts/lib/"
cp -r "$ROOT/services/openwebui" "$C/services/"
mkdir -p "$T/bin"
cat > "$T/bin/sudo" <<'EOF'
#!/usr/bin/env bash
while [[ "${1:-}" == *=* ]]; do shift; done
exec "$@"
EOF
# docker: `compose … config` renders for real (throwaway project); `compose … up` is
# rendered instead of run, and its OPENAI_API_KEYS saved; open-webui is "running" on
# an older image, so `upgrade` restarts it.
cat > "$T/bin/docker" <<EOF
#!/usr/bin/env bash
case "\$1" in
  info) exit 0 ;;
  compose)
    shift; args=()
    for a in "\$@"; do [[ "\$a" == up || "\$a" == -d ]] && continue; args+=("\$a"); done
    if [[ " \$* " == *" up "* ]]; then
      "$REAL_DOCKER" compose -p "$PROJECT" "\${args[@]}" config --format json \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["services"]["open-webui"]["environment"]["OPENAI_API_KEYS"])' > "\$STUB_OUT"
      exit 0
    fi
    exec "$REAL_DOCKER" compose -p "$PROJECT" "\$@" ;;
  inspect)
    case "\$4" in
      *Config.Image*)  echo ghcr.io/open-webui/open-webui:v0.10.0 ;;
      *State.Running*) echo true ;;
    esac ;;
  *) exit 0 ;;
esac
EOF
chmod +x "$T/bin/"*
for b in docker sudo; do
  [ "$(PATH="$T/bin:$PATH" command -v "$b")" = "$T/bin/$b" ] || { echo "✗ $b shim not first on PATH — refusing to run gpu-mode" >&2; exit 1; }
done
out="$(CLUB3090_CONFIG_DIR="$CFG" CLUB3090_DIR="$C" STUB_OUT="$T/owui-keys" PATH="$T/bin:$PATH" bash "$C/scripts/gpu-mode.sh" upgrade 2>&1)"
[[ "$(cat "$T/owui-keys" 2>/dev/null)" == "$KEY;sk-noauth" ]] \
  && ok "gpu-mode starting Open WebUI hands compose the stored key for the gateway connection" \
  || bad "gpu-mode's open-webui start rendered OPENAI_API_KEYS='$(sed "s/$KEY/<key>/" "$T/owui-keys" 2>/dev/null)' — $(tail -3 <<<"$out")"
[[ "$out" != *"$KEY"* ]] || bad "gpu-mode printed the key"

[ "$fail" -eq 0 ] && echo "test-openwebui-gateway-key: ok (OPENAI_API_KEYS = the stored gateway key, else its default; override wins; delivered through gpu-mode's settings file; owui-register.sh 4000 writes the same key)"
exit "$fail"
