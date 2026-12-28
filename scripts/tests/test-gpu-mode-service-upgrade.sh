#!/usr/bin/env bash
# c3-test-tier: unit
# test-gpu-mode-service-upgrade — `gpu-mode status` reports support-service image
# drift, and `gpu-mode upgrade` recreates ONLY the running services behind their
# pin. And every start of Open WebUI or Qdrant on a different version, by `upgrade`
# or by a mode, backs its data up first.
#
# WHY THIS TEST EXISTS
# --------------------
# A `git pull` that bumps a pinned service image (#1436) changes nothing that is
# already running: only `docker compose up -d` recreates a container on the new
# image, and switch.sh / reboots / `docker restart` keep the old one. LiteLLM ran
# a six-month-old `main-latest` build unnoticed that way. The failure modes worth
# guarding are silent ones: upgrade touching a STOPPED service (starting things a
# mode deliberately stopped), recreating Qdrant BEFORE its backup (its storage
# migrates forward, one way), or status calling a drifted service current.
#
# Offline: `docker` and `sudo` are PATH shims driven by fixture files, and
# CLUB3090_DIR points at a scratch tree. No containers are touched.
set -uo pipefail
export CLUB3090_CONFIG_DIR=/nonexistent/club-3090-test-config   # tests never read your real settings (#1466)
export PYTHONUTF8="${PYTHONUTF8:-1}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
fail=0
bad() { echo "✗ $1" >&2; fail=1; }

mkdir -p "$T/bin" "$T/stub/config" "$T/stub/containers" "$T/club"
for s in openwebui litellm qdrant searxng spark-dashboard; do
  mkdir -p "$T/club/services/$s"
  echo "services: {}" > "$T/club/services/$s/docker-compose.yml"
done
# Pins, as `docker compose config --format json` would report them.
pin() { printf '{"name":"%s","services":{"%s":{"image":"%s","container_name":"%s"}}}\n' "$1" "$2" "$3" "$4" > "$T/stub/config/$1.json"; }
pin openwebui       open-webui      ghcr.io/open-webui/open-webui:v0.14.3       open-webui
pin litellm         litellm         ghcr.io/berriai/litellm:v1.100.3            litellm
pin searxng         searxng         searxng/searxng:2026.9.25-12f8b6515         searxng
pin spark-dashboard spark-dashboard ghcr.io/niklasfrick/spark-dashboard:v0.14.0 spark-dashboard
qdrant_cfg() { printf '%s\n' '{"name":"qdrant","services":{"qdrant":{"image":"'"$1"'","container_name":"qdrant","volumes":[{"type":"volume","source":"qdrant-data","target":"/qdrant/storage"}]}},"volumes":{"qdrant-data":{"name":"qdrant_qdrant-data"}}}' > "$T/stub/config/qdrant.json"; }
qdrant_cfg qdrant/qdrant:v1.19.1
# Containers: <image>\n<running>\n<unused>
ctr() { printf '%s\n%s\n%s\n%s\n' "$2" "$3" "${4:-}" "${5:-}" > "$T/stub/containers/$1"; }   # line 4: an env line
ctr litellm         ghcr.io/berriai/litellm:v1.100.3            true            # current
ctr qdrant          qdrant/qdrant:v1.18.0                       true qdrant_qdrant-data   # DRIFT
ctr searxng         searxng/searxng:2026.9.20-fdd8525b1         false           # stopped (and old)
ctr spark-dashboard ghcr.io/niklasfrick/spark-dashboard:v0.14.0 true            # current
# open-webui: no container at all

cat > "$T/bin/sudo" <<'EOF'
#!/usr/bin/env bash
# drop leading VAR=val assignments, like sudo would pass them through
while [[ "${1:-}" == *=* ]]; do shift; done
exec "$@"
EOF
cat > "$T/bin/docker" <<'EOF'
#!/usr/bin/env bash
echo "[$(basename "$PWD")] docker $*" >> "$STUB_LOG"
case "$1" in
  compose)
    if [[ " $* " == *" config "* ]]; then cat "$STUB_DIR/config/$(basename "$PWD").json"; fi
    exit 0 ;;
  inspect)
    f="$STUB_DIR/containers/$2"; [ -f "$f" ] || exit 1
    case "$4" in
      *Config.Image*)   sed -n 1p "$f" ;;
      *State.Running*)  sed -n 2p "$f" ;;
      *Config.Env*)     sed -n 4p "$f" ;;
    esac ;;
  volume) [ -z "${STUB_NO_VOLUME:-}" ] ;;
  run)
    case " $* " in
      *" --entrypoint test "*) exit "${STUB_DB_RC:-0}" ;;                       # is there a database?
      *) printf 'fake-tar-stream'; exit "${STUB_TAR_RC:-0}" ;;
    esac ;;
  *) exit 0 ;;
esac
EOF
chmod +x "$T/bin/sudo" "$T/bin/docker"
export STUB_DIR="$T/stub" CLUB3090_DIR="$T/club"
# Every gpu-mode call below carries PATH="$T/bin:$PATH" inline (the neutralizer
# test-tests-never-launch recognizes). Refuse to run at all unless that PATH
# really resolves docker and sudo to the shims: a missing shim would otherwise
# let `upgrade` recreate the rig's REAL services.
for b in docker sudo; do
  [ "$(PATH="$T/bin:$PATH" command -v "$b")" = "$T/bin/$b" ] || { echo "✗ $b shim not first on PATH — refusing to run gpu-mode" >&2; exit 1; }
done

# ── 1. upgrade recreates only the drifted running service, backup first ─────────
export STUB_LOG="$T/log1"; : > "$STUB_LOG"
out="$(PATH="$T/bin:$PATH" bash "$ROOT/scripts/gpu-mode.sh" upgrade 2>&1)"; rc=$?
[ "$rc" -eq 0 ] || bad "upgrade exited $rc: $out"
ups="$(command grep -E 'docker compose .* up -d' "$STUB_LOG" || true)"
[[ "$ups" == "[qdrant]"* ]] || bad "upgrade must recreate qdrant (drifted, running); compose up calls were: ${ups:-none}"
for s in litellm searxng openwebui spark-dashboard; do
  command grep -qE "^\[$s\] docker compose .* up -d" "$STUB_LOG" && bad "upgrade must NOT recreate $s (current, stopped or missing)"
done
stop_ln=$(command grep -n 'docker stop qdrant' "$STUB_LOG" | head -1 | cut -d: -f1)
run_ln=$(command grep -n 'docker run .*--entrypoint tar .*qdrant_qdrant-data:/data:ro' "$STUB_LOG" | head -1 | cut -d: -f1)
up_ln=$(command grep -n '^\[qdrant\] docker compose .* up -d' "$STUB_LOG" | head -1 | cut -d: -f1)
if [ -z "$stop_ln" ] || [ -z "$run_ln" ] || [ -z "$up_ln" ] || [ "$stop_ln" -gt "$run_ln" ] || [ "$run_ln" -gt "$up_ln" ]; then
  bad "qdrant must be stopped, backed up, THEN recreated (stop=$stop_ln backup=$run_ln up=$up_ln)"
fi
ls "$T/club/backups/"qdrant-data-*.tar.gz >/dev/null 2>&1 || bad "qdrant backup file not written under backups/"
[[ "$out" == *"searxng"*"not running"* ]] || bad "upgrade must report the stopped service as not running"

# ── 2. --no-backup skips the backup but still upgrades ──────────────────────────
export STUB_LOG="$T/log2"; : > "$STUB_LOG"; rm -rf "$T/club/backups"
PATH="$T/bin:$PATH" bash "$ROOT/scripts/gpu-mode.sh" upgrade --no-backup >/dev/null 2>&1
command grep -q 'docker run' "$STUB_LOG" && bad "--no-backup must not run a backup"
command grep -qE '^\[qdrant\] docker compose .* up -d' "$STUB_LOG" || bad "--no-backup must still recreate qdrant"

# ── 3. nothing drifted → nothing recreated ──────────────────────────────────────
ctr qdrant qdrant/qdrant:v1.19.1 true qdrant_qdrant-data
export STUB_LOG="$T/log3"; : > "$STUB_LOG"
out="$(PATH="$T/bin:$PATH" bash "$ROOT/scripts/gpu-mode.sh" upgrade 2>&1)"
command grep -qE 'docker compose .* up -d|docker stop|docker run' "$STUB_LOG" && bad "no drift must mean no stop/backup/recreate"
[[ "$out" == *"Nothing to upgrade."* ]] || bad "no drift must say 'Nothing to upgrade.'"

# ── 4. status shows the drift and points at upgrade ─────────────────────────────
ctr qdrant qdrant/qdrant:v1.18.0 true qdrant_qdrant-data
export STUB_LOG="$T/log4"; : > "$STUB_LOG"
out="$(PATH="$T/bin:$PATH" bash "$ROOT/scripts/gpu-mode.sh" status 2>&1)"
[[ "$out" == *"Service Images"* ]] || bad "status must print the Service Images section"
[[ "$out" == *"qdrant"*"running qdrant/qdrant:v1.18.0 → pinned qdrant/qdrant:v1.19.1"* ]] || bad "status must show qdrant's drift"
[[ "$out" == *"gpu-mode upgrade"* ]] || bad "status must point at 'gpu-mode upgrade' when something drifted"
command grep -qE 'docker compose .* up -d' "$STUB_LOG" && bad "status must never recreate anything"

# ── 5. service-images: the contract update.sh relies on ─────────────────────────
# update.sh prints the section only when it contains the upgrade hint, so the hint
# must appear with drift and must NOT appear without it.
out="$(PATH="$T/bin:$PATH" bash "$ROOT/scripts/gpu-mode.sh" service-images 2>&1)"
[[ "$out" == *"gpu-mode upgrade"* ]] || bad "service-images must carry the upgrade hint when a service drifted"
ctr qdrant qdrant/qdrant:v1.19.1 true qdrant_qdrant-data
out="$(PATH="$T/bin:$PATH" bash "$ROOT/scripts/gpu-mode.sh" service-images 2>&1)"
[[ "$out" == *"gpu-mode upgrade"* ]] && bad "service-images must NOT print the upgrade hint when nothing drifted (update.sh would nag)"
command grep -q 'update.sh' "$ROOT/scripts/update.sh" && command grep -q 'gpu-mode.sh" service-images' "$ROOT/scripts/update.sh" \
  || bad "update.sh must call 'gpu-mode.sh service-images' to report drift after a pull"

# ── 6. status warns while gateway request logging is on (scripts/litellm-log.sh) ─
out="$(PATH="$T/bin:$PATH" bash "$ROOT/scripts/gpu-mode.sh" status 2>&1)"
[[ "$out" == *"request logging is ON"* ]] && bad "status must NOT warn about request logging when it is off"
ctr litellm ghcr.io/berriai/litellm:v1.100.3 true "" "LITELLM_LOG=DEBUG"
out="$(PATH="$T/bin:$PATH" bash "$ROOT/scripts/gpu-mode.sh" status 2>&1)"
[[ "$out" == *"LiteLLM request logging is ON (LITELLM_LOG=DEBUG)"*"litellm-log.sh off"* ]] || bad "status must warn while gateway request logging is on"
out="$(PATH="$T/bin:$PATH" bash "$ROOT/scripts/gpu-mode.sh" service-images 2>&1)"
[[ "$out" == *"gpu-mode upgrade"* ]] && bad "the logging warning must not trip update.sh's upgrade-hint contract"

# ── 7. Open WebUI: its data is backed up before a DIFFERENT version opens it ────
# A newer Open WebUI converts its database on first start, one way, and every mode
# starts it on the pinned image. So the check is in start_service, and it must work
# with no container at all: `gpu-mode off` deletes it and keeps the volume.
NEW=ghcr.io/open-webui/open-webui:v9.9.9 OLD=ghcr.io/open-webui/open-webui:v9.0.0
printf '%s\n' '{"name":"openwebui","services":{"open-webui":{"image":"'"$NEW"'","container_name":"open-webui","volumes":[{"type":"volume","source":"open-webui-data","target":"/app/backend/data"}]}},"volumes":{"open-webui-data":{"name":"openwebui_open-webui-data"}}}' > "$T/stub/config/openwebui.json"
# start_service itself, from gpu-mode.sh with its command dispatch cut off.
mkdir -p "$T/cut/scripts"; ln -s "$ROOT/scripts/lib" "$T/cut/scripts/lib"
sed '/^# #1466 — settings still in this checkout: say once/,$d' "$ROOT/scripts/gpu-mode.sh" > "$T/cut/scripts/gpu-mode.sh"
command grep -q '^start_service() {' "$T/cut/scripts/gpu-mode.sh" && ! command grep -q '^case "\${1:-}" in' "$T/cut/scripts/gpu-mode.sh" \
  || { echo "✗ could not cut gpu-mode.sh before its dispatch" >&2; exit 1; }
start_svc() {   # start_svc <service> [VAR=val ...]; sets out, STUB_LOG is fresh
  local svc="$1"; shift
  export STUB_LOG="$T/log7"; : > "$STUB_LOG"
  out="$(env PATH="$T/bin:$PATH" "$@" bash -c 'source "$0"; start_service "$1"; echo "failed=${FAILED_SERVICES[*]:-}"' "$T/cut/scripts/gpu-mode.sh" "$svc" 2>&1)"
}
start_owui() { start_svc openwebui "$@"; }
baks()   { ls "$T/club/backups/"open-webui-data-*.tar.gz 2>/dev/null | wc -l; }
upped()  { command grep -qE '^\[openwebui\] docker compose .* up -d' "$STUB_LOG"; }
line()   { command grep -nE "$1" "$STUB_LOG" | head -1 | cut -d: -f1; }
fresh()  { rm -rf "$T/club/backups" "$T/stub/containers/open-webui"; }

# 7a. a mode starts it while the old version runs: stop, back up, start.
fresh; ctr open-webui "$OLD" true
start_owui
[ "$(baks)" -eq 1 ] || bad "7a: a running older Open WebUI must be backed up before the new one starts: $out"
s7=$(line 'docker stop open-webui'); b7=$(line "docker run .*--entrypoint tar .*openwebui_open-webui-data:/data:ro $OLD "); u7=$(line '^\[openwebui\] docker compose .* up -d')
if [ -z "$s7" ] || [ -z "$b7" ] || [ -z "$u7" ] || [ "$s7" -gt "$b7" ] || [ "$b7" -gt "$u7" ]; then
  bad "7a: must stop, back up with the old image, THEN start (stop=$s7 backup=$b7 up=$u7)"
fi
command grep -qE 'exclude=\./cache/embedding/models .*exclude=\./cache/whisper/models' "$STUB_LOG" || bad "7a: the downloaded models must be left out of the backup"
[ "$(stat -c %a "$T/club/backups/"open-webui-data-*.tar.gz)" = 600 ] || bad "7a: the backup holds chats and API keys: it must be readable by its owner only"

# 7b. then `gpu-mode off` (no container): same version again, no second backup.
rm -f "$T/stub/containers/open-webui"; start_owui
{ upped && [ "$(baks)" -eq 1 ]; } || bad "7b: the same version starting again must not back up again: $out"

# 7c. no container, and the last start was an older version: still backed up.
fresh; mkdir -p "$T/club/backups"; echo "$OLD" > "$T/club/backups/.open-webui-image"; start_owui
{ upped && [ "$(baks)" -eq 1 ] && [[ "$out" == *"moves from $OLD to $NEW"* ]]; } || bad "7c: a deleted container must not hide the version change: $out"
# 7d. no container and no record: the version is unknown, so back up once.
fresh; start_owui
{ upped && [ "$(baks)" -eq 1 ] && [[ "$out" == *"an unknown version"* ]]; } || bad "7d: an unknown last version must be backed up: $out"

# 7e. nothing to lose: no volume, or no database in it.
for v in STUB_NO_VOLUME=1 STUB_DB_RC=1; do
  fresh; start_owui "$v"
  { upped && [ "$(baks)" -eq 0 ] && [[ "$out" == *"failed=" ]]; } || bad "7e: $v must start Open WebUI with no backup: $out"
done

# 7f. the backup fails (tar dies, or docker can't look at the volume): the new version
# does NOT start, the old one comes back, no partial file stays, and the run fails.
for v in STUB_TAR_RC=2 STUB_DB_RC=125; do
  fresh; ctr open-webui "$OLD" true; start_owui "$v"
  upped && bad "7f: $v: a failed backup must not start the new version"
  command grep -q 'docker start open-webui' "$STUB_LOG" || bad "7f: $v: the old container must be started again"
  [ "$(baks)" -eq 0 ] || bad "7f: $v: a partial backup file was left behind"
  [[ "$out" == *"failed=openwebui (backup)"* && "$out" == *"GPU_MODE_NO_BACKUP=1"* ]] || bad "7f: $v: must report the failure and name the way past it: $out"
done

# 7g. the two ways to skip it.
fresh; ctr open-webui "$OLD" true; start_owui GPU_MODE_NO_BACKUP=1
{ upped && [ "$(baks)" -eq 0 ]; } || bad "7g: GPU_MODE_NO_BACKUP=1 must start it without a backup: $out"
fresh; ctr open-webui "$OLD" true; export STUB_LOG="$T/log7g"; : > "$STUB_LOG"
PATH="$T/bin:$PATH" bash "$ROOT/scripts/gpu-mode.sh" upgrade --no-backup >/dev/null 2>&1
{ upped && [ "$(baks)" -eq 0 ]; } || bad "7g: upgrade --no-backup must cover Open WebUI too"
fresh; ctr open-webui "$OLD" true; : > "$STUB_LOG"
PATH="$T/bin:$PATH" bash "$ROOT/scripts/gpu-mode.sh" upgrade >/dev/null 2>&1
{ upped && [ "$(baks)" -eq 1 ]; } || bad "7g: plain upgrade must back Open WebUI up"

# ── 8. a Qdrant backup whose tar dies is a failure, not an empty archive ────────
# gzip writes a valid empty archive when its input dies, so the pipe needs pipefail.
rm -rf "$T/club/backups"; ctr qdrant qdrant/qdrant:v1.18.0 true qdrant_qdrant-data; rm -f "$T/stub/containers/open-webui"
export STUB_LOG="$T/log8"; : > "$STUB_LOG"
STUB_TAR_RC=2 PATH="$T/bin:$PATH" bash "$ROOT/scripts/gpu-mode.sh" upgrade >/dev/null 2>&1 && bad "8: upgrade must exit non-zero when the backup failed"
command grep -qE '^\[qdrant\] docker compose .* up -d' "$STUB_LOG" && bad "8: a failed backup must leave Qdrant on its old version"

# ── 9. Qdrant: a mode that starts a different version backs it up too ───────────
# Only `upgrade` did. Every mode starts Qdrant on the pinned image, so the first scene
# after a `git pull` that bumped it converted the storage with no copy to go back to.
QOLD=qdrant/qdrant:v1.18.0
qbaks()  { ls "$T/club/backups/"qdrant-data-*.tar.gz 2>/dev/null | wc -l; }
qupped() { command grep -qE '^\[qdrant\] docker compose .* up -d' "$STUB_LOG"; }
qfresh() { rm -rf "$T/club/backups" "$T/stub/containers/qdrant"; }
# 9a. the old version runs: stop, back up with the old image, start.
qfresh; ctr qdrant "$QOLD" true; start_svc qdrant
s9=$(line 'docker stop qdrant'); b9=$(line "docker run .*--entrypoint tar .*qdrant_qdrant-data:/data:ro $QOLD "); u9=$(line '^\[qdrant\] docker compose .* up -d')
{ [ "$(qbaks)" -eq 1 ] && [ -n "$s9" ] && [ -n "$b9" ] && [ -n "$u9" ] && [ "$s9" -lt "$b9" ] && [ "$b9" -lt "$u9" ]; } \
  || bad "9a: a mode must stop Qdrant, back it up, THEN start the new version (stop=$s9 backup=$b9 up=$u9): $out"
# 9b. `gpu-mode off` deletes the container: the same version again is not backed up again …
rm -f "$T/stub/containers/qdrant"; start_svc qdrant
{ qupped && [ "$(qbaks)" -eq 1 ]; } || bad "9b: the same Qdrant version starting again must not back up again: $out"
# 9c. … and an older last version still is.
qfresh; mkdir -p "$T/club/backups"; echo "$QOLD" > "$T/club/backups/.qdrant-image"; start_svc qdrant
{ qupped && [ "$(qbaks)" -eq 1 ] && [[ "$out" == *"Qdrant moves from $QOLD to"* ]]; } || bad "9c: a deleted container must not hide Qdrant's version change: $out"
# 9d. nothing in the volume yet: started with no backup.
qfresh; start_svc qdrant STUB_DB_RC=1
{ qupped && [ "$(qbaks)" -eq 0 ] && [[ "$out" == *"failed=" ]]; } || bad "9d: an empty Qdrant must start with no backup: $out"
# 9e. the backup fails: the old version comes back, the new one does not start.
qfresh; ctr qdrant "$QOLD" true; start_svc qdrant STUB_TAR_RC=2
{ ! qupped && [ "$(qbaks)" -eq 0 ] && command grep -q 'docker start qdrant' "$STUB_LOG" && [[ "$out" == *"failed=qdrant (backup)"* ]]; } \
  || bad "9e: a failed backup must put the old Qdrant back and report it: $out"
# 9f. `upgrade` backs up once, not once itself and once more in the start.
qfresh; ctr qdrant "$QOLD" true; export STUB_LOG="$T/log9f"; : > "$STUB_LOG"
PATH="$T/bin:$PATH" bash "$ROOT/scripts/gpu-mode.sh" upgrade >/dev/null 2>&1
[ "$(command grep -c 'docker run .*--entrypoint tar .*qdrant_qdrant-data' "$STUB_LOG")" -eq 1 ] || bad "9f: upgrade must back Qdrant up exactly once"
# 9g. a service with no such data is just started, and leaves no record.
qfresh; start_svc searxng
{ command grep -qE '^\[searxng\] docker compose .* up -d' "$STUB_LOG" && ! command grep -q 'docker run' "$STUB_LOG" && [ -z "$(ls -A "$T/club/backups" 2>/dev/null)" ]; } \
  || bad "9g: a service without a backup must just start: $out"

[ "$fail" -eq 0 ] && echo "test-gpu-mode-service-upgrade: ok (drift detection, upgrade scope, backup-before-recreate, --no-backup, status, update.sh contract, request-logging warning, Open WebUI and Qdrant backed up before a version change)"
exit "$fail"
