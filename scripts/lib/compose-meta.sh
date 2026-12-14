#!/usr/bin/env bash
#
# Tiny parser for hardware metadata stored as compose header comments.
#
# Expected form:
#   # Requires-min-vram-gb: 24
#   # Requires-min-gpu-count: 2
#   # Tensor-parallel: 2
#   # Requires-sm: 9.0+
#
# This intentionally does not parse YAML. These fields are comments so that
# older docker compose versions and direct `docker compose -f ... up` flows keep
# working unchanged.

_compose_meta_trim() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "$value"
}

# _compose_meta_norm_key_to <out-var> <key> — trim, '_'/' ' → '-', lowercase,
# assigned to OUT-VAR IN-PROCESS. ⚠️ Keep key normalisation free of $( ) and
# `tr`: compose_meta_get applies it (inlined) to every comment line, the
# CPU-offload composes carry 500+ of them, and the setup.sh picker fit-checks
# dozens of composes. The old `$(...) | tr` form forked ~4 processes per line —
# ~2.4 s for ONE header-less compose, ~100 s for the picker on a VM (#1382).
_compose_meta_norm_key_to() {
  local _cmn_k="$2"
  _cmn_k="${_cmn_k#"${_cmn_k%%[![:space:]]*}"}"
  _cmn_k="${_cmn_k%"${_cmn_k##*[![:space:]]}"}"
  _cmn_k="${_cmn_k//_/-}"
  _cmn_k="${_cmn_k// /-}"
  printf -v "$1" '%s' "${_cmn_k,,}"
}

_compose_meta_norm_key() {
  local out
  _compose_meta_norm_key_to out "$1"
  printf '%s' "$out"
}

# _compose_meta_canon_field_to <out-var> <field> — normalised REQUESTED key,
# with the short aliases (min-vram-gb, tp, …) expanded.
_compose_meta_canon_field_to() {
  local _cmc_f
  _compose_meta_norm_key_to _cmc_f "$2"
  case "$_cmc_f" in
    min-vram-gb) _cmc_f="requires-min-vram-gb" ;;
    min-gpu-count) _cmc_f="requires-min-gpu-count" ;;
    tp) _cmc_f="tensor-parallel" ;;
    sm) _cmc_f="requires-sm" ;;
  esac
  printf -v "$1" '%s' "$_cmc_f"
}

_compose_meta_wants_key() {
  local requested candidate
  _compose_meta_canon_field_to requested "$1"
  _compose_meta_norm_key_to candidate "$2"
  [[ "$candidate" == "$requested" ]]
}

compose_meta_get() {
  local compose_file="$1"
  local field="$2"

  [[ -f "$compose_file" ]] || return 1

  # The requested key is normalised ONCE, not once per line. Per line: trim the
  # candidate, then reject on length before paying for the rest — '_'/' ' → '-'
  # and lowercasing are 1:1 per character, so a length mismatch can never
  # normalise into a match. (Same result as _compose_meta_wants_key, inlined:
  # a function call per line is most of the cost on a 500-line header.)
  local want line key
  _compose_meta_canon_field_to want "$field"

  # Exact NEGATIVE prefilter — one C-level regex over the whole (lowercased)
  # file: if the key cannot occur anywhere, no line can match, so skip the
  # line walk. The header-less offload composes run to ~700 lines and are the
  # common miss (glm-5.3-flash alone ships 18). Plain [a-z0-9-] keys only —
  # every real field is one; anything else just takes the full walk.
  # (Don't "simplify" this to ${text//_/-}: that is quadratic in bash — ~115 ms
  # on one 45 KB compose.)
  if [[ "$want" =~ ^[a-z0-9-]+$ ]]; then
    local text re="${want//-/[-_ ]}"
    IFS= read -r -d '' text < "$compose_file" || true
    [[ "${text,,}" =~ $re ]] || return 1
  fi

  while IFS= read -r line; do
    [[ "$line" =~ ^[[:space:]]*# ]] || continue
    line="${line#*\#}"
    [[ "$line" == *:* ]] || continue
    key="${line%%:*}"
    key="${key#"${key%%[![:space:]]*}"}"
    key="${key%"${key##*[![:space:]]}"}"
    (( ${#key} == ${#want} )) || continue
    key="${key//_/-}"
    key="${key// /-}"
    if [[ "${key,,}" == "$want" ]]; then
      _compose_meta_trim "${line#*:}"
      return 0
    fi
  done < "$compose_file"

  return 1
}

compose_hw_sm_to_int() {
  local sm="$1"
  sm="${sm%%+}"
  sm="${sm//sm_/}"
  sm="${sm//SM_/}"
  sm="${sm// /}"
  [[ -z "$sm" ]] && { echo 0; return; }

  local major minor
  if [[ "$sm" == *.* ]]; then
    major="${sm%%.*}"
    minor="${sm#*.}"
  else
    major="$sm"
    minor="0"
  fi
  major="${major//[^0-9]/}"
  minor="${minor//[^0-9]/}"
  [[ -z "$major" ]] && major=0
  [[ -z "$minor" ]] && minor=0
  if [[ "${#minor}" -eq 1 ]]; then
    minor=$(( minor * 10 ))
  else
    minor="${minor:0:2}"
    [[ -z "$minor" ]] && minor=0
  fi
  echo $(( major * 100 + minor ))
}

compose_hw_vram_gb() {
  local mib="$1"
  echo $(( (mib + 1023) / 1024 ))
}

compose_hw_detect_gpus() {
  if [[ "${_COMPOSE_HW_GPU_CACHE_SET:-0}" == "1" ]]; then
    [[ -n "${_COMPOSE_HW_GPU_CACHE:-}" ]] || return 1
    printf '%s\n' "${_COMPOSE_HW_GPU_CACHE}"
    return 0
  fi

  if [[ -n "${CLUB3090_FAKE_GPUS:-}" ]]; then
    local fake parsed_fake="" f_idx f_name f_mem_mib f_sm
    IFS=',' read -ra _compose_fake_gpus <<< "${CLUB3090_FAKE_GPUS}"
    for fake in "${_compose_fake_gpus[@]}"; do
      IFS=':' read -r f_idx f_name f_mem_mib f_sm <<< "$fake"
      f_idx="$(_compose_meta_trim "${f_idx:-}")"
      f_name="$(_compose_meta_trim "${f_name:-}")"
      f_name="${f_name//_/ }"
      f_mem_mib="$(_compose_meta_trim "${f_mem_mib:-}")"
      f_sm="$(_compose_meta_trim "${f_sm:-}")"
      [[ -z "$f_idx" || -z "$f_mem_mib" ]] && continue
      parsed_fake+="${f_idx}"$'\t'"${f_name}"$'\t'"${f_mem_mib}"$'\t'"${f_sm}"$'\n'
    done
    parsed_fake="${parsed_fake%$'\n'}"
    _COMPOSE_HW_GPU_CACHE_SET=1
    _COMPOSE_HW_GPU_CACHE="$parsed_fake"
    [[ -n "$parsed_fake" ]] || return 1
    printf '%s\n' "$parsed_fake"
    return 0
  fi

  command -v nvidia-smi >/dev/null 2>&1 || return 1

  local query idx name mem_mib sm rest
  query="$(nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader,nounits 2>/dev/null)" || return 1
  [[ -n "$query" ]] || return 1

  local parsed=""
  while IFS=',' read -r idx name mem_mib sm rest; do
    idx="$(_compose_meta_trim "$idx")"
    name="$(_compose_meta_trim "$name")"
    mem_mib="$(_compose_meta_trim "$mem_mib")"
    sm="$(_compose_meta_trim "$sm")"
    [[ -z "$idx" || -z "$mem_mib" ]] && continue
    parsed+="${idx}"$'\t'"${name}"$'\t'"${mem_mib}"$'\t'"${sm}"$'\n'
  done <<< "$query"

  parsed="${parsed%$'\n'}"
  _COMPOSE_HW_GPU_CACHE_SET=1
  _COMPOSE_HW_GPU_CACHE="$parsed"
  [[ -n "$parsed" ]] || return 1
  printf '%s\n' "$parsed"
}

compose_hw_in_use_gpus() {
  # Returns GPU indices with non-trivial active compute work. Best-effort:
  # primary path maps compute-app UUIDs back to GPU indices; memory.used is
  # the fallback for drivers that do not expose compute app UUIDs.
  if [[ -n "${CLUB3090_FAKE_BUSY_GPUS:-}" ]]; then
    printf '%s\n' "${CLUB3090_FAKE_BUSY_GPUS//,/$'\n'}" | sed '/^$/d'
    return 0
  fi
  if [[ -n "${CLUB3090_FAKE_GPUS:-}" ]]; then
    return 0
  fi

  command -v nvidia-smi >/dev/null 2>&1 || return 0

  local uuid_query apps line uuid idx
  uuid_query="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader,nounits 2>/dev/null || true)"
  apps="$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits 2>/dev/null || true)"
  if [[ -n "$uuid_query" && -n "$apps" ]]; then
    while IFS=',' read -r uuid _pid; do
      uuid="$(_compose_meta_trim "$uuid")"
      [[ -z "$uuid" ]] && continue
      while IFS=',' read -r idx line; do
        idx="$(_compose_meta_trim "$idx")"
        line="$(_compose_meta_trim "$line")"
        if [[ "$line" == "$uuid" ]]; then
          printf '%s\n' "$idx"
        fi
      done <<< "$uuid_query"
    done <<< "$apps" | sort -u
    return 0
  fi

  local mem_used_lines used
  mem_used_lines="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null || true)"
  while IFS=',' read -r idx used; do
    idx="$(_compose_meta_trim "$idx")"
    used="$(_compose_meta_trim "$used")"
    [[ -z "$idx" || -z "$used" ]] && continue
    if [[ "$used" =~ ^[0-9]+$ ]] && (( used > 1024 )); then
      printf '%s\n' "$idx"
    fi
  done <<< "$mem_used_lines"
}

compose_hw_summary() {
  local gpu_lines
  gpu_lines="$(compose_hw_detect_gpus 2>/dev/null || true)"
  if [[ -z "$gpu_lines" ]]; then
    printf 'no NVIDIA GPUs detected'
    return 0
  fi

  local count=0 first_name="" first_gb="" mixed=0 idx name mem_mib sm
  while IFS=$'\t' read -r idx name mem_mib sm; do
    [[ -z "$idx" ]] && continue
    local gb
    gb="$(compose_hw_vram_gb "$mem_mib")"
    name="${name#NVIDIA }"
    name="${name#GeForce }"
    count=$((count + 1))
    if [[ -z "$first_name" ]]; then
      first_name="$name"
      first_gb="$gb"
    elif [[ "$name" != "$first_name" || "$gb" != "$first_gb" ]]; then
      mixed=1
    fi
  done <<< "$gpu_lines"

  if (( count == 0 )); then
    printf 'no NVIDIA GPUs detected'
  elif (( mixed == 0 )); then
    if (( count == 1 )); then
      printf '1× %s, %s GB' "$first_name" "$first_gb"
    else
      printf '%d× %s, %s GB each' "$count" "$first_name" "$first_gb"
    fi
  else
    local parts=()
    while IFS=$'\t' read -r idx name mem_mib sm; do
      [[ -z "$idx" ]] && continue
      name="${name#NVIDIA }"
      name="${name#GeForce }"
      parts+=("${name}, $(compose_hw_vram_gb "$mem_mib") GB")
    done <<< "$gpu_lines"
    local joined=""
    for part in "${parts[@]}"; do
      if [[ -z "$joined" ]]; then
        joined="$part"
      else
        joined="${joined} + ${part}"
      fi
    done
    printf '%s' "$joined"
  fi
}

compose_hw_requirement_text() {
  local min_vram_gb="$1"
  local min_gpu_count="$2"
  local requires_sm="${3:-}"

  local req
  if [[ "$min_gpu_count" == "1" ]]; then
    req="${min_vram_gb} GB+"
  else
    req="${min_gpu_count}× ${min_vram_gb} GB"
  fi
  if [[ -n "$requires_sm" && "$requires_sm" != "0.0" ]]; then
    req="${req}, sm_${requires_sm%%+}+"
  fi
  printf '%s' "$req"
}

compose_hw_compose_status() {
  local compose_file="$1"
  local min_vram_gb="" min_gpu_count="" requires_sm=""

  # Bail on the first missing required field: a header-less compose is
  # `unknown` either way, and each lookup is a full-file scan (the setup.sh
  # picker walks dozens of header-less composes — #1382).
  min_vram_gb="$(compose_meta_get "$compose_file" requires-min-vram-gb || true)"
  [[ -n "$min_vram_gb" ]] \
    && min_gpu_count="$(compose_meta_get "$compose_file" requires-min-gpu-count || true)"
  if [[ -z "$min_vram_gb" || -z "$min_gpu_count" ]]; then
    printf 'unknown|metadata unavailable'
    return 2
  fi
  requires_sm="$(compose_meta_get "$compose_file" requires-sm || true)"

  requires_sm="${requires_sm:-0.0}"
  local required_sm_int
  required_sm_int="$(compose_hw_sm_to_int "$requires_sm")"

  local gpu_lines
  gpu_lines="$(compose_hw_detect_gpus 2>/dev/null || true)"
  if [[ -z "$gpu_lines" ]]; then
    printf 'no|no NVIDIA GPUs detected'
    return 1
  fi

  local eligible_count=0 idx name mem_mib sm gb sm_int
  while IFS=$'\t' read -r idx name mem_mib sm; do
    [[ -z "$idx" ]] && continue
    gb="$(compose_hw_vram_gb "$mem_mib")"
    sm_int="$(compose_hw_sm_to_int "$sm")"
    if (( gb >= min_vram_gb && sm_int >= required_sm_int )); then
      eligible_count=$((eligible_count + 1))
    fi
  done <<< "$gpu_lines"

  if (( eligible_count >= min_gpu_count )); then
    printf 'ok|fits your rig'
    return 0
  fi

  printf 'no|needs %s (your rig: %s)' \
    "$(compose_hw_requirement_text "$min_vram_gb" "$min_gpu_count" "$requires_sm")" \
    "$(compose_hw_summary)"
  return 1
}

compose_hw_compose_eligible() {
  local status
  status="$(compose_hw_compose_status "$1" 2>/dev/null || true)"
  [[ "$status" == ok\|* ]]
}

# _compose_meta_registry_file <repo_root> <slug> <fallback-abs-path>
#
# Absolute path of SLUG's registered compose (registry_lookup_compose_path)
# when the registry resolves AND the file exists on disk; else FALLBACK
# verbatim. Used by compose_hw_model_status so its probe composes cannot drift
# from the catalog.
_compose_meta_registry_file() {
  local rel=""
  if declare -F registry_lookup_compose_path >/dev/null 2>&1; then
    rel="$(registry_lookup_compose_path "$2" 2>/dev/null || true)"
  fi
  if [[ -n "$rel" && -f "$1/$rel" ]]; then
    printf '%s\n' "$1/$rel"
  else
    printf '%s\n' "$3"
  fi
}

compose_hw_model_status() {
  local repo_root="$1"
  local model="$2"
  local candidates=()
  local friendly_need=""

  # Registry-first candidate resolution, sourced LAZILY: compose-meta.sh is
  # pulled in by switch.sh / preflight.sh / setup.sh, and none of those should
  # pay the ~1s registry emit unless THIS display path actually runs. The
  # literals below stay as fallbacks when the registry can't be consulted.
  if ! declare -F registry_lookup_compose_path >/dev/null 2>&1 \
     && [[ -f "${repo_root}/scripts/lib/registry-lookup.sh" ]]; then
    # shellcheck source=registry-lookup.sh
    source "${repo_root}/scripts/lib/registry-lookup.sh"
  fi
  REGISTRY_LOOKUP_ROOT="${repo_root}"

  case "$model" in
    qwen3.6-27b)
      candidates=(
        "$(_compose_meta_registry_file "$repo_root" vllm/minimal "${repo_root}/models/qwen3.6-27b/vllm/compose/single/autoround-int4/minimal.yml")"
      )
      friendly_need="needs 20 GB+ VRAM (24 GB recommended)"
      ;;
    gemma-4-31b)
      candidates=(
        "$(_compose_meta_registry_file "$repo_root" vllm/gemma-bf16-mtp "${repo_root}/models/gemma-4-31b/vllm/compose/dual/autoround-int4/bf16-mtp.yml")"
        "$(_compose_meta_registry_file "$repo_root" vllm/gemma-int8-mtp "${repo_root}/models/gemma-4-31b/vllm/compose/dual/autoround-int4/int8.yml")"
        "$(_compose_meta_registry_file "$repo_root" vllm/gemma-mtp-tp1 "${repo_root}/models/gemma-4-31b/vllm/compose/single/autoround-int4/fp8-mtp.yml")"
      )
      friendly_need="needs 32 GB+ on single card OR 2× 24 GB"
      ;;
    *)
      printf 'no|unknown model: %s' "$model"
      return 1
      ;;
  esac

  local file status
  for file in "${candidates[@]}"; do
    [[ -f "$file" ]] || continue
    status="$(compose_hw_compose_status "$file" 2>/dev/null || true)"
    if [[ "$status" == ok\|* ]]; then
      printf 'ok|fits your rig'
      return 0
    fi
  done

  printf 'no|%s (your rig: %s)' "$friendly_need" "$(compose_hw_summary)"
  return 1
}

# ---------------------------------------------------------------------------
# resolve_offload_residency <compose_file>
#
# Sizes CPU-offload RESIDENCY from DETECTED per-device VRAM and exports OT_G0..N,
# which the offload composes expand into their leading `-ot` slots.
#
# Division of labour (matches how VLLM_IMAGE is handled): profiles hold policy,
# LAUNCHERS resolve and inject, preflight gates. Nothing is hardcoded in a compose,
# because the right count is card-dependent — a 24 GB-tuned regex either wastes VRAM
# on a 32 GB card or OOMs a smaller one.
#
# ⚠️ THE FIT MODEL IS ADDITIVE, CALIBRATED FROM FIELD FAILURES — NOT a fraction.
#    fit = (FREE_i − reserve − first_card_extra[i==0] − margin) / bundle
#    An earlier ×0.55 multiplicative guard was correct on the 24 GB cards it was
#    calibrated on and left ~6 GB/card idle on 32 GB cards (community-measured:
#    worth +19% decode — #931). The overhead it absorbed is ADDITIVE (dense split
#    + drafter half + compute buffers + KV don't scale with card size), so the
#    model now subtracts it explicitly:
#      reserve           per-compose header (true per-card engine cost, DRAFTER-FREE)
#      draft_reserve     per-card VRAM the DRAFT MODEL will take (default 0 — see below)
#      first_card_extra  card 0 carries the larger drafter half + compute buffer
#                        (measured 660 MiB on 2x5090; default 768)
#
#    ⚠️ WHY draft_reserve IS ITS OWN TERM (#953). `reserve` is a STATIC per-compose
#    constant, and it used to be documented as already covering the "drafter half".
#    It cannot: the drafter loads AFTER this resolves, so FREE_i is read before the
#    draft model allocates, and a static number set before that cost was measured
#    silently understates it. On DeepSeek-Flash-Q8 (2x24 GB) the constant said
#    18000 MiB while the true per-card cost measured 19586-20028 — which is exactly
#    enough to flip fit from 0 to 1 on card 0. The sizer then granted a bundle the
#    engine could not place, and the experts silently stayed on CPU while the RAM
#    gate priced a bundle that never landed.
#    Defaults to 0, so every compose WITHOUT the header is bit-identical to before
#    and the #931 calibration points keep reproducing untouched.
#      margin            deep-prefill spike headroom. #931 brackets it: a card at
#                        556 MiB free DIED on a ~90K prefill; 896 MiB survived a
#                        full 188K NIAH ladder. Default 1024 (RESIDENCY_MARGIN_MB).
#    Sizing from FREE (not total) makes desktops / other consumers fall out
#    automatically and yields per-card asymmetric counts (7+8 on #931's rig) with
#    zero special-casing. Calibration points this must keep reproducing:
#    Q8-dual 1/card + IQ2-dual 3/card on 2x24 GB · IQ2 7 (desktop) + 8 (bare) on
#    2x32 GB (#931) · Q8-multi4 2/card on 4x24 GB (milano) · 0 on 16 GB cards.
#    The grant is floor-conservative: a borderline card may get one bundle fewer
#    than a hand-tuned pin — OT_G<i> overrides exist for exactly that.
#
# ⚠️ A LAYER'S EXPERTS MUST SIT ON THE CARD OWNING ITS DENSE TENSORS, or every token
#    pays a cross-PCIe hop. With `-sm layer` over N cards, layer i lives on card
#    floor(i*N/L) — so each card draws its resident layers from its OWN range.
#
# Emits nothing (leaving the composes' no-op defaults in place) when VRAM cannot be
# read or the header is absent. Degrading to all-experts-CPU is always safe; it is
# the config that runs anywhere.
# ---------------------------------------------------------------------------

# _offload_fit_count <free_mib> <reserve_mib> <bundle_mib> <per_card_cap>
#
# The per-card fit arithmetic, extracted so the residency INJECTOR and the RAM
# GATE (offload_residency_grant_mib → preflight_cpu_offload_ram) can never
# disagree about how many bundles a card holds. The additive model lives HERE
# and nowhere else. <free_mib> is the card's DETECTED free VRAM; <reserve_mib>
# is the caller-adjusted per-card engine cost (first-card extra already added).
# RESIDENCY_MARGIN_MB (default 1024) is the deep-prefill spike headroom — #931
# measured the bracket: 556 MiB free died at ~90K, 896 MiB survived 188K.
_offload_fit_count() {
  local free="$1" reserve="$2" bundle="$3" per_card="$4"
  local margin="${RESIDENCY_MARGIN_MB:-1024}"
  [[ "$margin" =~ ^[0-9]+$ ]] || margin=1024
  local avail=$(( free - reserve - margin ))
  (( avail < 0 )) && avail=0
  local fit=$(( avail / bundle ))
  (( fit > per_card )) && fit=$per_card
  printf '%s' "$fit"
}

# _offload_layers_for_card <card_i> <n_cards> <first_moe_layer> <moe_layers> <fit>
#
# ⭐ OUTER-EDGE SELECTION. Card 0 counts UP from the first MoE layer; the last card
# counts DOWN from the last. Middle cards work outward from their range centre.
#
# Why not "first layer of this card's nominal range": that lands exactly ON the
# -sm layer split point, which we do NOT know (the engine reports buffer sizes, not
# per-layer device assignment). Land on the wrong side and the bundle sits on a card
# that does not own the layer's dense tensors -- every token then pays a cross-PCIe
# hop, the precise pathology explicit device pinning exists to avoid. Working from
# the outer edges is correct for ANY split.
#
# Prints the pipe-separated layer list for the -ot regex. Shared with the RAM gate
# so the gate subtracts EXACTLY the bundles that will be pinned — count the entries
# here rather than trusting `fit` (out-of-range layers are dropped, never emitted).
_offload_layers_for_card() {
  local i="$1" n="$2" first="$3" layers="$4" fit="$5"
  local last=$(( first + layers - 1 ))
  local rule="" count lay
  for (( count=0; count<fit; count++ )); do
    if (( i == 0 )); then                       # first card: up from the bottom
      lay=$(( first + count ))
    elif (( i == n - 1 )); then                 # last card: down from the top
      lay=$(( last - count ))
    else                                        # middle: outward from the centre
      lay=$(( first + (2*i + 1) * layers / (2*n) + (count % 2 == 0 ? count/2 : -(count/2 + 1)) ))
    fi
    (( lay < first || lay > last )) && continue
    rule="${rule}${rule:+|}${lay}"
  done
  printf '%s' "$rule"
}

# _offload_rule_layer_count <ot_rule>
#
# Prints the number of layers named in an OT_G-style rule's `blk\.(a|b|c)\.`
# group; 0 if the rule doesn't have that shape. 0-on-unparseable is the safe
# direction: a malformed user rule most likely matches nothing at boot, so the
# RAM gate should price that card at worst case, not at what the user intended.
_offload_rule_layer_count() {
  local rule="$1" group
  case "$rule" in
    *'blk\.('*')'*) ;;
    *) printf '0'; return 0 ;;
  esac
  group="${rule#*'blk\.('}"
  group="${group%%')'*}"
  [[ -z "$group" ]] && { printf '0'; return 0; }
  local -a lays
  IFS='|' read -ra lays <<<"$group"
  printf '%s' "${#lays[@]}"
}

# --- exl3 CPU-MoE split, sized as a VRAM FIT (#1366 / #1361 step 7) ----------
# Same shape and the same override contract as resolve_offload_residency above:
# a fit, not a fraction. A target CPU-resident fraction is the OUTPUT of a fit,
# never an input -- it still cannot say whether the result fits, and the optimum
# is always "as few experts off-GPU as fit at the shipped CTX / KV". Shipping a
# fraction just relocates the hardcoded number, which is what #1360 hit: a
# 2x32 GB rig ran the 2x24 GB expert count and left ~16 GB of VRAM unused.
#
#   resident(split) = floor + (E - split) * L * b        [b = MiB per expert per layer]
#   split           = ceil( (E*L*b - SUM_i max(0, free_i - reserve_i)) / (L*b) ) + safety
#
# ⚠️ `reserve` here is NOT the `--autosplit-reserve` flag (512). exl3's autosplit
# does not obey that number -- it leaves FAR more idle (~6 GB at 204800/Q4/split
# 160 per the compose's own caveat), and free-VRAM arithmetic overstates what is
# reclaimable: 205 experts failed with `Insufficient VRAM in split` despite
# ~6.4 GiB apparently free (learnings/exllamav3-engine.md). This reserve is a
# per-card CALIBRATED constant absorbing everything that is not a CPU-offloadable
# expert: non-expert weights, KV at the shipped ctx, activations, and the
# headroom autosplit refuses to use. It also absorbs the ENGINE-PIN PACKING TERM,
# which is real and measured -- exl3 1.5.0 fits at split 144 where 1.5.1 needs
# 160 at the SAME total VRAM (44,214 vs 44,112 MiB), and 1.6.5 fits at 104, so
# the fit is not a pure function of bytes and the constant must be re-calibrated
# on a pin bump.
#
# ⚠️ A BAD FIT IS INVISIBLE. "Insufficient VRAM in split" crash-loops while
# TabbyAPI's port binds during load, so the endpoint answers the whole time.
# `RestartCount` is the only honest signal -- this injector is trustworthy only
# alongside the restart guard (#1354).
#
# Lowering the split never fights the host-RAM preflight: the CPU worker holds
# only the tail, so fewer CPU-resident experts is strictly LESS host RAM.
resolve_cpu_moe_split() {
  local compose_file="$1"
  [[ -f "$compose_file" ]] || return 0

  # No engine-specific constants in bash: every number comes from the compose.
  local experts; experts="$(compose_meta_get "$compose_file" cpu-moe-experts-per-layer || true)"
  [[ "$experts" =~ ^[0-9]+$ ]] || return 0          # not a cpu-moe-split compose
  local layers; layers="$(compose_meta_get "$compose_file" cpu-moe-layers || true)"
  [[ "$layers" =~ ^[0-9]+$ ]] || return 0
  # KiB per expert PER LAYER -- integer, and read from the safetensors tensor
  # table rather than computed from the quant name. Trellis codebook quants carry
  # scale/codebook overhead the nominal bpw understates (3.05bpw measures 1857
  # KiB where bpw x params predicts 1830).
  local ekib; ekib="$(compose_meta_get "$compose_file" cpu-moe-expert-kib || true)"
  [[ "$ekib" =~ ^[0-9]+$ ]] || return 0
  local reserve; reserve="$(compose_meta_get "$compose_file" cpu-moe-gpu-reserve-mib || true)"
  [[ "$reserve" =~ ^[0-9]+$ ]] || return 0
  local safety; safety="$(compose_meta_get "$compose_file" cpu-moe-split-safety-experts || true)"
  [[ "$safety" =~ ^[0-9]+$ ]] || safety=8
  local var; var="$(compose_meta_get "$compose_file" cpu-moe-split-env || true)"
  [[ "$var" =~ ^[A-Z][A-Z0-9_]*$ ]] || var="MOE_SPLIT"
  # The rig the reserve constant was fitted on. ONE point per tier today, so any
  # other rig is an EXTRAPOLATION -- and the risky direction is DOWNWARD (a bigger
  # card gets a smaller split, and a split that is too small crash-loops with
  # `Insufficient VRAM in split` while the port stays open). Say so instead of
  # presenting an extrapolated number as if it were measured.
  local cal_free; cal_free="$(compose_meta_get "$compose_file" cpu-moe-calibrated-free-mib || true)"
  [[ "$cal_free" =~ ^[0-9]+$ ]] || cal_free=0
  local cal_cards; cal_cards="$(compose_meta_get "$compose_file" cpu-moe-calibrated-cards || true)"
  [[ "$cal_cards" =~ ^[0-9]+$ ]] || cal_cards=0

  # Test seam: the guard reproduces the calibration points without a GPU, so nvidia-smi is
  # needed only on the real read below (#2293: the check sat above the seam, and on a box whose
  # test environment has no nvidia-smi every calibration point read "unset").
  local -a frees=()
  if [[ -n "${CPU_MOE_FREE_MIB:-}" ]]; then
    local f; for f in ${CPU_MOE_FREE_MIB}; do [[ "$f" =~ ^[0-9]+$ ]] && frees+=("$f"); done
  else
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    while read -r m; do [[ "$m" =~ ^[0-9]+$ ]] && frees+=("$m"); done \
      < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)
  fi
  (( ${#frees[@]} >= 1 )) || return 0

  # An explicit pin ALWAYS wins and is never clobbered -- same contract as
  # THREADS and OT_G<i>. Say so, and still print the fit we would have chosen,
  # because "my pin vs what the rig can hold" is the whole diagnostic.
  local pinned="${!var:-}"

  local bt=$(( layers * ekib ))                      # KiB per expert, ALL layers
  local avail_kib=0 i per
  for (( i=0; i<${#frees[@]}; i++ )); do
    per=$(( frees[i] > reserve ? frees[i] - reserve : 0 ))
    avail_kib=$(( avail_kib + per * 1024 ))
  done
  local need_kib=$(( experts * bt ))
  local split=0
  if (( need_kib > avail_kib )); then
    split=$(( ( (need_kib - avail_kib) + bt - 1 ) / bt ))   # ceil
  fi
  split=$(( split + safety ))
  (( split < 0 )) && split=0
  (( split > experts )) && split=$experts

  local pct=$(( split * 100 / experts ))
  local gib=$(( (avail_kib / 1024) / 1024 ))
  if [[ -n "$pinned" ]]; then
    echo "[cpu-moe] ${var}=${pinned} (YOUR pin, kept). The VRAM fit for this rig would be ${split}" >&2
    echo "          (${pct}% of ${experts} experts CPU-resident; ~${gib} GiB usable across ${#frees[@]} card(s))." >&2
  else
    export "${var}=${split}"
    echo "[cpu-moe] ${var}=${split} — VRAM fit: ${split}/${experts} experts CPU-resident (${pct}%), ~${gib} GiB" >&2
    echo "          usable across ${#frees[@]} card(s) after a ${reserve} MiB/card reserve, +${safety} safety experts." >&2
  fi
  # How far is this rig from the one the constant was fitted on?
  if (( cal_free > 0 )); then
    local dev=$(( (frees[0] * 100 / cal_free) - 100 ))
    (( dev < 0 )) && dev=$(( -dev ))
    if (( dev > 10 || (cal_cards > 0 && ${#frees[@]} != cal_cards) )); then
      echo "[cpu-moe] ⚠️  EXTRAPOLATED: the reserve constant was calibrated on ${cal_cards}x${cal_free} MiB free," >&2
      echo "          this rig is ${#frees[@]}x${frees[0]}. The fit scales linearly in expert bytes, but the" >&2
      echo "          reserve absorbs KV + activations + autosplit headroom + engine packing, none of" >&2
      echo "          which are strictly per-card. If the server crash-loops with \`Insufficient VRAM" >&2
      echo "          in split\` (the port STAYS OPEN — watch RestartCount, not /health), raise" >&2
      echo "          ${var} until it holds and please report the value on #1366." >&2
    fi
  fi
  # The engine profile's own selection rule, at the moment it matters. Nothing
  # told you that you were at the threshold before this line existed.
  local shown=$(( ${pinned:-$split} ))
  local shown_pct=$(( shown * 100 / experts ))
  if (( shown_pct > 50 )); then
    echo "[cpu-moe] ⚠️  ${shown_pct}% of experts are CPU-resident. exllamav3.yml's selection rule:" >&2
    echo "          over ~50% the model belongs on an engine with a REAL EXPERT CACHE — \`-mcs\` splits" >&2
    echo "          by expert INDEX (tail-N to CPU) with a slow rebalancing sweep, so it cannot win" >&2
    echo "          where most experts live off-card. GLM-5.3-Flash was rejected on exactly this" >&2
    echo "          basis at 80% (10.9 TPS, cards 5-8% utilised). Consider a smaller quant, more" >&2
    echo "          VRAM, or an llamacpp-club3090 moe-cache slug." >&2
  elif (( shown_pct == 50 )); then
    echo "[cpu-moe] ⚠️  exactly 50% CPU-resident — ON exllamav3.yml's threshold, not past it." >&2
  fi
  return 0
}

# --- vLLM UVA expert offload: CPU_OFFLOAD_GB from MEASURED points --------------
# CPU_OFFLOAD_GB is how many GiB of expert weights each vLLM worker keeps in host
# RAM (UVAOffloadConfig.cpu_offload_gb, "GiB ... per GPU"). A compose that pins it
# is sized for one card class: bucko's 30 is a 24 GB number, and a 32 GB card left
# ~7.5 GiB idle at it (paulp83, #1700). Unlike resolve_cpu_moe_split this is NOT a
# fit formula, on purpose:
#   - N GiB off the budget does not land as N GiB of VRAM. vLLM fills the budget in
#     load order, so the trailing layers' experts become resident, and the engine's
#     own expert cache shifts with them.
#   - The speed response is a threshold, not a slope: on 2x 5090, 26 measured no
#     faster than 30 and 22 was +12-17% decode (bucko upstream issue #7).
# So the compose lists MEASURED points and the sizer only ever picks one:
#
#   # CPU-Offload-GB-Measured: <value>@<min free MiB on every card> [...]
#
# It takes the LOWEST value whose requirement every card meets, reading FREE VRAM
# at launch (a desktop or another process on a card falls out on its own), and
# never extrapolates past a point: a bigger card gets the lowest measured value,
# not a guess. A CPU_OFFLOAD_GB you set (shell or settings file) always wins.
# Lowering it only ever LOWERS host RAM, so the CPU-Offload-Host-RAM-GB gate keeps
# pricing the worst case and never fights this. It always prints one line.
resolve_cpu_offload_gb() {
  local compose_file="$1"
  [[ -f "$compose_file" ]] || return 0
  local points; points="$(compose_meta_get "$compose_file" cpu-offload-gb-measured || true)"
  [[ -n "$points" ]] || return 0                    # not a sized compose
  # The compose's own default, read from the compose rather than restated in a
  # header, so the two cannot drift.
  local text="" default=""
  IFS= read -r -d '' text < "$compose_file" || true
  if [[ "$text" =~ CPU_OFFLOAD_GB:-([0-9]+) ]]; then default="${BASH_REMATCH[1]}"; fi
  [[ -n "$default" ]] || return 0

  # Test seam, as CPU_MOE_FREE_MIB: the guard reproduces the decision without a GPU.
  local -a frees=()
  local f
  if [[ -n "${CPU_OFFLOAD_GB_FREE_MIB:-}" ]]; then
    for f in ${CPU_OFFLOAD_GB_FREE_MIB}; do
      if [[ "$f" =~ ^[0-9]+$ ]]; then frees+=("$f"); fi
    done
  else
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    while read -r f; do
      if [[ "$f" =~ ^[0-9]+$ ]]; then frees+=("$f"); fi
    done < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)
  fi
  (( ${#frees[@]} >= 1 )) || return 0
  local min="${frees[0]}"
  for f in "${frees[@]}"; do
    if (( f < min )); then min="$f"; fi
  done

  # pick = the lowest measured value this rig meets; low = the lowest point at all.
  local p v r pick="" pick_need="" low="" low_need=""
  for p in $points; do
    [[ "$p" =~ ^([0-9]+)@([0-9]+)$ ]] || continue
    v="${BASH_REMATCH[1]}"; r="${BASH_REMATCH[2]}"
    if [[ -z "$low" ]] || (( v < low )); then low="$v"; low_need="$r"; fi
    if (( min >= r )) && { [[ -z "$pick" ]] || (( v < pick )); }; then pick="$v"; pick_need="$r"; fi
  done
  [[ -n "$low" ]] || return 0                       # header present but unparseable

  local fit="$default"
  if [[ -n "$pick" ]] && (( pick < default )); then fit="$pick"; fi

  local pinned="${CPU_OFFLOAD_GB:-}"
  if [[ -n "$pinned" ]]; then
    echo "[cpu-offload] CPU_OFFLOAD_GB=${pinned} (YOUR value, kept). The sizer would pick ${fit} here" >&2
    echo "              (smallest card ${min} MiB free; compose default ${default})." >&2
    # Below the default, a value is known to fit at or ABOVE a measured point this rig
    # meets (a higher value keeps more in host RAM, so less in VRAM), and known NOT to
    # fit at or BELOW one it doesn't. Anything else is unmeasured.
    if [[ "$pinned" =~ ^[0-9]+$ ]] && (( pinned < default )); then
      local safe=0 over="" over_need=""
      for p in $points; do
        [[ "$p" =~ ^([0-9]+)@([0-9]+)$ ]] || continue
        v="${BASH_REMATCH[1]}"; r="${BASH_REMATCH[2]}"
        if (( v <= pinned && min >= r )); then safe=1; fi
        if (( v >= pinned && min < r )); then over="$v"; over_need="$r"; fi
      done
      if (( safe == 0 )); then
        if [[ -n "$over" ]]; then
          if (( over == pinned )); then
            echo "[cpu-offload] ⚠️  ${pinned} was measured needing ${over_need} MiB free per card, and this rig's" >&2
          else
            echo "[cpu-offload] ⚠️  ${pinned} keeps at least as much on the GPU as ${over}, which needed ${over_need} MiB" >&2
            echo "              free per card, and this rig's" >&2
          fi
          echo "              smallest card has ${min}. Expect an out-of-memory at boot." >&2
        else
          echo "[cpu-offload] ⚠️  nothing measured says ${pinned} fits here (the lowest measured value, ${low}," >&2
          echo "              needs ${low_need} MiB free per card; the smallest here has ${min}). Watch the" >&2
          echo "              boot for an out-of-memory." >&2
        fi
      fi
    fi
    return 0
  fi

  if (( fit < default )); then
    export CPU_OFFLOAD_GB="$fit"
    echo "[cpu-offload] CPU_OFFLOAD_GB=${fit} (compose default ${default}): every card has at least ${pick_need} MiB" >&2
    echo "              free (smallest ${min}), the measured point in the compose header. Set" >&2
    echo "              CPU_OFFLOAD_GB yourself to override." >&2
  else
    echo "[cpu-offload] CPU_OFFLOAD_GB=${default} (compose default): the lowest measured value, ${low}, needs" >&2
    echo "              ${low_need} MiB free on every card, and the smallest here has ${min}." >&2
  fi
  return 0
}

resolve_offload_residency() {
  local compose_file="$1"
  [[ -f "$compose_file" ]] || return 0
  command -v nvidia-smi >/dev/null 2>&1 || return 0

  local bundle; bundle="$(compose_meta_get "$compose_file" cpu-offload-bundle-mib || true)"
  [[ "$bundle" =~ ^[0-9]+$ ]] || return 0          # not a residency-capable compose
  local layers; layers="$(compose_meta_get "$compose_file" cpu-offload-moe-layers || true)"
  [[ "$layers" =~ ^[0-9]+$ ]] || return 0
  local reserve; reserve="$(compose_meta_get "$compose_file" cpu-offload-gpu-reserve-mib || true)"
  [[ "$reserve" =~ ^[0-9]+$ ]] || reserve=18000
  # First MoE layer. Models with a DENSE PREFIX (Laguna=1, Inkling=2) have no experts
  # in their leading layers; a rule naming one silently matches NOTHING, so the user
  # gets fewer resident layers than we think we granted and host RAM errs UNSAFE.
  local first; first="$(compose_meta_get "$compose_file" cpu-offload-first-moe-layer || true)"
  [[ "$first" =~ ^[0-9]+$ ]] || first=0
  local extra; extra="$(compose_meta_get "$compose_file" cpu-offload-first-card-extra-mib || true)"
  [[ "$extra" =~ ^[0-9]+$ ]] || extra=768
  # Per-card DRAFT-MODEL VRAM (#953). 0 when absent => no behaviour change for any
  # compose that does not declare it. Overridable for A/B via RESIDENCY_DRAFT_MB.
  local draft; draft="$(compose_meta_get "$compose_file" cpu-offload-draft-reserve-mib || true)"
  [[ "$draft" =~ ^[0-9]+$ ]] || draft=0
  # WHICH card actually pays it (#1233). A drafter pinned with `-devd CUDA<n>` costs
  # VRAM on THAT card only, but `draft` used to be charged to every card -- so card 0
  # was reserved for a cost it never incurred and came back a bundle short. Unset =>
  # -1 => charge EVERY card, i.e. byte-for-byte today's behaviour for every compose
  # that does not declare it (the #931 calibration points are untouched).
  local draft_card; draft_card="$(compose_meta_get "$compose_file" cpu-offload-draft-card || true)"
  [[ "$draft_card" =~ ^[0-9]+$ ]] || draft_card=-1
  if [[ "${RESIDENCY_DRAFT_CARD:-}" =~ ^-?[0-9]+$ ]]; then draft_card="$RESIDENCY_DRAFT_CARD"; fi
  # ⚠️ plain `if`, NOT `[[ ]] && assign`: the latter returns non-zero when the
  # condition is false, and every caller runs under `set -e` — that aborts the
  # launcher mid-resolve. Same trap documented in preflight.sh.
  if [[ "${RESIDENCY_DRAFT_MB:-}" =~ ^[0-9]+$ ]]; then draft="$RESIDENCY_DRAFT_MB"; fi

  local -a frees=()
  while read -r m; do [[ "$m" =~ ^[0-9]+$ ]] && frees+=("$m"); done \
    < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)
  local n="${#frees[@]}"
  (( n >= 2 )) || return 0

  local per_card=$(( layers / n ))
  local i fit rule var applied="" res_i
  for (( i=0; i<n; i++ )); do
    res_i=$(( reserve + ( (draft_card < 0 || i == draft_card) ? draft : 0 ) + (i == 0 ? extra : 0) ))
    # An explicit OT_G<i> from the user/env ALWAYS WINS and is never clobbered —
    # same contract as THREADS (resolve_offload_threads). This is the supported
    # way to pin more residency than the sizer grants (the grant is deliberately
    # floor-conservative — club-3090 #931). The RAM gate prices the user's
    # ACTUAL pin (offload_residency_grant_mib counts the rule's layers), so the
    # two stay coherent.
    var="OT_G${i}"
    if [[ -n "${!var:-}" ]]; then
      # Sanity: a pin that exceeds the card's free space beyond the engine
      # reserve is a certain boot OOM. Warn loudly, don't block: the override
      # exists to out-judge us. First community hit: 8/card of Q8's 3264 MiB
      # bundles — an IQ2-sized recipe applied to the fat quant (#931).
      local ucount upin_mib
      ucount="$(_offload_rule_layer_count "${!var}")"
      upin_mib=$(( ucount * bundle ))
      if (( upin_mib > frees[i] - res_i )); then
        echo "[residency] WARN: OT_G${i} pins ${ucount} bundles = ~$(( upin_mib / 1024 )) GiB of experts, but card ${i}" >&2
        echo "            has only ~$(( (frees[i] > res_i ? frees[i] - res_i : 0) / 1024 )) GiB free beyond the reserve (bundle=${bundle} MiB on THIS quant —" >&2
        echo "            bundle sizes differ per quant tier; a layer count sized for one tier over-pins another)." >&2
        echo "            Expect a boot OOM; reduce the pin." >&2
      fi
      applied="${applied}${applied:+ · }card${i}: USER pin, ${ucount} bundles"
      continue
    fi
    fit="$(_offload_fit_count "${frees[i]}" "$res_i" "$bundle" "$per_card")"
    if (( fit < 1 )); then                        # leave this card's no-op default
      applied="${applied}${applied:+ · }card${i}: none (0 fit)"
      continue
    fi
    rule="$(_offload_layers_for_card "$i" "$n" "$first" "$layers" "$fit")"
    if [[ -z "$rule" ]]; then
      applied="${applied}${applied:+ · }card${i}: none (0 fit)"
      continue
    fi
    export "OT_G${i}=blk\.(${rule})\.ffn_(gate|up|down)_exps\.weight=CUDA${i}"
    applied="${applied}${applied:+ · }card${i}: auto ${fit} bundles (blk ${rule})"
  done
  # Say what will actually be pinned and WHO decided it. Three community
  # debugging rounds in two days (#931 twice, milano's multi4 boot) needed
  # docker-inspect forensics to answer exactly this — one boot line ends that.
  [[ -n "$applied" ]] && echo "[residency] ${applied}" >&2
  return 0
}

# ---------------------------------------------------------------------------
# offload_residency_grant_mib <compose_file>
#
# Prints the TOTAL MiB of expert bundles resolve_offload_residency will pin onto
# THIS rig's GPUs — same headers, same detection, same calibrated fit, same layer
# selection — so preflight's RAM gate can subtract bytes that will NOT be in host
# RAM. The compose's CPU-Offload-Host-RAM-GB header MUST therefore stay the
# ALL-experts-on-CPU worst case: the gate does the subtraction itself, and a
# header with residency pre-baked would double-count it and under-gate (a 4x16 GB
# rig fits ZERO bundles and truly needs the full worst case — the exact shape the
# multi4 header briefly shipped before this function existed).
#
# Prints 0 whenever the injector would emit nothing (no VRAM readable, <2 cards,
# not a residency-capable compose): "assume nothing resident" keeps the gate at
# the worst case, which is the safe direction.
# ---------------------------------------------------------------------------
offload_residency_grant_mib() {
  local compose_file="$1"
  [[ -f "$compose_file" ]] || { printf '0'; return 0; }
  command -v nvidia-smi >/dev/null 2>&1 || { printf '0'; return 0; }

  local bundle; bundle="$(compose_meta_get "$compose_file" cpu-offload-bundle-mib || true)"
  [[ "$bundle" =~ ^[0-9]+$ ]] || { printf '0'; return 0; }
  local layers; layers="$(compose_meta_get "$compose_file" cpu-offload-moe-layers || true)"
  [[ "$layers" =~ ^[0-9]+$ ]] || { printf '0'; return 0; }
  local reserve; reserve="$(compose_meta_get "$compose_file" cpu-offload-gpu-reserve-mib || true)"
  [[ "$reserve" =~ ^[0-9]+$ ]] || reserve=18000
  local first; first="$(compose_meta_get "$compose_file" cpu-offload-first-moe-layer || true)"
  [[ "$first" =~ ^[0-9]+$ ]] || first=0
  local extra; extra="$(compose_meta_get "$compose_file" cpu-offload-first-card-extra-mib || true)"
  [[ "$extra" =~ ^[0-9]+$ ]] || extra=768
  # Per-card DRAFT-MODEL VRAM (#953). 0 when absent => no behaviour change for any
  # compose that does not declare it. Overridable for A/B via RESIDENCY_DRAFT_MB.
  local draft; draft="$(compose_meta_get "$compose_file" cpu-offload-draft-reserve-mib || true)"
  [[ "$draft" =~ ^[0-9]+$ ]] || draft=0
  # WHICH card actually pays it (#1233). A drafter pinned with `-devd CUDA<n>` costs
  # VRAM on THAT card only, but `draft` used to be charged to every card -- so card 0
  # was reserved for a cost it never incurred and came back a bundle short. Unset =>
  # -1 => charge EVERY card, i.e. byte-for-byte today's behaviour for every compose
  # that does not declare it (the #931 calibration points are untouched).
  local draft_card; draft_card="$(compose_meta_get "$compose_file" cpu-offload-draft-card || true)"
  [[ "$draft_card" =~ ^[0-9]+$ ]] || draft_card=-1
  if [[ "${RESIDENCY_DRAFT_CARD:-}" =~ ^-?[0-9]+$ ]]; then draft_card="$RESIDENCY_DRAFT_CARD"; fi
  # ⚠️ plain `if`, NOT `[[ ]] && assign`: the latter returns non-zero when the
  # condition is false, and every caller runs under `set -e` — that aborts the
  # launcher mid-resolve. Same trap documented in preflight.sh.
  if [[ "${RESIDENCY_DRAFT_MB:-}" =~ ^[0-9]+$ ]]; then draft="$RESIDENCY_DRAFT_MB"; fi

  local -a frees=()
  local m
  while read -r m; do [[ "$m" =~ ^[0-9]+$ ]] && frees+=("$m"); done \
    < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)
  local n="${#frees[@]}"
  (( n >= 2 )) || { printf '0'; return 0; }

  local per_card=$(( layers / n ))
  local i fit rule total_mib=0 var ucount res_i
  local -a lays
  for (( i=0; i<n; i++ )); do
    res_i=$(( reserve + ( (draft_card < 0 || i == draft_card) ? draft : 0 ) + (i == 0 ? extra : 0) ))
    # A user-set OT_G<i> is what will ACTUALLY be pinned (the injector never
    # clobbers it) — price ITS layer count, not the auto fit, so the gate and
    # the boot describe the same config. First hit in the wild: a 123 GB box
    # gated on the auto grant (~12 GB) while the user was pinning 4x that
    # (#931). Unparseable user rule counts 0 = worst case, the safe direction.
    var="OT_G${i}"
    if [[ -n "${!var:-}" ]]; then
      ucount="$(_offload_rule_layer_count "${!var}")"
      total_mib=$(( total_mib + ucount * bundle ))
      continue
    fi
    fit="$(_offload_fit_count "${frees[i]}" "$res_i" "$bundle" "$per_card")"
    (( fit < 1 )) && continue
    rule="$(_offload_layers_for_card "$i" "$n" "$first" "$layers" "$fit")"
    [[ -z "$rule" ]] && continue
    IFS='|' read -ra lays <<<"$rule"
    total_mib=$(( total_mib + ${#lays[@]} * bundle ))
  done
  printf '%s' "$total_mib"
}

# ---------------------------------------------------------------------------
# resolve_offload_threads <compose_file>
#
# Exports THREADS = nproc/2 for CPU-offload composes, so `-t` tracks the RIG
# instead of a number that happened to suit the reference box.
#
# ⚠️ WHY nproc/2 AND NOT nproc: the offloaded decode path is SYNCHRONIZATION-bound,
#    not compute-bound — ~40 sequential GPU<->CPU handoffs per token with a thread
#    barrier at each. Past the knee, extra threads add barrier contention faster
#    than they add streaming, so throughput INVERTS rather than plateauing:
#    measured on 35B-A3B, -t 48 burned 94% CPU to deliver 31% of peak (-69% vs
#    -t 16). llama.cpp's own default is worse still (-31%, stack finding).
#
# ⚠️ HONEST SCOPE: on DeepSeek-V4-Flash the knee is FLAT — 16 / 24 measured
#    10.18 / 10.67, i.e. indistinguishable (tuning matrix A0/A1, 2026-08-06). So
#    this is shipped for ROBUSTNESS, not for a measured speedup on this model: a
#    hardcoded 24 oversubscribes a 4-core box and under-uses a 64-core one. Do not
#    quote a TPS gain for it.
#
# Why the launcher and not the compose: these composes carry NO entrypoint, so
# there is no shell to run `nproc` in. Adding `bash -c` would pull them into the
# `$$`-escaping regime that test-compose-nvlink-escape polices. Same division of
# labour as OT_G*: profiles hold policy, launchers resolve, preflight gates.
#
# An explicit THREADS from the user/env always wins and is never clobbered.
# ---------------------------------------------------------------------------
resolve_offload_threads() {
  local compose_file="$1"
  [[ -f "$compose_file" ]] || return 0
  [[ -n "${THREADS:-}" ]] && return 0            # user override wins
  declare -F is_cpu_offload_compose >/dev/null 2>&1 || return 0
  is_cpu_offload_compose "$compose_file" || return 0

  local n; n="$(nproc 2>/dev/null || echo 0)"
  [[ "$n" =~ ^[0-9]+$ ]] && (( n > 0 )) || return 0
  local t=$(( n / 2 ))
  (( t < 1 )) && t=1                             # single-core boxes still get 1
  export THREADS="$t"
  echo "[preflight] cpu-offload: threads=${t} (nproc/2 of ${n}) — offloaded decode is sync-bound; more threads invert"
}
