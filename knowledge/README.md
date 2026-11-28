# knowledge/

The self-maintaining knowledge layer of the club-3090 project. This private Gitea mirror
(`gitea.alw.dk/alex/club-3090`) is the internal home for everything the agent learns from
the club, separate from the club's public GitHub upstream (`noonghunna/club-3090` =
`origin`, user fork `alexpolo1/club-3090` = `fork`).

## Cadence

- **Weekly** (Sunday 18:00 Europe/Copenhagen, cron `club3090-weekly-knowledge`):
  - `knowledge/weekly/YYYY-Www.md` — the week's club activity + our rig actions + takeaways
  - `knowledge/club-state.md` — re-synced from the canonical vault note
    (`obsidian-vault/Projects/AI/Club-3090.md`)
  - new files under `knowledge/benchmarks/` when measurements happen
- **Nightly 01:30** the planner may apply one sandboxed change and logs it in that night's
  plan (`~/dc3090/nightly/plans/` on .10) — the weekly file is where it all lands in git.

## Layout

| Path | What |
|---|---|
| `club-state.md` | Canonical club knowledge: people, hardware truth, model watch, open threads. Mirrored from the vault note; treat the vault as source of truth. |
| `weekly/` | One file per ISO week. Written by the agent, committed by the agent. |
| `benchmarks/` | Measured data from this rig (`.md` summary + raw `.json`). |

## Privacy rules

- This repo is **private** and stays on internal infra. Club member names, gossip,
  and scam-suspicion content live HERE only — never in the club's public GitHub,
  never in the public tracker (which is LAN-only, port 8792 on .96).
- **No negative/scam labels on real people, ever** (public or private). Credibility
  chips are positive-only (gold = expert, blue = notable). Suspicious listings are
  described in careful prose, attributed to community suspicion, about the listing —
  not as a person-label.
- No API keys / tokens / passwords anywhere under `knowledge/`.

## Sources (what the agent reads)

- `~/dc3090/` on .10 — dc3090.db (6 channels), per-channel AI summaries, digests,
  nightly plans (git repo with snapshot/rollback)
- QEngine live stats on .98 (docker `qengine-qwen38-27b-dual`, `:9393/api/stats`)
- the vault note above (pushed to `gitea.alw.dk/alex/obsidian-vault`)
