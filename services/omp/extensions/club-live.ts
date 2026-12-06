// club-live — keep omp roles pointed at the club alias on the model the
// club-3090 gateway is serving RIGHT NOW, including inside a running session.
//
// WHY THIS EXISTS
// The `club` provider scripts/omp-setup.sh writes discovers the gateway's
// routes, so a switch re-lists the models — but a RUNNING session stays pinned
// to the slug it started on. When a switch retires that slug, the session dies
// with "No model selected" and every subagent spawn inherits the breakage.
// This extension registers one virtual model, `club-live/live`, that never
// goes stale:
//
//   modelRoles:
//     default: club-live/live        # the alias — always the live local model
//     plan: club-live/live:xhigh     # effort suffixes work as usual
//     # a cloud orchestrator role stays literal and is NEVER touched:
//     # advisor: anthropic/claude-opus-4-5
//
// Effort suffixes resolve against the LADDER THE LIVE ROUTE ADVERTISES: the rendered
// block's own `reasoning_effort_levels` / `default_reasoning_effort` /
// `supports_none_reasoning_effort` for the serving slug (#1951 — the same facts the
// gateway renders for /model_group/info, so the alias and the route it names cannot
// drift), RESTRICTED to the rungs the settings family says the routes IMPLEMENT
// (`ladder.rungs`: the model's levels minus refusals, fold aliases excluded) — plus, when
// the family or route default is itself a name the route advertises but the base rungs do
// not carry, that one name joins the menu. The rendered
// list also carries names a route only ALIASES, and a stale one of those would ride this
// route's fold instead of landing on its default. The settings family is the fallback for a
// rendered view that predates those fields, and it stays the source of the CLIENT facts
// (reply cap, compat). omp CLAMPS a role's suffix to the registered list — a `:medium` role
// on GLM runs at `low`, `:xhigh` runs at `high` (verified against omp's wire: the nearest
// lower rung is sent; no error, and an effort the server has never heard of never reaches
// it).
//
// Three mechanisms, each scoped to the club-live provider alone:
// 1. before_provider_request rewrites the wire `model` from "live" to the slug
//    the gateway is serving, so the stable id always routes correctly, and
//    normalizes the effort to what THAT route accepts (see clampEffort). No other
//    request is modified — literal cloud selectors pass through.
// 2. The live slug comes from the GENERATED LOCAL BLOCK of the litellm-sync
//    rendered config — only local answering backends appear inside those
//    markers, never the user's own cloud routes from config.local.yaml. An
//    empty block means nothing local is serving: the alias keeps its last
//    registration (requests then fail honestly at the gateway until the rig
//    is back) rather than pointing at a cloud route. The alias NEVER asks the
//    gateway which model is live — /v1/models also lists config.local.yaml
//    routes, and a fallback there could point at the cloud exactly when the
//    rig is down. If the rendered view can't be read, nothing resolves.
//    A file watcher plus a slow poll notice switch.sh within ~2 seconds; a
//    RUNNING session moves at its next turn boundary — never mid-turn.
// 3. When the slug, its window, or the settings change, the provider is
//    re-registered and a session whose CURRENT model is a club-live model is
//    moved to the new registration with pi.setModel — the only API that
//    re-points a healthy session. Sessions on other providers (a cloud
//    orchestrator) are left exactly as they are.
//    A backstop covers dispatch that skips the rewrite hook (omp's compaction
//    and skill-compression paths send the wire model as-is): the rendered
//    block carries a `live` alias route mirroring the first serving route, so
//    the gateway resolves the alias name itself. Rig down means no alias
//    route — a `live` request then 400s honestly at the gateway.
//
// SETTINGS — one JSON file next to this extension, written by
// scripts/omp-setup.sh (its --auto-switching step; re-run it after a
// gateway-key rotate or a --gateway change, exactly as for the `club`
// provider):
//   renderedCfg  host path of the file the litellm container mounts (from
//                litellm_sync.mounted_runtime_path() — a worktree setup's
//                file can live outside the checkout)
//   gateway      the gateway URL omp-setup.sh was given
//   key          the gateway key, resolved through the club_config loader —
//                the extension never re-implements that precedence
//   families     the per-family CLIENT settings (reply cap, compat), plus the nameable
//                ladder (`efforts`), the BASE rungs (`rungs`) the clamp intersects the
//                route's advertisement with, and the default the extension falls back to
//                when the rendered route advertises none. Generated from the SAME lists
//                omp-setup.sh writes into models.yml, so the alias and the `club` provider
//                cannot drift. A slug in none of the families registers WITHOUT thinking —
//                the same as a `club/<id>` route discovery reports no override for.
// $CLUB_LIVE_JSON overrides the settings file's path, $CLUB_LIVE_CFG the
// rendered config's (both are how test-omp-club-live.sh points the extension
// at scratch files). Without a settings file the defaults are the documented
// clone location, http://127.0.0.1:4000, and the public compose default key.
import { existsSync, readFileSync, watch, type FSWatcher } from "node:fs";
import { createHash } from "node:crypto";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const PROVIDER = "club-live";
const MODEL_ID = "live";
const SELECTOR = `${PROVIDER}/${MODEL_ID}`;
const POLL_MS = 30_000;
const DEBOUNCE_MS = 1_500;
// Only used while nothing has resolved yet (gateway down, rig --down): the
// alias still lists, and the next successful tick replaces it.
const DEFAULT_CTX = 131_072;
const DEFAULT_MAX_OUT = 32_768;
// The compose default every install shares — the same last resort
// scripts/omp-setup.sh uses when no key is stored.
const PUBLIC_DEFAULT_KEY = "sk-litellm-master-key";
// The gateway scripts/omp-setup.sh defaults to (--gateway omitted). The
// staleness fix spells --gateway only when the install points elsewhere, so
// following it can never reset an install made against another local gateway.
const DEFAULT_GATEWAY = "http://127.0.0.1:4000";

// Provider-level compat: every club engine reads thinking off the chat
// template, takes the effort through chat_template_kwargs (#1690 — without
// those pins every request ran at the server's default, the slowest rung),
// and none of them takes a developer role. Per-family additions come from
// the settings file.
const PROVIDER_COMPAT: Record<string, unknown> = {
	supportsDeveloperRole: false,
	thinkingFormat: "qwen-chat-template",
	reasoningDisableMode: "none-effort",
};

function env(name: string): string | undefined {
	const v = process.env[name];
	return v && v.length > 0 ? v : undefined;
}

interface Family {
	ids: string[];
	ladder: { efforts: string[]; rungs?: string[]; defaultLevel: string };
	maxTokens: number;
	compat: Record<string, unknown>;
}
interface Settings {
	renderedCfg: string;
	gateway: string;
	key: string;
	families: Family[];
	// Staleness stamp written by scripts/omp-setup.sh (the #1951 leftover
	// docs/CODING_AGENTS.md flags): the checkout the install was generated
	// from, every file that decides its content (the list is stamp_files in
	// that script), and their hash. Absent on an install from before the
	// stamp — the pre-stamp silence applies.
	source?: { repo: string; files: string[]; hash: string };
	// Set when the settings file exists but is unreadable/corrupt; an absent
	// file is not a problem — that is the documented defaults path.
	problem?: string;
}

// The settings file sits beside the installed extension; CLUB_LIVE_JSON
// relocates it (tests). Re-read on every tick, so a re-run of omp-setup.sh
// (rotate, --gateway change, new family) lands without restarting omp.
function settingsPath(): string {
	return env("CLUB_LIVE_JSON") ?? join(dirname(fileURLToPath(import.meta.url)), "club-live.json");
}
function loadSettings(): Settings {
	let raw: Record<string, unknown> = {};
	let problem: string | undefined;
	try {
		raw = JSON.parse(readFileSync(settingsPath(), "utf8")) as Record<string, unknown>;
	} catch (err) {
		// An absent file means the documented defaults. A file that IS there
		// but is unreadable or corrupt must be said out loud, not silently
		// downgraded to the public default key — the alias would 401 at the
		// gateway with nothing to point at. tick() surfaces `problem`.
		if ((err as NodeJS.ErrnoException).code !== "ENOENT")
			problem = `settings file is unreadable or corrupt (${err instanceof Error ? err.message : String(err)}); running on defaults`;
	}
	const rendered =
		env("CLUB_LIVE_CFG") ??
		(typeof raw.renderedCfg === "string"
			? raw.renderedCfg
			: join(env("HOME") ?? homedir(), "club-3090", "services", "litellm", "config.runtime.yaml"));
	// The staleness stamp: pass through only a well-formed one; anything else
	// degrades to "no stamp" (silent, the pre-stamp behavior).
	const src = asRecord(raw.source);
	const source =
		src && typeof src.repo === "string" && (src.repo as string).length > 0 &&
		Array.isArray(src.files) && (src.files as unknown[]).every((f) => typeof f === "string") &&
		typeof src.hash === "string"
			? { repo: src.repo as string, files: src.files as string[], hash: src.hash as string }
			: undefined;
	return {
		renderedCfg: rendered,
		gateway: typeof raw.gateway === "string" ? raw.gateway : DEFAULT_GATEWAY,
		key: typeof raw.key === "string" && raw.key ? raw.key : PUBLIC_DEFAULT_KEY,
		// A malformed family entry degrades like an unknown slug (registers
		// without thinking) instead of handing the host a half-built model.
		// `ladder.rungs` is deliberately NOT part of that check: it is optional (an
		// install from before #2109 has none), and wireFor falls back to `efforts`.
		families: Array.isArray(raw.families)
			? (raw.families as Family[]).filter(
					(f) =>
						!!f && Array.isArray(f.ids) && Array.isArray(f.ladder?.efforts) &&
						typeof f.ladder?.defaultLevel === "string" && typeof f.maxTokens === "number" &&
						!!f.compat && typeof f.compat === "object",
				)
			: [],
		source,
		problem,
	};
}

function familyFor(settings: Settings, slug: string | undefined): Family | undefined {
	if (!slug) return undefined;
	return settings.families.find((f) => Array.isArray(f.ids) && f.ids.includes(slug));
}

// The stale-install check (#1951 leftover). omp-setup.sh stamps club-live.json
// with a hash over every input the install derives from — the generator, the
// extension it installs, the registry and the readers it shells out to, every
// model/engine profile, every compose a slug points at, and the local layer when
// present (stamp_files in scripts/omp-setup.sh is that list) — and this
// recomputes it against the checkout the stamp names. A mismatch means models.yml
// and club-live.json predate a profile edit, a compose's REASONING_EFFORT or a
// pin bump: say so, with the fix, instead of silently running old ladders.
// Silent only when nothing is provable: no stamp (an install from before it), or
// a checkout that moved or is gone. A listed input that no longer EXISTS is
// drift, NOT silence — deciding "gone" by the first unreadable file would let a
// renamed profile mute the check for good, so the checkout is probed by the
// generator's own entry point instead. Exported for test-omp-club-live.sh.
export function staleness(settings: Settings): string | undefined {
	const s = settings.source;
	if (!s) return undefined;
	const setup = join(s.repo, "scripts", "omp-setup.sh");
	if (!existsSync(setup)) return undefined; // the checkout moved, or is gone
	const h = createHash("sha256");
	const missing: string[] = [];
	for (const rel of [...s.files].sort()) {
		let bytes: Buffer;
		try {
			bytes = readFileSync(join(s.repo, ...rel.split("/")));
		} catch {
			missing.push(rel); // an input the checkout dropped IS the drift
			continue;
		}
		h.update(rel, "utf8");
		h.update(Buffer.from([0]));
		h.update(bytes);
		h.update(Buffer.from([0x0a]));
	}
	// The fix as a command that reproduces THIS install: absolute (the docs'
	// relative one only works from inside the checkout), and carrying --gateway
	// whenever the install's gateway is not the script's default.
	const fix = `re-run bash ${setup} --auto-switching` +
		(settings.gateway === DEFAULT_GATEWAY ? "" : ` --gateway ${settings.gateway}/v1`) +
		" to refresh models.yml and club-live.json";
	if (missing.length)
		return `installed settings name ${missing.length} input${missing.length > 1 ? "s" : ""} the checkout no longer ` +
			`has (${missing.slice(0, 3).join(", ")}${missing.length > 3 ? `, +${missing.length - 3} more` : ""}); ${fix}`;
	const now = h.digest("hex");
	if (now === s.hash) return undefined;
	return `installed settings predate a profile or pin change (${s.hash.slice(0, 8)} -> ${now.slice(0, 8)}); ${fix}`;
}

// What the live route actually accepts on the wire, and what to fall back to.
// The route's own model_info is the source (#1951); the settings family supplies
// the ladder/default when the rendered view carries none (a view rendered before
// phase 2, or a route whose effort facts are unknown) and always the budget fact.
// `undefined` = the alias registered WITHOUT thinking (no family for this slug, or
// nothing to advertise), so the clamp leaves any effort ALONE but still drops what
// only a family can license: a `null` effort and a thinking budget (see the hook).
interface WireFacts {
	efforts: string[];
	defaultLevel: string;
	supportsNone: boolean;
	budget: boolean;
}

function pickDefault(ladder: string[], candidates: (string | undefined)[]): string | undefined {
	for (const c of candidates) {
		if (c && ladder.includes(c)) return c;
	}
	return undefined;
}

function wireFor(settings: Settings, live: LiveInfo | null): WireFacts | undefined {
	const fam = familyFor(settings, live?.slug);
	if (!fam) return undefined;
	// The BASE rungs, not the generated ladder: `efforts` is levels-minus-refusals PLUS the
	// fold sources every route serving the id agrees on, so for an id whose routes all fold
	// the same way it already names the aliases — `high`/`max`/`minimal` on the Qwen template,
	// `medium`/`xhigh` on Maya's. Intersecting the route advertisement with THAT leaves the
	// aliases in and re-opens the switch window this phase exists to close: measured on the
	// generated families for `thinkingcap38-27b` and `hy4-flash`, a stale `max` passed the
	// membership test and rode the fold to `xhigh`. `rungs` is the same list without them.
	// An install from before that field falls back to `efforts` rather than losing the family;
	// re-running `omp-setup.sh --auto-switching` writes it.
	const declared = fam.ladder.rungs?.length ? fam.ladder.rungs : fam.ladder.efforts;
	if (!declared.length) return undefined;
	// The rendered list is what the route ACCEPTS: the rungs it implements minus the ones it
	// refuses, then the FOLD SOURCES — names it aliases rather than implements (`max` -> xhigh
	// on the Qwen template, `medium` -> high on Maya's). The clamp needs the rungs the route
	// really has, so the aliases drop out here: that is what makes a stale `max` from a GLM
	// registration land on this route's default instead of riding the fold to xhigh. A route
	// that shares no rung with the model profile is a metadata bug; advertising the profile
	// ladder beats an empty thinking menu, and the clamp then passes whatever the route does
	// take.
	const route = live?.efforts ?? [];
	const shared = route.length ? declared.filter((e) => route.includes(e)) : declared;
	let ladder = shared.length ? shared : declared;
	// Default precedence: the route's rendered default, then the family's. A family default
	// can sit OUTSIDE the base rungs: compute_families expresses a fold-target default by the
	// fold SOURCE that reaches it (a compose that sets REASONING_EFFORT to a fold source, or
	// a default that is a fold target, reaches that shape — no catalog id does today, every
	// generated default is a base rung, so this is a safety net the synthetic leg pins). The
	// route does accept that name, so it joins the menu instead of the default falling
	// through to an arbitrary rung.
	const candidates = [live?.defaultEffort, fam.ladder.defaultLevel];
	let def = pickDefault(ladder, candidates);
	let joined: string | undefined;
	if (!def) {
		for (const c of candidates) {
			if (c && route.includes(c)) {
				def = c;
				joined = c;
				break;
			}
		}
	}
	if (joined) {
		// Rebuild in the GENERATED order (base rungs, then the fold sources in the
		// generator's maps order), not appended: omp's suffix clamp resolves an above-top
		// role onto the nearest lower menu entry, and a downward fold source appended last
		// would sit above the top base rung in menu order.
		ladder = fam.ladder.efforts.filter((e) => ladder.includes(e) || e === joined);
	}
	const eb = asRecord(asRecord(fam.compat)?.["extraBody"]);
	return {
		efforts: ladder,
		// Nothing named a rung that is on the menu: the LOWEST one, never the top. The #1951
		// round-down rule points this way and the 2026-11-06 findings called the top-rung
		// fallback actively harmful — the top is the busiest rung the route has. Reachable
		// only when a stale settings file disagrees with the current render, or when a family
		// default is a fold source the route does not advertise.
		defaultLevel: def ?? ladder[0],
		supportsNone: live?.supportsNone === true,
		budget: typeof eb?.["thinking_token_budget"] === "number",
	};
}

// The clamp (#1951 phase 4). A RUNNING session keeps the effort its registration
// advertised, so a switch can leave a rung on the wire that the NEW route has never
// heard of — GLM's `max` reaching a Qwen route, or omp's thinking-off `none` reaching a
// route that cannot turn thinking off that way (llama.cpp answers 200 and renders the
// prompt as `xhigh`). Every row of the settled decision table:
//
//   in the route's ladder   a valid request for THIS route -> pass unchanged
//   outside it              a stale rung from another route, or a name this route only
//                           aliases -> the route's own default
//   null                    "no thinking config" -> drop the key, engine default
//   absent                  raw client / principle 1 -> never inject
//   "none"                  thinking off -> pass only if the route takes `none`; else its
//                           LOWEST admitted rung, NEVER the default (an off request must
//                           not land on the busiest rung the route happens to default to)
//
// `undefined` = leave the key alone; `null` = drop it. Exported for
// test-omp-club-live.sh, which pins every row.
export function clampEffort(value: unknown, w: WireFacts): string | null | undefined {
	if (value === undefined) return undefined;
	if (value === null) return null;
	if (typeof value !== "string") return w.defaultLevel;
	if (value === "none") return w.supportsNone ? "none" : w.efforts[0];
	return w.efforts.includes(value) ? value : w.defaultLevel;
}

interface LiveInfo {
	slug: string;
	ctxWindow: number;
	maxOut: number;
	// The route's own effort advertisement, read from THIS route's model_info.
	// Absent when the route declares no ladder (an older rendered view, or a route
	// whose effort facts are unknown) — the family's ladder covers that case.
	efforts?: string[];
	defaultEffort?: string;
	supportsNone?: boolean;
}

// The generated block between litellm_sync's BEGIN/END markers holds ONLY the
// local serving routes; the user's own routes (config.local.yaml — possibly
// cloud) are appended after END at the same indent, and an empty block carries
// just a "nothing serving" comment. Scoping to the block is what keeps the
// alias from ever resolving to a cloud route. Exported for
// test-omp-club-live.sh, which feeds it render_block()'s real output.
const BLOCK = /^ {2}# === BEGIN GENERATED LOCAL BLOCK[\s\S]*?^ {2}# === END GENERATED LOCAL BLOCK ===$/m;

export function parseRenderedConfig(text: string): LiveInfo | null {
	const block = BLOCK.exec(text);
	if (!block) return null; // not a litellm-sync rendered view
	const starts = [...block[0].matchAll(/^ {2}- model_name:/gm)].map((m) => m.index);
	if (starts.length === 0) return null; // "(no local routes right now)"
	// Everything below comes from THIS route's own model_info — a route whose engine
	// reports no context must not inherit the next route's window, and an alias must
	// not inherit the ladder of the route it shares a port with.
	const route = block[0].slice(starts[0], starts.length > 1 ? starts[1] : block[0].length);
	const slug = /^ {2}- model_name:\s*(\S+)/.exec(route)?.[1];
	if (!slug) return null;
	const mi = /max_input_tokens:\s*(\d+)/.exec(route);
	const mo = /max_output_tokens:\s*(\d+)/.exec(route);
	// The effort advertisement litellm_sync.model_info renders (#1951): the NAMEABLE
	// set (the model's ladder minus refused rungs, then the fold sources), the route's
	// default, and whether it takes `none`. All three are optional by design — the
	// default is OMITTED when it is `max` (outside litellm's Literal) or a refused rung,
	// and supports_none only appears when it was probed. An empty list is no ladder.
	const levels = /reasoning_effort_levels:\s*\[([^\]]*)\]/.exec(route)?.[1];
	const efforts = (levels ?? "").split(",").map((s) => s.trim()).filter((s) => s.length > 0);
	const dflt = /default_reasoning_effort:\s*(\S+)/.exec(route)?.[1];
	const none = /supports_none_reasoning_effort:\s*(true|false)/.exec(route)?.[1];
	return {
		slug,
		ctxWindow: mi ? Number(mi[1]) : DEFAULT_CTX,
		maxOut: mo ? Number(mo[1]) : DEFAULT_MAX_OUT,
		...(efforts.length ? { efforts } : {}),
		...(dflt ? { defaultEffort: dflt } : {}),
		...(none ? { supportsNone: none === "true" } : {}),
	};
}

// FAIL CLOSED: the rendered view is the only source. The gateway's /v1/models
// also lists the user's config.local.yaml routes, so falling back to it could
// point the alias at a CLOUD model exactly when the rig is down. Unresolved
// instead: the request passes through and the gateway 400s honestly.
async function resolveLive(settings: Settings): Promise<LiveInfo | null> {
	let text = "";
	try {
		text = readFileSync(settings.renderedCfg, "utf8");
	} catch {
		return null;
	}
	return parseRenderedConfig(text);
}

// ---- minimal shapes of the omp surfaces this extension touches -------------
// Deliberately structural rather than importing @oh-my-pi/pi-coding-agent:
// the extension runs under omp's loader, and these are exactly the calls it
// makes — a host-side signature change shows up as a type error here, not as
// a runtime surprise.

interface ModelLike {
	id: string;
	name: string;
	reasoning: boolean;
	input: string[];
	thinking?: { mode: string; efforts: string[]; defaultLevel: string };
	cost: { input: number; output: number; cacheRead: number; cacheWrite: number };
	contextWindow: number;
	maxTokens: number;
}
interface ModelFacade {
	current(): { provider: string; id: string } | undefined;
	resolve?(selector: string): string | undefined;
}
interface UiLike {
	notify?(message: string, level?: string): void;
}
interface CtxLike {
	models?: ModelFacade;
	ui?: UiLike;
	setInterval?(fn: () => void, ms: number): void;
}
interface PiLike {
	on(event: string, handler: (...args: unknown[]) => unknown): void;
	registerProvider(id: string, config: Record<string, unknown>): void;
	unregisterProvider?(id: string): void;
	registerCommand(name: string, spec: { description: string; handler: (args: string, ctx: CtxLike) => Promise<void> }): void;
	setModel(model: string): Promise<boolean>;
}

function asRecord(value: unknown): Record<string, unknown> | undefined {
	return value && typeof value === "object" ? (value as Record<string, unknown>) : undefined;
}

export default function (pi: PiLike): void {
	// null = nothing resolved yet (fresh boot, gateway down, or rig --down).
	// Never a stale guess: a wrong slug 400s at the gateway and looks like a
	// broken rig; an unresolved alias passes the request through and the
	// gateway 400s honestly ("model 'live' not found").
	let live: LiveInfo | null = null;
	let settings = loadSettings();
	// Fingerprint of the settings the running registration was built from —
	// gateway, key, families. MUST stay in lockstep with register()'s
	// fingerprint line: any of them changing re-registers, so a --gateway
	// change lands on the next tick like a rotate does (what the docs promise).
	let registeredFrom = "";
	let boundCtx: CtxLike | undefined;
	let agentBusy = false;
	let pendingMove = false; // a change landed while busy: move at agent_end
	let servingNow = false; // the last resolve saw a route; false = last-known-good
	let warnedProblem = ""; // the settings problem already surfaced (warn once per change)
	let warnedStale = ""; // the staleness message already surfaced (warn once per change)
	let refreshInFlight = false;
	let refreshPending = false;
	let watcher: FSWatcher | undefined;
	let watchedDir = "";
	{
		let text = "";
		try {
			text = readFileSync(settings.renderedCfg, "utf8");
		} catch {
			/* the 2 s tick(true) below retries */
		}
		live = parseRenderedConfig(text);
		servingNow = live !== null;
	}

	function register(): void {
		// Re-registering the same provider id replaces the registration; drop
		// the old one first when the host exposes the teardown hook.
		registeredFrom = JSON.stringify([settings.gateway, settings.key, settings.families]);
		const fam = familyFor(settings, live?.slug);
		const w = wireFor(settings, live);
		pi.unregisterProvider?.(PROVIDER);
		pi.registerProvider(PROVIDER, {
			baseUrl: `${settings.gateway}/v1`,
			apiKey: settings.key,
			api: "openai-completions",
			compat: { ...PROVIDER_COMPAT, ...(fam?.compat ?? {}) },
			models: [
				{
					// Stable id: roles written as `club-live/live` survive every
					// switch; before_provider_request maps it to the live slug.
					id: MODEL_ID,
					name: live ? `club-3090 live (${live.slug})` : "club-3090 live (not resolved yet)",
					// A slug in no family registers WITHOUT thinking — the same as a
					// `club/<id>` route that has no override: omp goes by what discovery
					// reports, which is nothing. The ladder and the default are the LIVE
					// ROUTE's own advertisement (#1951), so a switch re-registers the
					// rung set the new slug actually accepts.
					reasoning: w !== undefined,
					input: ["text"],
					thinking: w ? { mode: "effort", efforts: w.efforts, defaultLevel: w.defaultLevel } : undefined,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: live?.ctxWindow ?? DEFAULT_CTX,
					maxTokens: fam?.maxTokens ?? live?.maxOut ?? DEFAULT_MAX_OUT,
				} satisfies ModelLike,
			],
		});
	}
	try {
		register();
	} catch (err) {
		// A host-side rejection here must not break omp startup: the alias
		// simply does not list until the first tick retries, and tick's catch
		// surfaces the error once a session exists.
		console.error(`club-live: initial registration failed: ${err instanceof Error ? err.message : String(err)}`);
	}

	// The alias's own resolution for agent turns, plus the effort clamp. omp's
	// compaction and skill-compression dispatch skip this hook and send the wire model
	// as-is — the gateway's `live` alias route (litellm_sync.render_block) resolves
	// those, and they keep today's behavior (no effort → engine default). While nothing
	// has resolved AND no alias route exists (rig down), the request passes through and
	// the gateway 400s honestly.
	pi.on("before_provider_request", (event: unknown) => {
		const payload = asRecord(asRecord(event)?.["payload"]);
		if (!payload) return undefined;
		const model = payload["model"];
		if (model !== MODEL_ID && model !== SELECTOR) return undefined;
		if (!live) return undefined;
		const next: Record<string, unknown> = { ...payload, model: live.slug };
		// A copy of chat_template_kwargs, installed only when something inside it changes —
		// the caller's object is never mutated.
		const kwargsCopy = (): Record<string, unknown> => {
			const copy = { ...(asRecord(payload["chat_template_kwargs"]) as Record<string, unknown>) };
			next["chat_template_kwargs"] = copy;
			return copy;
		};
		// `null` is omp's "no thinking config": the key must go, so the engine default applies.
		const dropNullEffort = (holder: Record<string, unknown>): void => {
			if (holder["reasoning_effort"] === null) delete holder["reasoning_effort"];
		};
		const w = wireFor(settings, live);
		if (!w) {
			// Registered without thinking: there is no ladder to clamp a rung against, so a
			// string effort passes through as it does for any other provider. The two rules
			// that need no ladder still apply — this is the regime where omp actually serializes
			// `null` (no thinking config to name), and a route with no family declares no
			// thinking budget, so a budget left over from the previous slug must not reach it.
			dropNullEffort(next);
			const bare = asRecord(payload["chat_template_kwargs"]);
			if (bare && bare["reasoning_effort"] === null) dropNullEffort(kwargsCopy());
			delete next["thinking_token_budget"];
			return next;
		}
		// omp writes the effort at top level or inside chat_template_kwargs depending on
		// the compat mode, so BOTH placements are normalized against the live route.
		const place = (holder: Record<string, unknown>): void => {
			if (!("reasoning_effort" in holder)) return;
			const v = clampEffort(holder["reasoning_effort"], w);
			if (v === undefined) return;
			if (v === null) delete holder["reasoning_effort"];
			else holder["reasoning_effort"] = v;
		};
		place(next);
		const kwargs = asRecord(payload["chat_template_kwargs"]);
		if (kwargs && "reasoning_effort" in kwargs) place(kwargsCopy());
		// A thinking budget the live family never declared: drop it rather than let a
		// budget measured against another engine reach this route.
		if (!w.budget) delete next["thinking_token_budget"];
		return next;
	});

	pi.on("agent_start", async () => {
		agentBusy = true;
	});
	pi.on("agent_end", async () => {
		agentBusy = false;
		// A switch that landed mid-turn registered the new provider but
		// deferred the session move; apply it now, at the boundary.
		if (pendingMove) {
			pendingMove = false;
			void tick(true);
		}
	});

	async function tick(force = false): Promise<void> {
		if (refreshInFlight) {
			refreshPending = true; // a watcher hit during a poll must not be lost
			return;
		}
		refreshInFlight = true;
		try {
			do {
				refreshPending = false;
				settings = loadSettings(); // rotate / --gateway / families land here
				installWatcher(); // the settings may have moved the rendered file
				const next = await resolveLive(settings);
				servingNow = next !== null;
				if (settings.problem && settings.problem !== warnedProblem) {
					warnedProblem = settings.problem;
					boundCtx?.ui?.notify?.(`club-live: ${settings.problem}`, "warning");
				}
				if (!next) continue; // keep the last-known-good; the next round retries
				// Any field of the resolved route counts, INCLUDING the effort
				// advertisement: a re-render that only changes the rung set (a profile
				// fact edited, a pin bump) must re-register, or the alias keeps
				// advertising the old ladder and the clamp keeps the old rung set.
				const changed = !live || JSON.stringify(next) !== JSON.stringify(live);
				const settingsMoved =
					JSON.stringify([settings.gateway, settings.key, settings.families]) !== registeredFrom;
				if (!changed && !settingsMoved && !force) continue;
				live = next;
				register(); // fresh window, gateway, ladder, and key
				if (agentBusy) {
					pendingMove = true; // don't yank mid-turn; agent_end applies it
					continue;
				}
				// Move sessions that are ON the alias to the new registration —
				// never a session whose model is someone else's (cloud orchestrators).
				const current = boundCtx?.models?.current?.();
				if (current && current.provider === PROVIDER) {
					const target = boundCtx?.models?.resolve?.(SELECTOR) ?? SELECTOR;
					if (await pi.setModel(target)) {
						if (changed) boundCtx?.ui?.notify?.(`club-live: switched to ${next.slug}`);
					} else if (force) {
						boundCtx?.ui?.notify?.(`club-live: ${next.slug} not resolvable yet`, "warning");
					}
				} else if (changed) {
					boundCtx?.ui?.notify?.(`club-live: live model is now ${next.slug}`);
				}
			} while (refreshPending);
		} catch (err) {
			// A throwing host call (register/setModel) must not escape as an
			// unhandled rejection from `void tick()`; state stays last-known-good.
			boundCtx?.ui?.notify?.(
				`club-live: refresh failed (${err instanceof Error ? err.message : String(err)})`,
				"warning",
			);
		} finally {
			refreshInFlight = false;
		}
	}

	// fs.watch on the rendered config's directory. Re-armed whenever the
	// settings move it to a different directory (a re-run pointing at another
	// checkout or mount); same-directory swaps keep the existing subscription.
	function installWatcher(): void {
		const dir = dirname(settings.renderedCfg);
		if (watchedDir === dir) return;
		try {
			let debounce: NodeJS.Timeout | undefined;
			const w = watch(dir, (_event2, filename) => {
				if (filename && !settings.renderedCfg.endsWith(filename)) return;
				clearTimeout(debounce);
				debounce = setTimeout(() => void tick(), DEBOUNCE_MS);
			});
			watcher?.close();
			watcher = w;
			watchedDir = dir;
		} catch {
			// watcher unavailable (directory missing) — the poll still covers it
		}
	}

	pi.on("session_start", async (_event: unknown, ctx: CtxLike) => {
		boundCtx = ctx;
		ctx.setInterval?.(() => void tick(), POLL_MS);
		installWatcher();
		// Stale-install check (#1951): the settings were generated from a
		// different scripts/ state than the checkout carries now. Say so once per
		// drift, with the fix, instead of silently running old ladders; a clean
		// check clears the memo, so a NEW drift warns again without restarting omp.
		const stale = staleness(settings);
		if (!stale) warnedStale = "";
		else if (stale !== warnedStale) {
			warnedStale = stale;
			boundCtx?.ui?.notify?.(`club-live: ${stale}`, "warning");
		}
		// Adopt the live slug shortly after start, once discovery has settled.
		setTimeout(() => void tick(true), 2_000);
	});

	pi.registerCommand("club-live", {
		description: "Re-check the live club-3090 model and re-apply the alias",
		handler: async (_args: string, ctx: CtxLike) => {
			boundCtx = ctx;
			// No agentBusy clobber: a manual /club-live during a turn defers
			// the move to agent_end like any other change.
			await tick(true);
			// The same check the session start runs, but shown UNCONDITIONALLY
			// here: /club-live is the explicit "is my install current?" command, so
			// a stale install answers even after the session-start warning has
			// scrolled away. A clean check clears the once-per-drift memo.
			const stale = staleness(settings);
			if (stale) {
				warnedStale = stale;
				ctx.ui?.notify?.(`club-live: ${stale}`, "warning");
			} else warnedStale = "";
			ctx.ui?.notify?.(
				live
					? servingNow
						? `club-live: serving ${live.slug}`
						: `club-live: nothing serving now — the alias still names ${live.slug} (requests fail at the gateway until a scene is back)`
					: "club-live: nothing resolved yet",
				live && servingNow ? "info" : "warning",
			);
		},
	});
}
