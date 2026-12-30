"""c3 and QEngine's steering vectors: the launch card, the download card, the [V] screen.

What must hold: a vector is never fetched or turned on unasked; [v] on the launch card
changes only that launch, as ``STEERING=…`` in front of the serve command; [V] and the
screen save the setting ``switch.sh`` reads, and show one it saved; a slug without a
vector shows nothing.

The tool (``scripts/lib/steering.py``) and the resolver are the real ones, on a fixture
checkout, a per-test settings store and vectors folder, and a catalogue whose Qwen4
vector is a tiny generated file. The download is replaced; docker is a FakeRunner.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
from pathlib import Path

import pytest
from textual.widgets import DataTable, Static

from club3090_cockpit import steering_store as store
from .test_app_headless import _settle, fake_responses, make_app, ok

REPO = Path(__file__).resolve().parents[3]
Q4 = "qengine/qwen4-35b-a3b-single"
FN = "qengine/qwen38-flash-next-dual"
VLL = "vllm/qwen38-27b-dual-fast"
VEC = "qwen4-35b-a3b-refusal"
COMPOSE = {Q4: "models/qwen4-35b-a3b/qengine/compose/single/qengine-int4-denseint8/mtp.yml",
           FN: "models/qwen3.8-flash-next/qengine/compose/dual/qengine-int4/mtp.yml",
           VLL: "models/qwen3.8-27b/vllm/compose/dual/autoround-int4/mtp.yml"}


def _vector(hidden: int, layers: int) -> bytes:
    def s(x: str) -> bytes:
        return struct.pack("<Q", len(x)) + x.encode()
    kv = (s("general.architecture") + struct.pack("<I", 8) + s("controlvector")
          + s("controlvector.layer_count") + struct.pack("<II", 4, layers))
    ti = b"".join(s(f"direction.{i}") + struct.pack("<IQIQ", 1, hidden, 0, (i - 1) * hidden * 4)
                  for i in range(1, layers + 1))
    head = b"GGUF" + struct.pack("<IQQ", 3, layers, 2) + kv + ti
    return head + b"\0" * (-len(head) % 32) + struct.pack("<f", 1.0) * (hidden * layers)


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    for k in list(os.environ):
        if k == "STEERING" or k == "MODEL_DIR" or k.startswith("QE_"):
            monkeypatch.delenv(k, raising=False)
    r = tmp_path / "root"
    r.mkdir()
    for d in ("scripts", "models", "tools"):
        (r / d).symlink_to(REPO / d)
    (r / ".env").write_text("", encoding="utf-8")
    monkeypatch.setenv("QE_VECTORS_DIR", str(tmp_path / "vectors"))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "weights"))
    return r


@pytest.fixture
def tool(root, monkeypatch):
    """The real tool; its Qwen4 vector is a tiny file, and `tool.fetched` counts downloads."""
    st = store.tool()
    cat = copy.deepcopy(st.catalogue())
    v = cat["vectors"][VEC]
    raw = _vector(cat["models"]["qwen4-35b-a3b"]["hidden_size"], 39)
    v.pop("layer_count", None)
    sha = hashlib.sha256(raw).hexdigest()
    v["source"].update(size=len(raw), sha256=sha)
    v["ready_sha256"] = sha
    fetched: list[str] = []

    def download(src):
        fetched.append(src["repo"])
        return raw
    monkeypatch.setattr(st, "catalogue", lambda path=None: cat)
    monkeypatch.setattr(st, "_download", download)
    monkeypatch.setattr(st, "fetched", fetched, raising=False)
    return st


def _stored() -> dict:
    p = Path(os.environ["CLUB3090_CONFIG_DIR"]) / "slugs.json"
    return json.loads(p.read_text(encoding="utf-8"))["slugs"] if p.exists() else {}


def _files() -> list[str]:
    d = Path(os.environ["QE_VECTORS_DIR"])
    return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


def _registry(*slugs: str) -> str:
    rows = [{"slug": s, "switch_engine": s.split("/")[0], "launch_engine": s.split("/")[0],
             "compose_dir": COMPOSE[s].split("/compose/")[0] + "/compose",
             "file": COMPOSE[s].split("/compose/")[1], "port": 8232, "model": COMPOSE[s].split("/")[1],
             "engine": {"vllm": "vllm-stable"}.get(s.split("/")[0], "qengine"), "kvcalc_key": "SKIP",
             "container": "c", "compose_path": COMPOSE[s], "status": "production", "ctx_label": "262K",
             "configured_ctx": 262144, "status_note": "", "source": "curated"} for s in slugs]
    return json.dumps({"defaults": [], "profiles": {}, "variants": rows})


def _app(root, *slugs, docker: dict | None = None):
    responses = {k: ok(v) for k, v in (docker or {}).items()}
    responses.update(fake_responses(**{"registry-emit.sh --json": ok(_registry(*slugs))}))
    return make_app(repo_root=root, responses=responses)


def _selected(app):
    from club3090_cockpit.app import CatalogPane
    return app.query_one("#catalog-pane", CatalogPane).selected_entry()


async def _card(pilot, mode: str = "start"):
    """The ⏎ card of the selected slug, with a plan that records what it would run."""
    from club3090_cockpit.app import ConfirmActionScreen, ServeContext
    from club3090_cockpit.data import ActionPlan

    await _settle(pilot)
    app, sent = pilot.app, []
    entry = _selected(app)
    plan = ActionPlan(kind="serve", cmd=["bash", "scripts/switch.sh", entry.slug], description="serve")
    card = ConfirmActionScreen(plan, on_confirm=sent.append, serve_ctx=ServeContext(mode=mode, entry=entry),
                               repo_root=app._data.repo_root)
    await app.push_screen(card)
    await _settle(pilot)
    return card, sent


def _body(card) -> str:
    return str(card.query_one("#confirm-body", Static).render())


# ── the launch card ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_v_changes_one_launch_and_saves_nothing(root, tool):
    app, _, _ = _app(root, Q4)
    async with app.run_test(size=(140, 50)) as pilot:
        card, sent = await _card(pilot)
        assert "steering off · [v] on" in _body(card)
        assert card.check_action("save_steering", ()) is False       # nothing to save yet
        await pilot.press("v")
        text = _body(card)
        assert "steering ON, this launch only" in text and VEC in text
        assert "the model refuses far less" in text
        assert "the launch downloads it first" in text
        card._commit(force=False)
        await _settle(pilot)
    assert sent[0].cmd == ["env", f"STEERING={VEC}", "bash", "scripts/switch.sh", Q4]
    assert _stored() == {} and tool.fetched == [] and _files() == []


@pytest.mark.asyncio
async def test_an_untouched_card_adds_nothing_to_the_command(root, tool):
    app, _, _ = _app(root, Q4)
    async with app.run_test(size=(140, 50)) as pilot:
        card, sent = await _card(pilot)
        await pilot.press("v", "v")                                  # on, then only when asked
        assert "steering only when asked, this launch only" in _body(card)
        assert "ending in -steered" in _body(card)
        await pilot.press("v")                                       # and back to the saved "off"
        assert "steering off · [v] on" in _body(card)
        card._commit(force=False)
        await _settle(pilot)
    assert sent[0].cmd == ["bash", "scripts/switch.sh", Q4]


@pytest.mark.asyncio
async def test_V_saves_what_switch_sh_reads_and_a_saved_value_shows(root, tool):
    app, _, _ = _app(root, Q4)
    async with app.run_test(size=(140, 50)) as pilot:
        card, sent = await _card(pilot)
        await pilot.press("v")
        await pilot.press("V")
        await _settle(pilot)
        assert _stored() == {Q4: {"STEERING": VEC}}
        assert "steering ON, saved for this slug" in _body(card)
        assert card.check_action("save_steering", ()) is False
        await pilot.press("v", "v")                                  # past "only when asked": off, for one launch
        assert "steering off, this launch only" in _body(card)
        card._commit(force=False)
        await _settle(pilot)
    assert sent[0].cmd[:2] == ["env", "STEERING=off"]
    assert _stored() == {Q4: {"STEERING": VEC}}                      # the saved value stays


@pytest.mark.asyncio
async def test_a_value_saved_by_switch_sh_shows_on_the_card(root, tool):
    from scripts.lib import launch_settings as ls
    assert not ls.save_values(Q4, {"STEERING": f"{VEC}:on-request"}, root).problems
    app, _, _ = _app(root, Q4)
    async with app.run_test(size=(140, 50)) as pilot:
        card, sent = await _card(pilot)
        assert "steering only when asked, saved for this slug" in _body(card)
        card._commit(force=False)
        await _settle(pilot)
    assert sent[0].cmd == ["bash", "scripts/switch.sh", Q4]


@pytest.mark.asyncio
async def test_a_saved_vector_that_is_gone_is_said_on_the_card(root, tool):
    d = Path(os.environ["CLUB3090_CONFIG_DIR"])
    d.mkdir(parents=True, exist_ok=True)
    (d / "slugs.json").write_text(json.dumps({"version": 1, "slugs": {Q4: {"STEERING": "my-own"}}}), encoding="utf-8")
    app, _, _ = _app(root, Q4)
    async with app.run_test(size=(160, 50)) as pilot:
        card, _ = await _card(pilot)
        assert "there is no vector 'my-own'" in " ".join(_body(card).split())


@pytest.mark.asyncio
async def test_a_slug_without_a_vector_has_no_steering_line_or_key(root, tool):
    app, _, _ = _app(root, VLL)
    async with app.run_test(size=(140, 50)) as pilot:
        card, _ = await _card(pilot)
        assert "steering" not in _body(card)
        for a in ("cycle_steering", "add_steering", "save_steering"):
            assert card.check_action(a, ()) is False


# ── the download card ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_download_card_offers_the_vector_unticked(root, tool, monkeypatch):
    app, _, _ = _app(root, Q4)
    asked = []
    async with app.run_test(size=(140, 50)) as pilot:
        monkeypatch.setattr(app, "start_download", lambda e, *, steering="": asked.append((e.slug, steering)))
        for ticks, want in ((0, ""), (1, VEC), (2, "")):
            card, _ = await _card(pilot, "download")
            card._serve_ctx.entry.weights = _meta()
            for _ in range(ticks):
                await pilot.press("v")
            card._render_serve_card()
            text = _body(card)
            assert ("steering [x]" if want else "steering [ ]") in text and "it stays off until you turn it on" in " ".join(text.split())
            card.action_download()
            await _settle(pilot)
            assert asked[-1] == (Q4, want)
    assert tool.fetched == []


def _meta():
    from types import SimpleNamespace
    return SimpleNamespace(hf_repo="a/b", size_gb=42.0, subdir="x", verify_glob="", files=None)


@pytest.mark.asyncio
async def test_a_finished_download_offers_the_vector_only_while_it_is_missing(root, tool):
    app, _, _ = _app(root, Q4, FN)
    async with app.run_test(size=(140, 50)) as pilot:
        await _settle(pilot)
        from types import SimpleNamespace as NS
        assert await app._steering_offer(NS(slug=Q4, engine="qengine")) is True
        assert await app._steering_offer(NS(slug=FN, engine="qengine")) is False     # included in QEngine
        assert await app._steering_offer(NS(slug=VLL, engine="vllm-stable")) is False
        app.fetch_steering(VEC, slug=Q4)
        await _settle(pilot)
        assert _files() == [f"{VEC}.gguf", f"{VEC}.json"] and _stored() == {}        # fetched, not turned on
        assert await app._steering_offer(NS(slug=Q4, engine="qengine")) is False


# ── the [V] screen ───────────────────────────────────────────────────────────


async def _open(pilot):
    from club3090_cockpit.app import SteeringScreen

    await _settle(pilot)
    await pilot.press("V")
    await _settle(pilot)
    await _settle(pilot)
    assert isinstance(pilot.app.screen, SteeringScreen)
    return pilot.app.screen


def _rows(screen) -> dict[str, list[str]]:
    t = screen.query_one("#st-table", DataTable)
    return {str(t.get_row_at(i)[0]).split(" ")[0]: [str(c) for c in t.get_row_at(i)][1:] for i in range(t.row_count)}


def _text(screen, wid: str) -> str:
    return " ".join(str(screen.query_one(wid, Static).render()).split())


@pytest.mark.asyncio
async def test_the_screen_downloads_uses_turns_off_and_removes(root, tool):
    app, _, _ = _app(root, Q4)
    async with app.run_test(size=(140, 50)) as pilot:
        s = await _open(pilot)
        assert _rows(s)[VEC][1:] == ["not downloaded", "—", "—"]
        assert "Next launch: off" in _text(s, "#st-now") and "isn't running" in _text(s, "#st-now")
        await pilot.press("d")
        await _settle(pilot)
        assert _rows(s)[VEC][1:] == ["downloaded", "—", "—"] and _stored() == {}
        assert s.check_action("download", ()) is False
        await pilot.press("enter")
        await _settle(pilot)
        assert _rows(s)[VEC][1:] == ["downloaded", "ON", "—"] and _stored() == {Q4: {"STEERING": VEC}}
        await pilot.press("a")
        await _settle(pilot)
        assert _rows(s)[VEC][1:] == ["downloaded", "only when asked", "—"]
        assert _stored() == {Q4: {"STEERING": f"{VEC}:on-request"}} and "ending in -steered" in _text(s, "#st-now")
        await pilot.press("x")
        await _settle(pilot)
        assert _files() == [] and f"still turned on for {Q4}" in _text(s, "#st-status")
        await pilot.press("o")
        await _settle(pilot)
        assert _rows(s)[VEC][1:] == ["not downloaded", "—", "—"] and _stored() == {Q4: {"STEERING": "off"}}
        await pilot.press("escape")
        await _settle(pilot)
        assert app.screen is not s


@pytest.mark.asyncio
async def test_using_a_missing_vector_fetches_it_and_a_failure_is_said(root, tool, monkeypatch):
    app, _, _ = _app(root, Q4)
    async with app.run_test(size=(140, 50)) as pilot:
        s = await _open(pilot)
        good = tool._download

        def broken(src):
            raise tool.SteeringError("could not download it: no network")
        monkeypatch.setattr(tool, "_download", broken)
        await pilot.press("enter")
        await _settle(pilot)
        text = _text(s, "#st-status")
        assert "no network" in text and "tries the download again" in text and _files() == []
        monkeypatch.setattr(tool, "_download", good)
        await pilot.press("enter")
        await _settle(pilot)
        assert _files() == [f"{VEC}.gguf", f"{VEC}.json"]


@pytest.mark.asyncio
async def test_your_own_file_is_listed_and_never_removed(root, tool):
    d = Path(os.environ["QE_VECTORS_DIR"])
    d.mkdir(parents=True)
    cat = tool.catalogue()
    raw = _vector(cat["models"]["qwen4-35b-a3b"]["hidden_size"], 39)
    side = {**tool._finished_sidecar(VEC, cat["vectors"][VEC], cat), "name": "mine", "vector_file": "mine.gguf"}
    side.pop("club3090")                                             # what marks a file as ours
    (d / "mine.gguf").write_bytes(raw)
    (d / "mine.json").write_text(json.dumps(side), encoding="utf-8")
    (d / "broken.gguf").write_bytes(b"not a gguf")
    app, _, _ = _app(root, Q4)
    async with app.run_test(size=(140, 50)) as pilot:
        s = await _open(pilot)
        rows = _rows(s)
        assert rows["mine"][1] == "yours" and "broken" in rows
        t = s.query_one("#st-table", DataTable)
        for i, name in enumerate(r.name for r in s._view.rows):
            t.move_cursor(row=i)
            await pilot.pause()
            if name in ("mine", "broken"):
                assert s.check_action("remove", ()) is False
                assert s.check_action("use", ()) is (name == "mine")
        s.app.remove_steering(s, Q4, "mine")                         # and the tool refuses it too
        await _settle(pilot)
        assert "your own file" in _text(s, "#st-status")
    assert _files() == ["broken.gguf", "mine.gguf", "mine.json"]


@pytest.mark.asyncio
async def test_running_now_comes_from_the_server(root, tool, monkeypatch):
    asked = []
    monkeypatch.setattr(tool, "served_state", lambda url: asked.append(url) or (VEC, [VEC]))
    app, _, _ = _app(root, Q4, docker={
        "com.docker.compose.project.config_files": f"c\t/x/{COMPOSE[Q4]}\t{Q4}\n",
        "docker port": "8080/tcp -> 0.0.0.0:8333\n"})
    async with app.run_test(size=(140, 50)) as pilot:
        s = await _open(pilot)
        assert asked == ["http://localhost:8333"]
        assert _rows(s)[VEC][2:] == ["—", "ON"]                       # running with it, next launch without
        assert f"Running now: ON with {VEC}" in _text(s, "#st-now") and "Next launch: off" in _text(s, "#st-now")


@pytest.mark.asyncio
async def test_flash_next_shows_the_included_vector_and_other_engines_open_nothing(root, tool):
    app, _, _ = _app(root, FN)
    async with app.run_test(size=(140, 50)) as pilot:
        s = await _open(pilot)
        assert _rows(s)["refusal_projection"][1] == "included in QEngine"
        assert s.check_action("remove", ()) is False and s.check_action("download", ()) is False
    app, _, _ = _app(root, VLL)
    async with app.run_test(size=(140, 50)) as pilot:
        await _settle(pilot)
        depth = len(app.screen_stack)
        await pilot.press("V")
        await _settle(pilot)
        assert len(app.screen_stack) == depth
    assert tool.fetched == []
