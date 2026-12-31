"""The held-out panel registry (B-D3): the committed panels match it, and the near-neighbour rule bites at 4."""
import json
import re

import pytest

from main import heldout_panels as H
from utils.paths import repo_path


def test_registry_verifies_against_the_committed_panels():
    got = H.verify()
    assert got == {"home72": 72, "away": 20, "heldout72": 72, "heldout72_hpfix": 72, "forum72": 72, "p72": 72,
                   "forum216b": 216, "wide72": 72, "nonwide72": 72, "rc72": 72, "rc72b": 72, "smogon32": 32}


def test_held_out_panels_are_exactly_the_registered_held_out_ones():
    """Held out from training: U (`heldout72_hpfix`, `forum72`, `p72`), the retired `heldout72`, the sealed `forum216b`,
    and the wide panel with its matched control (`wide72`, `nonwide72`), which are held out but are NOT part of U."""
    assert set(H.panel_names(held_out_only=True)) == {"heldout72", "heldout72_hpfix", "forum72", "p72", "forum216b",
                                                      "wide72", "nonwide72"}
    # The in-pool panels exist, but nothing is refused for holding them (the pool does).
    assert set(H.panel_names()) - set(H.panel_names(held_out_only=True)) == {"home72", "away"}


def test_registry_names_the_digests_the_x37a_registrations_froze():
    """The registry restates what X37a / TSR registered; it must not silently re-freeze a different set."""
    reg = H.load_registry()["panels"]
    m = "designs/research_state/measurements/x37a_eval_matrix_2026-10-18"
    s1 = json.loads(repo_path(m, "x37a_stage1_registration.json").read_text())
    s2 = json.loads(repo_path(m, "x37a_stage2_registration.json").read_text())
    assert reg["home72"]["content_digest"] == s1["home72"]["content_digest"]
    assert reg["heldout72_hpfix"]["content_digest"] == s1["heldout72_hpfix"]["content_digest"]
    assert reg["forum72"]["content_digest"] == s2["panels"]["forum72"]["content_digest"]
    assert reg["p72"]["content_digest"] == s2["panels"]["p72"]["content_digest"]


def _blocks(text):
    return [b for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]


def _with_k_from(panel_team, other, k):
    """A team holding the first ``k`` mon blocks of ``panel_team`` and the rest from ``other``."""
    a, b = _blocks(panel_team), _blocks(other)
    return "\n\n".join(a[:k] + b[k:6])


def test_near_neighbour_rule_bites_at_four_shared_mon_sets():
    forum = dict(H.panel_team_texts("forum72"))
    p72 = H.panel_team_texts("p72")
    label, team = sorted(forum.items())[0]
    # a P72 team that shares nothing with that forum team, to fill the other slots
    filler = next(t for _, t in p72 if H.nearest(t, ["forum72"])[0][1] == 0)
    exact = H.contamination([("x", team)])
    assert exact and exact[0].panel == "forum72" and exact[0].shared == 6
    four = _with_k_from(team, filler, 4)
    three = _with_k_from(team, filler, 3)
    got4 = [h for h in H.contamination([("four", four)]) if h.panel == "forum72"]
    got3 = [h for h in H.contamination([("three", three)]) if h.panel == "forum72"]
    assert got4 and got4[0].shared >= 4 and got4[0].nearest == label
    assert not got3, "3 shared mon sets is NOT a near neighbour (the radius is >= 4)"


def test_in_pool_panels_are_not_held_out_but_still_match():
    home = H.panel_team_texts("home72")[:3]
    assert H.contamination(list(home)) == []
    assert {h.panel for h in H.hits(list(home))} >= {"home72"}


def test_the_training_pool_is_clean_against_every_held_out_panel():
    from utils.team_loader import TeamLoader

    pool = TeamLoader(str(repo_path("data", "teams"))).get_all_teams()
    assert len(pool) >= 700
    assert H.contamination([(f"pool{i}", t) for i, t in enumerate(pool)]) == []


def test_a_changed_panel_is_refused(monkeypatch):
    reg = json.loads(H.registry_path().read_text())
    reg["panels"]["p72"]["content_digest"] = "0" * 64
    monkeypatch.setattr(H, "load_registry", lambda: reg)
    H.panel_team_texts.cache_clear()
    try:
        with pytest.raises(H.PanelRegistryError, match="content digest"):
            H.panel_team_texts("p72")
    finally:
        H.panel_team_texts.cache_clear()


# ----------------------------------------------- the duplicate-team guard (X37b F-DV-25)

def _team(species: str) -> str:
    return f"{species} @ Leftovers\nAbility: Pressure\nEVs: 252 HP\n- Tackle\n- Protect"


def test_the_frozen_panels_duplicates_are_exactly_the_named_ones():
    """home72's pair is X37b's F-DV-25; `away`'s byte-identical pair was found by this guard. Both are named, no other panel
    has any, so `verify()` (above) passing means the allow list is neither missing nor stale."""
    assert H.duplicate_groups(H.panel_team_texts("home72")) == [("63eda9d8d491d6a4.txt", "dbbfac7bd5.txt")]
    assert H.duplicate_groups(H.panel_team_texts("away")) == [("team_13.gen3ou_team", "team_9.gen3ou_team")]
    for name in ("heldout72", "heldout72_hpfix", "forum72", "p72", "forum216b", "wide72", "nonwide72"):
        assert H.duplicate_groups(H.panel_team_texts(name)) == []
    assert set(H.KNOWN_DUPLICATES) == {"home72", "away"}
    assert all("X37b" in e["reason"] or "F-DV-25" in e["reason"] for e in H.KNOWN_DUPLICATES["home72"])


def test_a_panel_loader_refuses_an_unnamed_duplicate(monkeypatch):
    """The wiring: with home72's allow entry removed the REAL loader raises (fails on revert of the check)."""
    monkeypatch.setattr(H, "KNOWN_DUPLICATES", {})
    H.panel_team_texts.cache_clear()
    try:
        with pytest.raises(H.PanelDuplicateError, match="63eda9d8d491d6a4.txt = dbbfac7bd5.txt"):
            H.panel_team_texts("home72")
    finally:
        H.panel_team_texts.cache_clear()
    assert isinstance(H.PanelDuplicateError("x"), H.PanelRegistryError)     # h2h.panel turns this into PanelRefused


def test_duplicate_groups_see_byte_identical_and_repacked_copies_but_not_distinct_teams():
    a, b = _team("Snorlax"), _team("Skarmory")
    padded = "\n" + a + "\n\n\n"                       # the same paste with Metamon-style padding: same packed team
    items = [("a1", a), ("b", b), ("a2", padded), ("a3", a)]
    assert H.duplicate_groups(items) == [("a1", "a2", "a3")]
    assert H.duplicate_groups([("a", a), ("b", b)]) == []


def test_check_distinct_allows_only_the_exact_named_group_with_a_reason():
    a, b = _team("Snorlax"), _team("Skarmory")
    items = [("a1", a), ("a2", a), ("b", b)]
    ok = {"p": ({"labels": ("a2", "a1"), "reason": "X37b: frozen"},)}
    H.check_distinct("p", items, ok)                                              # label order does not matter
    with pytest.raises(H.PanelDuplicateError, match="a1 = a2"):
        H.check_distinct("p", items, {})
    with pytest.raises(H.PanelDuplicateError, match="a1 = a2 = a3"):             # a third copy is a NEW duplicate
        H.check_distinct("p", items + [("a3", a)], ok)
    with pytest.raises(H.PanelDuplicateError, match="no reason"):
        H.check_distinct("p", items, {"p": ({"labels": ("a1", "a2"), "reason": " "},)})
    with pytest.raises(H.PanelDuplicateError, match="no longer a duplicate"):    # a stale entry cannot outlive its defect
        H.check_distinct("p", [("a1", a), ("b", b)], ok)


# ------------------------------------------------------------- forum216b: X54's sealed confirmation panel (2026-10-20)
F216 = "designs/research_state/measurements/forum216b_x54_2026-10-20"


def test_forum216b_restates_its_draw_manifest():
    """The registry entry is the drawn panel: its digest, count and manifest, and forum72's strata x 3."""
    ent = H.panel_entry("forum216b")
    man = json.loads(repo_path(F216, "forum216b_manifest.json").read_text())
    assert ent["content_digest"] == man["content_digest"] and ent["n"] == man["n"] == 216
    assert ent["held_out_from"] == ["training"] and ent["seed"] == man["seed"] == 5400
    f72 = json.loads(repo_path("designs/research_state/measurements/x37a_eval_matrix_2026-10-18",
                               "forum72_manifest.json").read_text())["strata"]
    strata = {s: sum(1 for t in man["teams"].values() if t["stratum"] == s) for s in ("CORE", "NEAR", "FAR")}
    assert strata == {s: 3 * len(v) for s, v in f72.items()} == {"CORE": 12, "NEAR": 162, "FAR": 42}


def test_forum216b_copies_and_near_copies_no_pool_or_panel_team():
    """No team of the panel shares >= 4 full mon sets with a pool team, another registered panel's team, or another
    team of its own (the registry's near-neighbour radius; the draw rejected each)."""
    from main.anchors.team_overlap import Reference, parse_items, parse_team
    from utils.team_loader import TeamLoader

    items = list(H.panel_team_texts("forum216b"))
    others = [p for p in H.panel_names() if p != "forum216b"]
    assert set(others) >= {"home72", "away", "heldout72", "heldout72_hpfix", "forum72", "p72"}
    assert H.hits(items, others) == []
    pool = TeamLoader(str(repo_path("data", "teams"))).get_all_teams()
    ref = Reference(parse_items([(f"pool{i}", t) for i, t in enumerate(pool)]))
    assert max(ref.max_shared(parse_team(t))[0] for _, t in items) < H.NEAR_NEIGHBOUR_MIN_SHARED
    teams = parse_items(items)
    for j, t in enumerate(teams):
        assert Reference(teams[:j] + teams[j + 1:]).max_shared(t)[0] < H.NEAR_NEIGHBOUR_MIN_SHARED, t


def test_forum216b_is_sealed_and_only_it():
    assert set(H.SEALED) == {"forum216b"} and "X54" in H.SEALED["forum216b"]
    with pytest.raises(H.PanelSealedError, match="SEALED until X54"):
        H.check_unsealed("forum216b")
    for name in H.panel_names():
        if name != "forum216b":
            H.check_unsealed(name)
    # sealed is not unregistered: the exclusion rule still reads its content
    assert len(H.panel_team_texts("forum216b")) == 216 and "forum216b" in H.panel_names(held_out_only=True)


# ------------------------------------------------- the label-path guard (every eval panel is level 100)
def test_every_unsealed_panel_is_label_encodable_and_the_sealed_ones_known_defect_is_pinned():
    """The env's L100 spread labels fault on any other level (D1 s3501). Every panel the meters play (home72, away,
    heldout72, heldout72_hpfix, forum72, p72) passes the guard through its directory reader; the SEALED forum216b holds
    exactly one team the label path cannot encode (`sfv2_0810`, Level 99, left in at carving), which unsealing (X54)
    must resolve: deleting its SEALED entry turns the guard on for it (the next test)."""
    from utils.team_corpora import label_path_defects
    for name in H.panel_names():
        bad = {label: label_path_defects(t) for label, t in H.panel_team_texts(name) if label_path_defects(t)}
        if name in H.SEALED:
            assert bad == {"sfv2_0810.txt": ["Level: 99"]}, bad
        else:
            assert bad == {}, (name, bad)


def test_a_panel_read_is_guarded_unless_the_panel_is_sealed(monkeypatch):
    """Fails on revert of ``label_guard=name not in SEALED``: with forum216b unsealed its read refuses on `sfv2_0810`."""
    from utils.team_corpora import CorpusError
    monkeypatch.setattr(H, "SEALED", {})
    H.panel_team_texts.cache_clear()
    try:
        with pytest.raises(CorpusError, match=r"sfv2_0810\.txt.*Level: 99"):
            H.panel_team_texts("forum216b")
        assert len(H.panel_team_texts("p72")) == 72
    finally:
        H.panel_team_texts.cache_clear()


# ------------------------------------- wide72 and its matched control nonwide72 (2026-12-25, the wider-game plan)
WIDE_REL = "designs/research_state/measurements/wide_panel_2026-12-25"
WIDE_PANELS = ("wide72", "nonwide72")


def _wide_manifest(name):
    return json.loads(repo_path(WIDE_REL, f"{name}_manifest.json").read_text())


def test_the_wide_panels_restate_their_draw_manifests():
    """Each registry entry is the drawn panel (digest, count, seed, manifest), both come from ONE walk of one source
    with one seed, and the pool the wide rule was evaluated against is still this checkout's pool."""
    from main import wide_teams as W

    mans = {n: _wide_manifest(n) for n in WIDE_PANELS}
    for name, man in mans.items():
        ent = H.panel_entry(name)
        assert ent["content_digest"] == man["content_digest"] and ent["n"] == man["n"] == len(man["teams"]) == 72
        assert ent["held_out_from"] == ["training"] and ent["seed"] == man["seed"] == 20261225
        assert "NOT part of U" in ent["role"] and ent["role"] == man["role"]
        assert man["name"] == name and man["quota"] == {"a": 24, "b": 24, "c": 24, "nonwide": 72}
        assert man["wide_rule"]["rare_state_moves"] == list(W.RARE_STATE_MOVES)
        assert man["wide_rule"]["pool"] == W.pool_sets().ident(), \
            "the pool changed since the draw: the panels' kinds were evaluated against the pool the manifest names"
    a, b = mans["wide72"], mans["nonwide72"]
    for key in ("seed", "order", "source", "hp_repair", "wide_rule", "exclusions", "supply", "candidates_examined",
                "fates_by_class"):
        assert a[key] == b[key], key
    assert a["by_kind"] == {"a": 24, "b": 24, "c": 24} and b["by_kind"] == {"nonwide": 72}
    assert not set(a["teams"]) & set(b["teams"])


def test_every_wide72_team_is_wide_by_the_module_and_no_nonwide72_team_is():
    """`main.wide_teams.classify` on the committed text gives each wide72 team the kind and the features its manifest
    records (24 of each kind), and calls no nonwide72 team wide."""
    import collections

    from main import wide_teams as W

    man = _wide_manifest("wide72")
    kinds = collections.Counter()
    for label, text in H.panel_team_texts("wide72"):
        w, rec = W.classify(text), man["teams"][label[:-len(".txt")]]
        assert w.is_wide and w.kind == rec["kind"] and w.features() == rec["wide_features"], label
        assert any(rec["wide_features"].values())
        kinds[w.kind] += 1
    assert dict(kinds) == {"a": 24, "b": 24, "c": 24}
    control = _wide_manifest("nonwide72")
    for label, text in H.panel_team_texts("nonwide72"):
        rec = control["teams"][label[:-len(".txt")]]
        assert not W.classify(text).is_wide and rec["kind"] is None and not any(rec["wide_features"].values()), label


def test_the_wide_panels_copy_and_near_copy_no_pool_panel_or_corpus_team():
    """What the draw rule promised, re-measured on the committed files: radius 4 against the pool, every other
    registered and diagnostic panel, every corpus and each other; radius 3 against `n1_proc_v1`, `x62_recomb_v1` and
    `n1p72` (their builders' radius); at most 2 pool mon sets (so `build_x62_recomb`'s in-draw rule cannot fire). The
    local human corpus is checked through the manifest's histogram: counts only."""
    from main.anchors.session import load_team_texts
    from main.anchors.team_overlap import Reference, parse_items
    from utils import team_corpora as TC
    from utils.team_loader import TeamLoader

    items = [it for n in WIDE_PANELS for it in H.panel_team_texts(n)]
    teams = parse_items(items)
    assert len(teams) == 144 and all(len(t.mons) == 6 for t in teams)
    others = [p for p in H.panel_names() + H.diagnostic_panel_names() if p not in WIDE_PANELS]
    assert set(others) == {"home72", "away", "heldout72", "heldout72_hpfix", "forum72", "p72", "forum216b", "rc72",
                           "rc72b", "smogon32"}
    assert H.hits(items, others) == []
    pool = parse_items([(f"pool{i}", t) for i, t in enumerate(TeamLoader(str(repo_path("data", "teams"))).get_all_teams())])
    pool_ref, pool_sets = Reference(pool), {m.key for t in pool for m in t.mons}
    assert max(pool_ref.max_shared(t)[0] for t in teams) < H.NEAR_NEIGHBOUR_MIN_SHARED
    assert max(sum(1 for m in t.mons if m.key in pool_sets) for t in teams) <= 2
    for name, tier, radius in (("w_forum_v1", "ABC", 4), ("d3_setmut_v1", "ALL", 4), ("x63_union_v1", "ALL", 4),
                               ("n1_proc_v1", "ALL", 3), ("x62_recomb_v1", "ALL", 3)):
        c = TC.load_corpus(name, tier)
        ref = Reference(parse_items(zip(c.ids, c.texts)))
        assert max(ref.max_shared(t)[0] for t in teams) < radius, name
    n1p72 = Reference(parse_items(load_team_texts(repo_path(
        "designs/research_state/measurements/x61_n1_breadth_2026-10-25/teams_n1p72"))))
    assert max(n1p72.max_shared(t)[0] for t in teams) < 3
    for j, t in enumerate(teams):
        assert Reference(teams[:j] + teams[j + 1:]).max_shared(t)[0] < H.NEAR_NEIGHBOUR_MIN_SHARED, t.label
    for name in WIDE_PANELS:
        hist = _wide_manifest(name)["overlap"]["corpus:hr_spec_v1.r3"]
        assert sum(hist.values()) == 72 and all(hist[str(k)] == 0 for k in (3, 4, 5, 6)), name


def test_the_draw_log_accounts_for_both_wide_panels():
    log = [json.loads(ln) for ln in repo_path(WIDE_REL, "draw_log.jsonl").read_text().splitlines()]
    assert [r["i"] for r in log] == list(range(len(log))) == list(range(_wide_manifest("wide72")["candidates_examined"]))
    for name in WIDE_PANELS:
        got = sorted(r["file"].rsplit(".", 1)[0] + ".txt" for r in log if r["fate"] == f"accepted:{name}")
        assert got == sorted(label for label, _ in H.panel_team_texts(name)), name
    assert all(r["fate"].split(":")[0] in ("accepted", "rejected", "skipped") for r in log)
    assert log[-1]["fate"].startswith("accepted"), "the walk stops at the candidate that fills the last open class"


def test_neither_wide_panel_is_part_of_u_or_sealed_or_duplicated():
    """Held out, playable by name, and outside every hard-coded list of the unfamiliar panels. Each has a Kakuna cell
    (the Stage A reads play it), in ``MATCHED_CELLS``: a table of its own, so no list of U gains a panel."""
    from main.b1 import cross as X
    from main.offpool_belief import OFFPOOL_PANELS
    from main.x35 import kakuna as KA

    for name in WIDE_PANELS:
        assert name in H.panel_names(held_out_only=True) and name not in H.SEALED and name not in H.KNOWN_DUPLICATES
        H.check_unsealed(name)
        assert name not in KA.UNFAMILIAR and name not in KA.DIAGNOSTIC_CELLS and name not in OFFPOOL_PANELS
        assert name in KA.MATCHED_CELLS and KA.PANEL_CELLS[name] is KA.MATCHED_CELLS[name]
        assert name not in X.PANELS and name not in X.VIEWS["U"]
