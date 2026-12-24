"""``main.deals``: no registration plays a deal another registration holds unless one of the two says so
(``designs/tools/deals.md``).

The first test is THE GATE: it reads the committed tree, so a registration commit that shares a deal undeclared
cannot ship. The next three hold the two December cases on the committed manifests themselves (AVG's finals
replayed G1's 63 cells; H1 OPP-T's control would have replayed G3's on schedule seed 0) and the pending
registrations' standing. The rest build miniature trees."""
from __future__ import annotations

import copy
import dataclasses
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

from main import deals as D
from main.reads import runner as RUN
from main.reads import spec as RS
from main.reads.spec_test import base as spec_base
from main.reads.speccheck import check_spec
from main.refcal import cross as XC
from main.refcal import spec as SP
from utils.paths import repo_path

M = D.MEASUREMENTS
G1 = f"{M}/g1_refcal_2026-12-19/files.json"
G3 = f"{M}/g3_sixes_2026-12-20/files.json"
AVG = f"{M}/avg_2026-12-22/files.json"
#: registered, not yet read when the check landed (2026-12-24): never grandfathered, so the rule holds them
PENDING = (f"{M}/h1_opp_t_2026-12-21/read_spec_kakuna.json", f"{M}/h1_opp_t_2026-12-21/files.json",
           f"{M}/h1_opp_t_2026-12-21/files_half.json", f"{M}/cool_2026-12-22/read_spec_kakuna.json",
           f"{M}/cool_2026-12-22/files.json")
#: the entries of the legacy list the day it was written; it only ever shrinks
LEGACY_AT_CUTOFF = 48


# ------------------------------------------------------------------------------------------------ the committed tree
def test_the_committed_tree_shares_no_undeclared_deal():
    """THE GATE. Every committed read spec and cross manifest: a pair that shares a deal is declared by one of the
    two (``deal_reuse.json``) or both predate the check; every declaration and legacy entry is exact."""
    s = D.survey()
    assert [p.text for p in s.problems] == []
    assert not [r for r in s.reuse if r.status == "UNDECLARED"]
    assert len(s.claims) >= 62 and {c.family for c in s.claims.values()} == {D.ANCHOR, D.CROSS}
    assert {s.claims[repo_rel].name for repo_rel in s.claims if s.claims[repo_rel].family == D.CROSS} \
        == set(SP.REGISTRATIONS)                                   # every registration's manifest is a claim


def test_the_legacy_list_is_closed_and_holds_no_claim_that_shares_nothing():
    doc = json.loads(repo_path(D.LEGACY).read_text())
    s = D.survey()
    assert doc["schema"] == D.LEGACY_SCHEMA and set(doc) == {"schema", "note", "claims"}
    assert set(doc["claims"]) == set(s.legacy) and len(s.legacy) <= LEGACY_AT_CUTOFF
    sharing = {x for r in s.reuse if r.status == "legacy" for x in (r.a, r.b)}
    assert set(s.legacy) == sharing                # an entry that grandfathers nothing is removed, never kept


def test_the_pending_registrations_are_held_by_the_rule_not_grandfathered():
    s = D.survey()
    for path in PENDING:
        st = s.standing(path)
        assert st["legacy"] is False and st["problems"] == [] and st["deals"] > 0, path
        assert all(x["status"] == "declared" for x in st["shared"]), path


def test_avgs_finals_replaying_g1s_cells_is_refused_when_not_grandfathered(monkeypatch):
    """AVG (``avg_2026-12-22/PREREG.md`` §10): its three finals are rows of G1's manifest, on the same references,
    panels and schedule seed 0, so 63 of its 126 cells REPLAYED G1's while §1 called them fresh. The committed
    manifests, with AVG held to the rule: refused, naming the cells and the rows; on another seed: fresh."""
    listed = json.loads(repo_path(D.LEGACY).read_text())["claims"]
    assert AVG in listed and G1 in listed          # today the pair is legacy (played before the check)
    held = {k: v for k, v in listed.items() if k != AVG}
    s = D.survey(legacy=held)
    (r,) = [r for r in s.reuse if {r.a, r.b} == {AVG, G1}]
    assert (r.deals, r.status) == (63, "UNDECLARED")
    assert r.what == ("schedule seed 0: forum72 21 cells, heldout72_hpfix 21 cells, p72 21 cells; rows fin_s7371, "
                      "fin_s7372, fin_s7373")
    (text,) = s.problems_of(AVG)
    assert text.startswith(f"UNDECLARED REUSE: {AVG} and {G1} share 63 deals")
    assert f"{M}/avg_2026-12-22/{D.SIDECAR}" in text and '"deals": 63' in text and '"claim": "files.json"' in text
    moved = dict(SP.REGISTRATIONS, avg3=dataclasses.replace(SP.REGISTRATIONS["avg3"], schedule_seed=3))
    s = D.survey(legacy=held, registrations=moved)
    assert s.problems_of(AVG) == [] and s.standing(AVG)["fresh"] is True
    # the cross's plan refuses it before a file is hashed or a game played (exit 3 through the driver)
    monkeypatch.setattr(D, "LEGACY", "designs/research_state/no_such_legacy_list.json")
    with pytest.raises(SP.SpecError, match=r"registration avg3: UNDECLARED REUSE: .*share 63 deals"):
        XC.plan("forum72", registration="avg3")
    with pytest.raises(XC.CrossRefused) as exc:
        XC._plan("forum72", None, "avg3")
    assert exc.value.code == XC.EXIT_REFUSED


def test_h1s_control_on_g3s_schedule_seed_is_refused_and_on_its_registered_seed_is_fresh():
    """H1 OPP-T's Amendment 2: its control rows are G3's, so on schedule seed 0 (as first registered) every control
    cell would have replayed G3's. On the registered seed 1 it shares nothing."""
    h1 = f"{M}/h1_opp_t_2026-12-21/files.json"
    assert SP.REGISTRATIONS["h1_opp_t"].schedule_seed == 1 and D.survey().standing(h1)["fresh"] is True
    as_first = dict(SP.REGISTRATIONS, h1_opp_t=dataclasses.replace(SP.REGISTRATIONS["h1_opp_t"], schedule_seed=0))
    s = D.survey(registrations=as_first)
    (r,) = [r for r in s.reuse if {r.a, r.b} == {G3, h1}]
    assert (r.deals, r.status) == (84, "UNDECLARED")               # 3 control rows x 7 references x 4 legs
    assert "pool 21 cells" in r.what and "rows ctl_s7381, ctl_s7382, ctl_s7383" in r.what
    assert len(s.problems_of(h1)) == 1 and s.problems_of(G3) == s.problems_of(h1)


def test_the_deals_of_every_committed_spec_are_the_ones_main_reads_plans():
    """The scan reads raw JSON; ``main.reads.spec`` is the parser a read is planned with. They name the same games."""
    from main.x35.kakuna import UNIT_GAMES

    s = D.survey()
    specs = [c for c in s.claims.values() if c.family == D.ANCHOR]
    assert len(specs) >= 55
    for c in specs:
        sp = RS.load(repo_path(c.path), rule_params=False, allow_pending=True)
        want = {(ts, seed, g) for a in sp.anchor.values() if set(a.models) - set(RS.imported(a))
                for ts in a.teamsets for seed in a.unit_seeds for g in range(UNIT_GAMES)
                if not a.per_game or a.planned(seed, g)}
        assert c.deals == want and c.sha256 == sp.sha256 and c.name == sp.read, c.path


# ---------------------------------------------------------------------------------------------- a miniature tree
def _spec(seeds: Any = "0-6", teamsets=("forum72",), **group: Any) -> Dict[str, Any]:
    d = copy.deepcopy(spec_base())
    del d["s"]
    d["anchor"]["u"].update(unit_seeds=seeds, teamsets=list(teamsets), **group)
    return d


def _put(root: Path, read: str, doc: Dict[str, Any], name: str = "read_spec.json") -> str:
    rel = f"{M}/{read}/{name}"
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(json.dumps(doc))
    return rel


def _declare(root: Path, claim: str, of: str, deals: Any, why: Any = "PREREG §4: paired with the control's deals",
             **extra: Any) -> None:
    f = (root / claim).parent / D.SIDECAR
    doc = json.loads(f.read_text()) if f.exists() else {"schema": D.REUSE_SCHEMA, "reuse": []}
    doc["reuse"].append({"claim": Path(claim).name, "of": of, "deals": deals, "why": why, **extra})
    f.write_text(json.dumps(doc))


def _survey(root: Path, legacy: Optional[Dict[str, str]] = None) -> D.Survey:
    return D.survey(root, registrations={}, legacy=legacy)


def test_two_specs_on_the_same_seeds_and_team_set_are_refused_until_one_declares_the_exact_count(tmp_path):
    a = _put(tmp_path, "a_2026-01-01", _spec("900-939"))
    b = _put(tmp_path, "b_2026-01-02", _spec("930-949"))
    s = _survey(tmp_path)
    (r,) = s.reuse
    assert (r.a, r.b, r.deals, r.status) == (a, b, 200, "UNDECLARED")
    assert r.what == "forum72: unit seeds 930-939 (200 games)"
    assert len(s.problems) == 1 and s.problems_of(a) == s.problems_of(b) != []
    assert s.standing(b)["fresh"] is False and s.standing(b)["shared"][0]["with"] == a
    _declare(tmp_path, b, a, 200)
    s = _survey(tmp_path)
    assert s.problems == () and s.reuse[0].status == "declared"
    assert s.standing(a)["shared"] == [{"with": b, "deals": 200, "status": "declared", "what": r.what,
                                        "why": "PREREG §4: paired with the control's deals"}]


@pytest.mark.parametrize("deals, why, extra, word", [
    (199, "x", {}, "declares 199 shared deals, and .* share 200"),
    (True, "x", {}, "deals True is not a positive count"),
    (0, "x", {}, "deals 0 is not a positive count"),
    (200, "  ", {}, "why is empty"),
    (200, "x", {"kind": "paired"}, "exactly the fields claim, of, deals, why"),
])
def test_a_declaration_is_exact_or_it_is_refused(tmp_path, deals, why, extra, word):
    a = _put(tmp_path, "a_2026-01-01", _spec("900-939"))
    b = _put(tmp_path, "b_2026-01-02", _spec("930-949"))
    _declare(tmp_path, b, a, deals, why, **extra)
    texts = [p.text for p in _survey(tmp_path).problems]
    assert any(re.search(word, t) for t in texts), texts


def test_a_declaration_that_shares_nothing_names_no_claim_or_repeats_is_refused(tmp_path):
    a = _put(tmp_path, "a_2026-01-01", _spec("900-939"))
    b = _put(tmp_path, "b_2026-01-02", _spec("940-979"))
    assert _survey(tmp_path).problems == () and _survey(tmp_path).reuse == ()
    _declare(tmp_path, b, a, 800)
    (p,) = _survey(tmp_path).problems
    assert "share no deal: remove the declaration" in p.text and set(p.claims) == {a, b}
    _declare(tmp_path, b, f"{M}/gone_2026-01-01/read_spec.json", 5)
    _declare(tmp_path, b, b, 5)
    _declare(tmp_path, b, a, 800)
    _declare(tmp_path, f"{M}/b_2026-01-02/other.json", a, 5)
    texts = [p.text for p in _survey(tmp_path).problems]
    assert sum("is not another claim of this checkout" in t for t in texts) == 2
    assert sum("are declared twice" in t for t in texts) == 1
    assert sum("is not a claim file of this directory" in t for t in texts) == 1
    ((tmp_path / b).parent / D.SIDECAR).write_text(json.dumps({"schema": "other", "reuse": []}))
    assert any(f"not {{\"schema\": \"{D.REUSE_SCHEMA}\"" in p.text for p in _survey(tmp_path).problems)


def test_what_a_deal_is_the_team_set_the_unit_seed_and_the_game_never_the_opponent_or_the_model(tmp_path):
    a = _put(tmp_path, "a_2026-01-01", _spec("10-19", ("forum72", "p72")))
    assert len(_survey(tmp_path).claims[a].deals) == 2 * 10 * 20
    # another team set on the same seeds: other teams, other deals
    _put(tmp_path, "b_2026-01-02", _spec("10-19", ("home72",)))
    assert _survey(tmp_path).reuse == ()
    # the alias names D1's three panels, forum72 and p72 among them
    c = _put(tmp_path, "c_2026-01-03", _spec("19-20", ("unfamiliar",)))
    assert {(r.a, r.b, r.deals) for r in _survey(tmp_path).reuse} == {(a, c, 40)}
    # another opponent and other models on the same deals share them all the same
    d = _spec("10", ("p72",), opponent="metamon:SmallRLGen9Beta")
    d["models"] = {"other": {"arm": "z", "seed": 1, "ref": {"kind": "final", "run": "models/z", "min_step": 10}}}
    d["anchor"]["u"]["models"] = ["other"]
    e = _put(tmp_path, "e_2026-01-04", d)
    assert (a, e, 20) in {(r.a, r.b, r.deals) for r in _survey(tmp_path).reuse}


def test_a_per_game_group_claims_only_its_games_and_an_imported_group_claims_nothing(tmp_path):
    a = _put(tmp_path, "a_2026-01-01", _spec("5,6", per_game=True, games={"5": [0, 1], "6": [3]}))
    b = _put(tmp_path, "b_2026-01-02", _spec("5,6", per_game=True, games={"5": [2], "6": [4, 5]}))
    c = _put(tmp_path, "c_2026-01-03", _spec("5", per_game=True, games={"5": [1, 2, 19]}))
    s = _survey(tmp_path)
    assert s.claims[a].deals == {("forum72", 5, 0), ("forum72", 5, 1), ("forum72", 6, 3)}
    assert {(r.a, r.b, r.deals) for r in s.reuse} == {(a, c, 1), (b, c, 1)}
    whole = _put(tmp_path, "d_2026-01-04", _spec("5"))                 # a 20-game unit plays every game of the seed
    assert {(r.b, r.deals) for r in _survey(tmp_path).reuse if r.a == a} == {(c, 1), (whole, 2)}
    imp = {"state": "/s", "spec_sha256": "0" * 64, "group": "u", "models": ["ctl", "arm"]}
    e = _put(tmp_path, "e_2026-01-05", _spec("5,6", **{"import": imp}))
    assert _survey(tmp_path).claims[e].deals == frozenset()            # every cell is the earlier state's
    part = _put(tmp_path, "f_2026-01-06", _spec("6", **{"import": dict(imp, models=["ctl"])}))
    assert len(_survey(tmp_path).claims[part].deals) == 20             # `arm` plays seed 6 here


def test_a_spec_whose_groups_cannot_be_read_is_a_problem_never_a_silent_skip(tmp_path):
    a = _put(tmp_path, "a_2026-01-01", _spec("9-3"))
    (tmp_path / M / "a_2026-01-01" / "record.json").write_text(json.dumps({"schema": "gen3_read_record_v1"}))
    s = _survey(tmp_path)
    assert s.claims == {} and len(s.problems) == 1 and "cannot be read (KakunaError" in s.problems_of(a)[0]


def test_two_legacy_claims_pass_and_a_legacy_claim_against_a_new_one_or_changed_does_not(tmp_path):
    a = _put(tmp_path, "a_2026-01-01", _spec("0-6"))
    b = _put(tmp_path, "b_2026-01-02", _spec("0-6"))
    sha = {p: c.sha256 for p, c in _survey(tmp_path).claims.items()}
    s = _survey(tmp_path, legacy=sha)
    assert s.problems == () and [r.status for r in s.reuse] == ["legacy"] and s.standing(a)["legacy"] is True
    assert [r.status for r in _survey(tmp_path, legacy={a: sha[a]}).reuse] == ["UNDECLARED"]
    c = _put(tmp_path, "c_2026-01-03", _spec("6"))                     # a new read on a legacy read's seed
    s = _survey(tmp_path, legacy=sha)
    assert {(r.b, r.status) for r in s.reuse if r.b == c} == {(c, "UNDECLARED")} and len(s.problems_of(c)) == 2
    assert f"{M}/c_2026-01-03/{D.SIDECAR}" in s.problems_of(c)[0]      # the NEW claim is the one told to declare
    (tmp_path / c).unlink()
    _put(tmp_path, "b_2026-01-02", _spec("0-7"))                       # a legacy file that changed is a new claim
    s = _survey(tmp_path, legacy=sha)
    assert any("changed since it was listed" in t for t in s.problems_of(b))
    assert [r.status for r in s.reuse] == ["UNDECLARED"]
    (tmp_path / b).unlink()
    (p,) = _survey(tmp_path, legacy=sha).problems
    assert "is no claim of this checkout: remove the entry" in p.text
    # the list is the checkout's own file when none is passed
    (tmp_path / D.LEGACY).write_text(json.dumps({"schema": D.LEGACY_SCHEMA, "claims": {a: sha[a]}}))
    assert D.survey(tmp_path, registrations={}).legacy == {a}
    (tmp_path / D.LEGACY).write_text(json.dumps({"schema": "other", "claims": {}}))
    assert "not a gen3_deal_claims_legacy_v1 file" in D.survey(tmp_path, registrations={}).problems[0].text


# ------------------------------------------------------------------------------------------------------- the cross
def _manifest(rows: Dict[str, str], refs: Dict[str, str], legs: Optional[Dict[str, list]] = None) -> Dict[str, Any]:
    return {"calibrated": [{"id": i, "sha256": s, **({"legs": legs[i]} if legs and i in legs else {})}
                           for i, s in rows.items()],
            "references": [{"id": i, "sha256": s} for i, s in refs.items()]}


def _reg(name: str, manifest: str, seed: int = 0, legs=SP.LEGS) -> Any:
    return dataclasses.replace(SP.REGISTRATIONS["g3_sixes"], name=name, manifest=manifest, schedule_seed=seed,
                               leg_rows=tuple((leg, 1) for leg in legs) if legs != SP.LEGS else ())


def test_a_cross_cell_is_the_file_pair_the_leg_and_the_schedule_seed(tmp_path):
    x, y, z, r1, r2 = (ch * 64 for ch in "abcde")
    one = _put(tmp_path, "one_2026-01-01", _manifest({"ctl": x, "lev": y}, {"r1": r1, "r2": r2}), "files.json")
    two = _put(tmp_path, "two_2026-01-02", _manifest({"ctl": x, "new": z, "slot": "PENDING"}, {"r1": r1}), "files.json")
    regs = {"one": _reg("one", one), "two": _reg("two", two)}
    s = D.survey(tmp_path, registrations=regs, legacy={})
    assert len(s.claims[one].deals) == 2 * 2 * 4 and len(s.claims[two].deals) == 2 * 1 * 4    # the slot names no cell
    (r,) = s.reuse
    assert (r.deals, r.status) == (4, "UNDECLARED")                    # ctl against r1, on each of the four legs
    assert r.what == "schedule seed 0: forum72 1 cells, heldout72_hpfix 1 cells, p72 1 cells, pool 1 cells; rows ctl"
    # the pair is order-free: a file that is a row here and a reference there meets the same games
    assert D.cross_cells(_manifest({"a": x}, {"b": r1}), ["p72"], 0).keys() \
        == D.cross_cells(_manifest({"b": r1}, {"a": x}), ["p72"], 0).keys()
    # another schedule seed is other games; so is a leg the second registration does not play
    regs["two"] = _reg("two", two, seed=1)
    assert D.survey(tmp_path, registrations=regs, legacy={}).reuse == ()
    regs["two"] = _reg("two", two, legs=("forum72",))
    (r,) = D.survey(tmp_path, registrations=regs, legacy={}).reuse
    assert r.deals == 1
    # a row's own legs win over the registration's
    assert {k[2] for k in D.cross_cells(_manifest({"a": x}, {"b": r1}, {"a": ["p72"]}), SP.LEGS, 0)} == {"p72"}
    # a declaration clears it, from either side
    _declare(tmp_path, two, one, 1, "PREREG §6: the control cell is the banked one, read again")
    assert D.survey(tmp_path, registrations=regs, legacy={}).problems == ()


def test_a_registration_whose_manifest_is_missing_is_a_problem_and_one_outside_the_tree_claims_nothing(tmp_path):
    gone = _reg("gone", f"{M}/gone_2026-01-01/files.json")
    out = tmp_path / "elsewhere.json"
    out.write_text(json.dumps(_manifest({"a": "a" * 64}, {"b": "b" * 64})))
    root = tmp_path / "checkout"
    root.mkdir()
    s = D.survey(root, registrations={"gone": gone, "out": _reg("out", str(out))}, legacy={})
    assert s.claims == {} and [p.claims for p in s.problems] == [()] and "gone" in s.problems[0].text


# ------------------------------------------------------------------------------------------------------- the hooks
def test_check_spec_and_plan_refuse_a_committed_spec_that_shares_a_deal_undeclared(tmp_path):
    a = _put(tmp_path, "a_2026-01-01", _spec("900-939"))
    b = _put(tmp_path, "b_2026-01-02", _spec("939-940"))
    for path in (a, b):                                                # both stand refused until either declares
        with pytest.raises(RS.SpecError, match=r"UNDECLARED REUSE: .*share 20 deals \(forum72: unit seeds 939"):
            check_spec(tmp_path / path)
    state = tmp_path / "state"
    with pytest.raises(RS.SpecError, match="UNDECLARED REUSE"):
        RUN.plan(tmp_path / b, state)
    assert not state.exists()                                          # refused before anything is written
    _declare(tmp_path, b, a, 20)
    out = check_spec(tmp_path / b)["deals"]
    assert (out["fresh"], out["problems"], out["shared"][0]["status"]) == (False, [], "declared")
    assert check_spec(tmp_path / b, pin_pending=True)["deals"]["checked"] is True


def test_a_spec_outside_a_measurements_tree_is_not_a_claim_and_is_not_checked(tmp_path):
    p = tmp_path / "read_spec.json"
    p.write_text(json.dumps(_spec("0-6")))                             # seeds the committed tree names many times
    assert D.root_of(p) is None and D.refuse(p)["checked"] is False
    assert check_spec(p)["deals"]["checked"] is False
    inside = tmp_path / M / "a_2026-01-01" / "notes.json"
    inside.parent.mkdir(parents=True)
    inside.write_text("{}")
    assert D.root_of(inside) == tmp_path.resolve() and D.refuse(inside)["checked"] is False


def test_the_cross_plan_checks_the_registrations_own_manifest_before_any_file_is_opened(monkeypatch):
    """``plan`` asks about the registration it plans (``fresh_deals``), ahead of the load step: H1's gate manifest
    still holds three of its six rows, so the manifest refuses first; COOL's is the same; G1's, a legacy claim whose
    files are on this box or not, gets as far as the files."""
    seen = []
    monkeypatch.setattr(D, "refuse", lambda path: seen.append(Path(path)) or {"checked": True})
    monkeypatch.setattr(SP, "load", lambda entries, **kw: [])
    XC.plan("forum72")
    assert seen == [repo_path(G1)]
    assert SP.fresh_deals("g3_sixes") == {"checked": True} and seen[-1] == repo_path(G3)


def test_the_real_registrations_stand_as_the_plan_sees_them():
    for name, reg in SP.REGISTRATIONS.items():
        st = SP.fresh_deals(name)
        assert st["checked"] is True and st["problems"] == [] and st["claim"] == reg.manifest, name


# -------------------------------------------------------------------------------------------- the free block, the CLI
def test_free_block_is_the_lowest_block_no_spec_names_on_any_team_set(tmp_path):
    _put(tmp_path, "a_2026-01-01", _spec("0-9,30-39", ("forum72",)))
    _put(tmp_path, "b_2026-01-02", _spec("15", ("home72",)))
    s = _survey(tmp_path)
    assert D.free_block(s, 5) == (10, 14) and D.free_block(s, 6) == (16, 21) and D.free_block(s, 20) == (40, 59)
    assert D.free_block(s, 14, 16) == (16, 29) and D.free_block(s, 15, 16) == (40, 54)
    with pytest.raises(D.DealError):
        D.free_block(s, 0)
    first, last = D.free_block(D.survey(), 40)                         # the committed tree: the block is free indeed
    named = {d[1] for c in D.survey().claims.values() if c.family == D.ANCHOR for d in c.deals}
    assert last - first == 39 and not named & set(range(first, last + 1))


def test_the_cli_checks_the_tree_shows_a_claim_and_names_a_free_block(tmp_path, capsys):
    assert D.main(["check"]) == 0
    assert "0 UNDECLARED" in capsys.readouterr().out
    assert D.main(["show", "--claim", str(repo_path(PENDING[0]))]) == 0
    assert json.loads(capsys.readouterr().out)["fresh"] is True
    assert D.main(["free", "--width", "40", "--from", "940"]) == 0     # COOL's block is taken now
    assert "FREE BLOCK:" in capsys.readouterr().out
    a = _put(tmp_path, "a_2026-01-01", _spec("0-6"))
    b = _put(tmp_path, "b_2026-01-02", _spec("6"))
    assert D.main(["show", "--claim", str(tmp_path / b)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["shared"] == [{"with": a, "deals": 20, "status": "UNDECLARED", "what": "forum72: unit seeds 6 (20 games)"}]
    assert D.main(["show", "--claim", str(tmp_path / "nope.json")]) == 2
