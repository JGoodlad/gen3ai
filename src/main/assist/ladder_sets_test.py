"""THE LADDER SET TABLE as the service answers it (`ladder_sets.py`): the golden figures of the hand-over, the usage prior
equal to the network's own, the file's hash, the public-only rule and its bench flag, the route and hello."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from main.assist import ladder_sets as L
from main.assist import service as S
from main.assist.__main__ import parser
from utils.paths import repo_path


@pytest.fixture(scope="module")
def table() -> L.LadderSets:
    return L.LadderSets()


def figs(answer, *ids):
    d = dict(answer["moves"])
    return tuple(round(d[i], 4) for i in ids)


# ---------------------------------------------------------------- the golden figures (ADDON_SPEC.md, 2026-12-25)
def test_salamence_with_brick_break_shown_is_the_hand_overs_figures(table):
    a = table.answer("salamence", ["brickbreak"])
    assert (a["source"], a["why"], a["n"]) == ("ladder", None, 5042)
    assert figs(a, "fireblast", "flamethrower") == (0.4395, 0.1238)


def test_salamence_with_earthquake_shown_is_the_hand_overs_figures(table):
    a = table.answer("salamence", ["earthquake"])
    assert a["source"] == "ladder"
    assert figs(a, "fireblast", "flamethrower") == (0.0422, 0.0141)


def test_with_nothing_shown_the_answer_is_the_usage_prior_and_the_tables_own_arithmetic_is_kept(table):
    a = table.answer("salamence", [])
    assert (a["source"], a["why"]) == ("usage", "none_shown")
    assert figs(a, "fireblast", "flamethrower") == (0.3437, 0.1019)
    # the table's arithmetic at k = 0 stays reachable (one constant decides that it is not served)
    t = table.table_prob("salamence", [])
    assert (round(t["fireblast"], 4), round(t["flamethrower"], 4)) == (0.2672, 0.1273)
    assert L.TABLE_FROM_SHOWN == 1


def test_the_one_constant_decides_from_how_many_shown_moves_the_table_answers(table, monkeypatch):
    monkeypatch.setattr(L, "TABLE_FROM_SHOWN", 0)
    a = table.answer("salamence", [])
    assert a["source"] == "ladder" and figs(a, "fireblast", "flamethrower") == (0.2672, 0.1273)
    monkeypatch.setattr(L, "TABLE_FROM_SHOWN", 2)
    assert table.answer("salamence", ["brickbreak"])["why"] == "none_shown"


def test_a_typed_hidden_power_counts_as_the_one_hidden_power(table):
    assert table.answer("salamence", ["hiddenpowerflying"]) == {**table.answer("salamence", ["hiddenpower"]), "species": "salamence"}
    assert "hiddenpower" not in dict(table.answer("salamence", ["hiddenpowerflying"])["moves"])


def test_a_species_without_a_table_and_a_rare_shown_set_are_the_usage_prior(table):
    rare = table.answer("salamence", ["crunch", "roar"])          # three sets hold both: fewer than five
    assert (rare["source"], rare["why"], rare["n"]) == ("usage", "few_sets", 3)
    assert table.answer("salamence", ["fly", "rockslide"])["n"] == 4 and table.answer("salamence", ["fly", "rockslide"])["source"] == "usage"
    assert dict(rare["moves"])["earthquake"] == pytest.approx(table.prior.row("salamence")["earthquake"], abs=1e-6)
    none = table.answer("caterpie", ["tackle"])
    assert (none["source"], none["why"], none["n"]) == ("usage", "no_table", None)


def test_the_answer_lists_every_learnable_unshown_move_once_the_likeliest_first(table):
    a = table.answer("salamence", ["brickbreak"])
    ids = [m for m, _ in a["moves"]]
    assert len(ids) == len(set(ids)) and "brickbreak" not in ids and set(ids) == set(table.prior.row("salamence")) - {"brickbreak"}
    ps = [p for _, p in a["moves"]]
    assert ps == sorted(ps, reverse=True) and all(0 < p < 1 for p in ps)


# ---------------------------------------------------------------- the usage prior is the network's own
def test_the_usage_prior_equals_the_networks_move_prior_for_every_species_of_the_table(table):
    torch = pytest.importorskip("torch")
    from agents import gen3_data
    from agents.model.belief_tables import _ILLEGAL_PROB, _PRIOR_FLOOR, build_move_prior_logits
    from agents.model.dex_ids import HIDDEN_POWER_NUM, _hp_typed_nums
    assert (L.PRIOR_FLOOR, L.ILLEGAL) == (_PRIOR_FLOOR, _ILLEGAL_PROB)
    nums = {mid: int(gen3_data.moves.get(mid).num) for mid in gen3_data.moves.raw() if gen3_data.moves.get(mid)}
    n_moves = max(nums.values()) + 1
    n_species = max(int(gen3_data.species.get(s).num) for s in gen3_data.species.base_form_ids()) + 1
    probs = torch.sigmoid(build_move_prior_logits(n_species, n_moves)).double().numpy()
    typed = set(_hp_typed_nums())
    name = {n: m for m, n in nums.items() if n not in typed and not m.startswith("hiddenpower")}
    name[HIDDEN_POWER_NUM] = "hiddenpower"
    checked = 0
    for sp in json.loads(L.DATA.read_bytes())["species"]:
        row = probs[int(gen3_data.species.get(sp).num)]
        want = {name[n]: float(p) for n, p in enumerate(row) if n in name and p > 2 * _ILLEGAL_PROB}
        got = table.prior.row(sp)
        assert set(got) == set(want), sp
        assert max(abs(got[k] - want[k]) for k in want) < 5e-7, sp     # (float32: one unit in the last place)
        checked += 1
    assert checked == 135


# ---------------------------------------------------------------- the file
def test_a_file_that_differs_by_one_byte_is_refused(tmp_path):
    raw = L.DATA.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == L.SHA256
    bad = tmp_path / "ladder_sets_v1.json"
    bad.write_bytes(raw.replace(b'"a":2.0', b'"a":3.0', 1))
    with pytest.raises(L.LadderSetsError, match="not the one this service was built for"):
        L.LadderSets(bad)
    with pytest.raises(L.LadderSetsError, match="cannot be read"):
        L.LadderSets(tmp_path / "missing.json")
    # (the message names the file, never where it is: hello repeats it)
    with pytest.raises(L.LadderSetsError) as e:
        L.LadderSets(bad)
    assert str(tmp_path) not in str(e.value)


def test_the_table_is_not_shipped_inside_the_add_on():
    ext = repo_path("src", "main", "assist", "extension")
    assert not [p for p in ext.rglob("*") if p.is_file() and p.read_bytes()[:200] == L.DATA.read_bytes()[:200]]
    assert not list(ext.rglob("ladder_sets*"))


# ---------------------------------------------------------------- the route: public only, the bench flag
def ask(svc, where, mons):
    return svc.routes["/v1/sets"]({"where": where, "mons": mons})


@pytest.fixture
def svc(tmp_path, monkeypatch, table):
    monkeypatch.setenv("GEN3AI_LIVE_HALT_FILE", str(tmp_path / "halt.json"))
    monkeypatch.setattr(S, "catalogue_key", lambda: ())
    from main.assist.saved_games import Saver

    def make(**kw):
        return S.Service("m1", [], pool=S.ReaderPool(), engine=object(), saver=Saver(root=tmp_path / "g"),
                         other=Saver(root=tmp_path / "o", other=True), **kw)
    return make


def test_the_table_answers_only_for_a_game_on_the_public_server(svc, table):
    s = svc(sets=table)
    mons = [{"species": "salamence", "shown": ["brickbreak"]}, {"species": "skarmory", "shown": []}]
    out = ask(s, "public", mons)["sets"]
    assert figs(out[0], "fireblast", "flamethrower") == (0.4395, 0.1238) and "test_flag" not in out[0]
    assert out[1]["source"] == "usage"
    for where in ("demo", "local", "other"):
        assert ask(s, where, mons) == {"sets": [None, None]}


def test_the_bench_flag_answers_for_other_games_and_says_so(svc, table):
    s = svc(sets=table, set_test_flag=True)
    out = ask(s, "local", [{"species": "salamence", "shown": ["brickbreak"]}])["sets"][0]
    assert out["test_flag"] is True and figs(out, "fireblast", "flamethrower") == (0.4395, 0.1238)
    assert "test_flag" not in ask(s, "public", [{"species": "salamence", "shown": ["brickbreak"]}])["sets"][0]


def test_hello_says_the_table_and_the_flag_and_an_old_shape_is_refused(svc, table):
    h = svc(sets=table).hello({})
    assert h["sets"]["sha256"] == L.SHA256 and h["sets"]["v"] == 1 and h["sets"]["test_flag"] is False and h["sets_error"] is None
    assert svc(sets=table, set_test_flag=True).hello({})["sets"]["test_flag"] is True
    none = svc(sets=None, sets_error="the ladder sets table x.json is not the one")
    assert none.hello({})["sets"] is None and "not the one" in none.hello({})["sets_error"]
    with pytest.raises(S.ApiError) as e:
        ask(none, "public", [])
    assert (e.value.status, e.value.code) == (503, "no_table")
    s = svc(sets=table)
    for bad in ({"where": "mars", "mons": []}, {"where": "public", "mons": "x"}, {"where": "public", "mons": [{"species": "../x", "shown": []}]},
                {"where": "public", "mons": [{"species": "salamence", "shown": ["a", "b", "c", "d", "e"]}]},
                {"where": "public", "mons": [{"species": "salamence"}] * 7}):
        with pytest.raises(S.ApiError) as e:
            s.routes["/v1/sets"](bad)
        assert e.value.code == "bad_request"


def test_the_save_only_service_has_no_such_route():
    assert "/v1/sets" not in S.SaveOnly().routes


# ---------------------------------------------------------------- the flag: off by default, never in the owner's units
FLAG = "--set-table-for-test-servers"


def test_the_flag_is_off_by_default():
    assert parser().parse_args([]).set_table_for_test_servers is False
    assert parser().parse_args([FLAG]).set_table_for_test_servers is True


@pytest.mark.parametrize("rel", ["scripts/workstation/gen3ai-assist.service", "scripts/assist.sh", "scripts/assist_demo.sh",
                                 "src/main/assist/demo.py"])
def test_the_owners_service_and_scripts_never_carry_the_flag(rel):
    text = Path(repo_path(*rel.split("/"))).read_text()
    assert not re.search(r"set[-_]table[-_]for[-_]test", text), f"{rel} carries the bench's flag"
