"""The pure parts of the trace-bank library, on synthetic data (no model, no trace, no repository data)."""
import json

import numpy as np
import pytest

from main.insights.bank import bank_pure as P

# ---------------------------------------------------------------------------------------------- names and teams


def test_packed_team_and_hidden_power_fold():
    packed = ("Zapdos||leftovers|pressure|thunderbolt,hiddenpowergrass,rest,sleeptalk|Timid|4,,,252,,252|||||]"
              "Nick|Tyranitar|choiceband|sandstream|rockslide,earthquake,hiddenpowerbug,focuspunch|Adamant|||||")
    team = P.parse_packed_team(packed)
    assert team == [("zapdos", ("thunderbolt", "hiddenpowergrass", "rest", "sleeptalk")),
                    ("tyranitar", ("rockslide", "earthquake", "hiddenpowerbug", "focuspunch"))]
    assert P.fold_hp("hiddenpowergrass") == "hiddenpower" and P.fold_hp("hiddenpower") == "hiddenpower"
    assert P.fold_hp("rest") == "rest"
    assert P.to_id("Will-O-Wisp") == "willowisp"


def test_team_signature_ignores_order():
    a = [(1, (5, 6)), (2, (7,))]
    b = [(2, [7]), (1, [6, 5])]
    assert P.team_signature(a) == P.team_signature(b)
    assert P.team_signature(a) != P.team_signature([(1, (5, 6)), (2, (8,))])


# ---------------------------------------------------------------------------------------------- the protocol record
def _req(wait=False, force=False):
    d = {"wait": True} if wait else ({"forceSwitch": [True]} if force else {"active": [{}]})
    return "|request|" + json.dumps(d)


RECORD = [
    "|switch|p1a: Us|Blissey, F|100/100", "|switch|p2a: Hera|Heracross, M|100/100", "|turn|1", _req(),
    "|move|p2a: Hera|Brick Break|p1a: Us", "|move|p1a: Us|Ice Beam|p2a: Hera", "|turn|2", _req(),
    "|cant|p2a: Hera|Focus Punch|Focus Punch", "|cant|p2a: Hera|par", "|turn|3", _req(wait=True), _req(),
    "|move|p2a: Hera|Rest|p2a: Hera|[from] Sleep Talk", "|move|p2a: Hera|Sleep Talk|p2a: Hera",
    "|cant|p2a: Hera|move: Taunt|Counter", "|faint|p1a: Us", _req(force=True),
    "|switch|p2a: TTar|Tyranitar, M|100/100", "|move|p2a: TTar|Pursuit|p1a: Us|[from] Pursuit",
    "|move|p2a: TTar|Hidden Power|p1a: Us", "|turn|4", _req(),
]


def test_walk_record_requests_shown_and_cant():
    rq = P.walk_record(RECORD, "p1")
    assert [(r.turn, r.force) for r in rq] == [(1, False), (2, False), (3, False), (3, True), (4, False)]
    assert rq[0].shown == {} and rq[0].cant == {}
    assert rq[1].shown == {"heracross": frozenset({"brickbreak"})}
    assert rq[2].cant == {"heracross": frozenset({"focuspunch"})}            # "par" names no move
    # a move called by Sleep Talk is not the Pokemon's own; Sleep Talk is; Taunt names the stopped move
    assert rq[3].shown["heracross"] == frozenset({"brickbreak", "sleeptalk"})
    assert rq[3].cant["heracross"] == frozenset({"focuspunch", "counter"})
    # Pursuit on a switching target carries [from] Pursuit and IS shown; Hidden Power is the one folded move
    assert rq[4].shown["tyranitar"] == frozenset({"pursuit", "hiddenpower"})


def test_walk_record_reads_only_the_other_side():
    rq = P.walk_record(RECORD, "p2")          # from p2's seat the opposing side is p1
    assert rq[-1].shown == {"blissey": frozenset({"icebeam"})}
    assert all(not r.cant for r in rq)


def test_commands_join_by_order_or_refuse():
    rq = P.walk_record(RECORD, "p1")
    cmds = ["move icebeam", "move icebeam", "move softboiled", "switch Skarmory", "move spikes"]
    assert P.commands_by_turn(rq, cmds) == {1: "move icebeam", 2: "move icebeam", 3: "move softboiled", 4: "move spikes"}
    assert P.commands_by_turn(rq, cmds[:-1]) is None          # a count that differs is never guessed


# ---------------------------------------------------------------------------------------------- the observation
IX = P.ObsIx(opp_start=3, n_slots=2, slot_dim=20, species=0, move_slots=(1, 4, 7, 10), move_slot_dim=3, move_id=0,
             hp=13, active=19, last_action=14, ew_start=43, ew_n=3, ew_dim=5, ev_type=0, ev_actor_side=1,
             ev_actor_species=2, ev_move=3, ev_t_move=1, total_dim=58)
NAMES = {5: "brickbreak", 9: "counter", 7: "earthquake", 2: "fireblast"}


def _row():
    row = np.zeros(IX.total_dim, dtype=np.float32)
    a = IX.opp_start                              # Pokemon 0: species 214, shows brickbreak then earthquake
    row[a + IX.species] = 214
    row[a + 1: a + 4] = [5, 0.5, 0.9]
    row[a + 4: a + 7] = [7, 0.6, 1.0]
    row[a + IX.hp] = 0.4
    row[a + IX.last_action] = 5
    row[a + IX.active] = 1
    b = a + IX.slot_dim                           # Pokemon 1: species 248, shows earthquake
    row[b + IX.species] = 248
    row[b + 1: b + 4] = [7, 0.6, 0.8]
    row[b + IX.hp] = 1.0
    ew = row[IX.ew_start:].reshape(IX.ew_n, IX.ew_dim)
    ew[0] = [1, -1, 214, 5, 0]                    # their Heracross used brickbreak
    ew[1] = [1, 1, 214, 5, 0]                     # OUR Heracross used brickbreak: not theirs
    ew[2] = [1, -1, 248, 5, 0]                    # their other Pokemon used brickbreak: another species
    return row


def test_read_opp():
    o = P.read_opp(_row()[None], IX)
    assert o["species"].tolist() == [[214, 248]]
    assert o["shown"].tolist() == [[[5, 7, 0, 0], [7, 0, 0, 0]]]
    assert o["active"].tolist() == [0]
    assert o["hp"][0].tolist() == pytest.approx([0.4, 1.0])


def test_swap_renames_slot_events_and_last_move_and_resorts():
    row = _row()
    new, n_ev = P.swap_shown_move(row, IX, 0, 5, 9, np.array([9, 0.1, 0.7], dtype=np.float32), NAMES)
    o = P.read_opp(new[None], IX)
    assert o["shown"][0, 0].tolist() == [9, 7, 0, 0]            # counter sorts before earthquake
    assert new[IX.opp_start + 1: IX.opp_start + 4].tolist() == pytest.approx([9, 0.1, 0.7])
    assert new[IX.opp_start + 4: IX.opp_start + 7].tolist() == pytest.approx([7, 0.6, 1.0])
    assert new[IX.opp_start + IX.last_action] == 9
    ew = new[IX.ew_start:].reshape(IX.ew_n, IX.ew_dim)
    assert n_ev == 1 and ew[:, IX.ev_move].tolist() == [9, 5, 5]      # only their Heracross's event
    # everything else is untouched, and the input row is not written
    other = np.ones(IX.total_dim, dtype=bool)
    other[IX.opp_start + 1: IX.opp_start + 7] = False
    other[IX.opp_start + IX.last_action] = False
    other[IX.ew_start + IX.ev_move] = False
    assert np.array_equal(new[other], row[other]) and np.array_equal(row, _row())


def test_swap_resorts_a_later_name_and_keeps_the_other_pokemon():
    new, _n = P.swap_shown_move(_row(), IX, 0, 5, 2, np.array([2, 0.3, 0.3], dtype=np.float32), NAMES)
    o = P.read_opp(new[None], IX)
    assert o["shown"][0, 0].tolist() == [7, 2, 0, 0]            # earthquake, then fireblast
    assert o["shown"][0, 1].tolist() == [7, 0, 0, 0]
    assert P.slots_sorted([7, 2, 0, 0], NAMES) and not P.slots_sorted([2, 7, 0, 0], NAMES)
    assert not P.slots_sorted([0, 7, 0, 0], NAMES)


def test_swap_refuses_a_move_not_shown_or_already_shown():
    vec = np.array([9, 0, 0], dtype=np.float32)
    with pytest.raises(ValueError):
        P.swap_shown_move(_row(), IX, 0, 2, 9, vec, NAMES)                    # fireblast is not shown
    with pytest.raises(ValueError):
        P.swap_shown_move(_row(), IX, 0, 5, 7, np.array([7, 0, 0], dtype=np.float32), NAMES)   # earthquake is
    with pytest.raises(ValueError):
        P.swap_shown_move(_row(), IX, 0, 5, 2, vec, NAMES)                    # the vector is another move's


# ---------------------------------------------------------------------------------------------- moments
def test_first_shown_moments_once_per_pokemon_and_set():
    species = np.array([[214, 0], [214, 248], [214, 248], [214, 248], [214, 248]])
    shown = np.zeros((5, 2, 4), dtype=np.int64)
    shown[1, 0, 0] = 5                       # Heracross shows brickbreak
    shown[2, 0, 0] = 5                       # the same set again: not a moment
    shown[3, 0, :2] = [5, 7]
    shown[3, 1, :2] = [7, 9]                 # the other Pokemon jumps from none to two
    shown[4, 0, :4] = [5, 7, 9, 2]           # four shown: outside k = 1..3
    shown[4, 1, :2] = [7, 9]
    assert P.first_shown_moments(species, shown) == [(1, 0, 214, (5,)), (3, 0, 214, (5, 7)), (3, 1, 248, (7, 9))]
    assert P.first_shown_moments(species, shown, ks=(1,)) == [(1, 0, 214, (5,))]


# ---------------------------------------------------------------------------------------------- the counting model
def _counter():
    # species 1: four sets on teams 0..3; species 2: one set on team 0
    teams = [[(1, (5, 2, 7, 9)), (2, (7, 8))], [(1, (5, 2, 7, 3))], [(1, (5, 7, 9, 3))], [(1, (9, 7, 3, 4))]]
    return P.SetCounter(teams, 12)


def test_counts_and_the_formula():
    c = _counter()
    n, cnt = c.counts(1, (5,))
    assert n == 3 and cnt[2] == 2 and cnt[9] == 2 and cnt[3] == 2 and cnt[4] == 0 and cnt[5] == 3
    prior = np.full(12, 0.1)
    p = c.prob(1, (5,), prior, a=2.0)
    assert p[2] == pytest.approx((2 + 2 * 0.1) / (3 + 2))
    assert p[4] == pytest.approx((0 + 2 * 0.1) / (3 + 2))       # never with brickbreak: the pseudo-sets alone
    assert c.n_sets(1) == 4 and c.n_sets(99) == 0
    assert c.carried(1)[[2, 3, 4, 5, 7, 9]].all() and not c.carried(1)[8]


def test_leaving_the_scored_team_out_changes_the_count():
    c = _counter()
    prior = np.full(12, 0.1)
    n, cnt = c.counts(1, (5,), exclude_team=0)
    assert n == 2 and cnt[2] == 1 and cnt[9] == 1
    assert c.prob(1, (5,), prior, exclude_team=0)[2] == pytest.approx((1 + 0.2) / (2 + 2))
    # a species the pool does not hold, and a shown set no set holds: the prior alone
    assert c.prob(99, (5,), prior)[2] == pytest.approx(0.1)
    assert c.prob(1, (5, 4), prior)[2] == pytest.approx(0.1)
    # the empty shown set counts every set of the species
    assert c.counts(1, ())[0] == 4


def test_prob_any_counts_whole_sets_not_the_sum_of_moves():
    c = _counter()
    # with brickbreak shown: sets {2,7,9}, {2,7,3}, {7,9,3}; a set with fireblast (2) OR move 3: all three
    assert c.prob_any(1, (5,), (2, 3), prior_any=0.5) == pytest.approx((3 + 1.0) / (3 + 2))
    assert c.prob_any(1, (5,), (4,), prior_any=0.5) == pytest.approx((0 + 1.0) / (3 + 2))
    assert c.prob_any(99, (5,), (2,), prior_any=0.3) == pytest.approx(0.3)


def test_match_team():
    c = _counter()
    assert c.match_team([(2, (8, 7)), (1, (9, 7, 2, 5))]) == [0]
    assert c.match_team([(1, (5, 2, 7, 9))]) == []


# ---------------------------------------------------------------------------------------------- scores
def test_bernoulli_scores_agree_and_charge_a_raised_wrong_move():
    p = np.array([0.9, 0.9, 0.1])
    y = np.array([True, False, False])
    ll = P.bernoulli_ll(p, y)
    assert ll.tolist() == pytest.approx([np.log(0.9), np.log(0.1), np.log(0.9)])
    assert P.bernoulli_ll_logits(P.logit(p), y).tolist() == pytest.approx(ll.tolist())
    assert np.isfinite(P.bernoulli_ll_logits(np.array([40.0, -40.0]), np.array([False, True]))).all()
    assert P.sigmoid(P.logit(p)).tolist() == pytest.approx(p.tolist())


def test_calibration_bins():
    p = np.array([0.05, 0.05, 0.95, 0.95, 1.0 - 1e-12])
    y = np.array([False, True, True, True, False])
    t = P.calibration(p, y)
    assert [r["n"] for r in t] == [2, 0, 0, 0, 0, 0, 0, 0, 0, 3]
    assert t[0]["observed"] == pytest.approx(0.5) and t[9]["observed"] == pytest.approx(2 / 3)
    assert t[1]["mean_share"] is None
    gap = P.calibration_gap(t)
    assert gap == pytest.approx((2 * abs(0.05 - 0.5) + 3 * abs(t[9]["mean_share"] - 2 / 3)) / 5)


# ---------------------------------------------------------------------------------------------- intervals
def test_boot_mean_resamples_games_not_units():
    rng = np.random.default_rng(0)
    game_effect = rng.normal(0, 1, 200)
    groups = np.repeat(np.arange(200), 50)
    values = game_effect[groups] + rng.normal(0, 0.1, len(groups))
    m, lo, hi = P.boot_mean(values, groups)
    assert m == pytest.approx(values.mean())
    # the width is that of 200 games (about 4 * 1 / sqrt(200) = 0.28), not of 10,000 units (0.04)
    assert 0.2 < hi - lo < 0.4 and lo < m < hi
    assert P.boot_mean(values, groups) == (m, lo, hi)                      # seeded


def test_boot_weights_games_by_their_units():
    values = np.array([1.0, 1.0, 1.0, 0.0])
    groups = np.array([0, 0, 0, 1])
    assert P.boot_mean(values, groups)[0] == pytest.approx(0.75)          # the mean over units


def test_slope_through_the_origin_and_rms_ratio_and_corr():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 2, 4000)
    y = 0.7 * x + rng.normal(0, 0.5, 4000)
    groups = np.repeat(np.arange(400), 10)
    _g, s = P.group_sums(np.stack([x * y, x * x], 1), groups)
    b, lo, hi = P.boot(s, P.stat_ratio)
    assert b == pytest.approx((x * y).sum() / (x * x).sum()) and lo < 0.7 < hi and hi - lo < 0.1
    _g, s = P.group_sums(np.stack([(0.2 * x) ** 2, x ** 2], 1), groups)
    assert P.boot(s, P.stat_rms_ratio)[0] == pytest.approx(0.2)
    one = np.ones_like(x)
    _g, s = P.group_sums(np.stack([one, x, y, x * x, y * y, x * y], 1), groups)
    r, rlo, rhi = P.boot(s, P.stat_corr)
    assert r == pytest.approx(np.corrcoef(x, y)[0, 1]) and rlo < r < rhi


def test_boot_with_one_game_gives_no_interval():
    m, lo, hi = P.boot_mean(np.array([1.0, 2.0]), np.array([7, 7]))
    assert m == 1.5 and np.isnan(lo) and np.isnan(hi)


# ---------------------------------------------------------------------------------------------- verdicts
def test_verdict_level():
    assert P.verdict_level([(-0.5, -0.1), (-0.4, -0.2), (-0.3, -0.01)]) == "COUNTING-BEATS-NETWORK"
    assert P.verdict_level([(-0.04, 0.2), (-0.01, 0.3), (0.0, 0.1)]) == "NETWORK-AT-LEAST-AS-GOOD"
    assert P.verdict_level([(-0.5, -0.1), (-0.4, -0.2), (-0.3, 0.01)]) == "UNCLEAR"          # one final touches 0
    assert P.verdict_level([(-0.06, 0.2), (-0.01, 0.3), (0.0, 0.1)]) == "UNCLEAR"            # one below the margin


def test_verdict_response_and_void():
    ok = [0.1, 0.1, 0.2]
    assert P.verdict_response([(0.6, 0.9), (0.55, 0.8), (0.51, 0.7)], ok) == "RESPONDS"
    assert P.verdict_response([(0.1, 0.3), (0.0, 0.2), (0.2, 0.49)], ok) == "DOES-NOT-RESPOND"
    assert P.verdict_response([(0.1, 0.3), (0.0, 0.2), (0.2, 0.51)], ok) == "UNCLEAR"
    assert P.verdict_response([(0.6, 0.9), (0.55, 0.8), (0.51, 0.7)], [0.1, 0.26, 0.1]) == "VOID"
    assert P.verdict_response([(0.6, 0.9), (0.55, 0.8), (0.51, 0.7)], [0.1, float("nan"), 0.1]) == "VOID"


# ---------------------------------------------------------------------------------------------- the result file
def test_result_number_and_atomic_write(tmp_path):
    d = P.num((0.5, 0.25, np.float64(0.75)), moments=np.int64(10), games=3, note="x")
    assert d == {"value": 0.5, "lo": 0.25, "hi": 0.75, "moments": 10, "games": 3, "note": "x"}
    assert P.num((1.0, float("nan"), float("nan")))["lo"] is None
    path = tmp_path / "result.json"
    P.write_json_atomic(str(path), {"a": d, "b": np.arange(3), "c": frozenset({2, 1})})
    assert json.loads(path.read_text()) == {"a": d, "b": [0, 1, 2], "c": [1, 2]}
    assert not (tmp_path / "result.json.tmp").exists()
