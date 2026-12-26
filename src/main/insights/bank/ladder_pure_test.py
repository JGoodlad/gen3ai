import numpy as np
import pytest

from main.insights.bank import ladder_pure as L

LOG = """|player|p1|Alice|1|1612
|player|p2|Bob|2|
|rated|
|start
|switch|p1a: Mence|Salamence, M|100/100
|switch|p2a: Lax|Snorlax, F|100/100
|turn|1
|move|p1a: Mence|Dragon Dance|p1a: Mence
|move|p2a: Lax|Rest|p2a: Lax
|turn|2
|move|p1a: Mence|Earthquake|p2a: Lax
|move|p2a: Lax|Sleep Talk|p2a: Lax
|move|p2a: Lax|Body Slam|p1a: Mence|[from] move: Sleep Talk
|turn|3
|move|p1a: Mence|Hidden Power|p2a: Lax
|move|p2a: Lax|Struggle|p1a: Mence
|turn|4
|move|p1a: Mence|Rock Slide|p2a: Lax|[miss]
|move|p1a: Mence|Earthquake|p2a: Lax
|switch|p2a: Gar|Gengar, M|50/100
|move|p2a: Gar|Pursuit|p1a: Mence|[from] Pursuit
""".splitlines()


def test_parse_public_reads_ratings_and_shown_moves_without_called_ones():
    g = L.parse_public(LOG)
    assert g.rated and g.turns == 4
    assert g.players["p1"] == {"name": "Alice", "rating": 1612} and g.players["p2"]["rating"] is None
    assert g.mons["p1"]["Mence"].moves == ["dragondance", "earthquake", "hiddenpower", "rockslide"]
    assert g.mons["p2"]["Lax"].moves == ["rest", "sleeptalk"]           # Body Slam called, Struggle left out
    assert g.mons["p2"]["Gar"].moves == ["pursuit"]                     # a tag naming the move itself counts
    sets, cen = L.four_move_sets(g, "p1")
    assert sets == [("salamence", ("dragondance", "earthquake", "hiddenpower", "rockslide"))]
    assert cen["four_move_sets"] == 1 and cen["mons_with_a_move_shown"] == 1


def test_a_side_with_a_species_twice_gives_no_sets():
    log = LOG + ["|switch|p1a: Other|Salamence, F|100/100"]
    g = L.parse_public(log)
    assert g.species_twice("p1")
    sets, cen = L.four_move_sets(g, "p1")
    assert sets == [] and cen["sides_with_a_species_twice"] == 1


def test_more_than_four_moves_is_no_set():
    g = L.parse_public(LOG + ["|move|p1a: Mence|Fire Blast|p2a: Gar"])
    sets, cen = L.four_move_sets(g, "p1")
    assert sets == [] and cen["mons_with_more_than_four_moves"] == 1


MOVES = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "x": 7}
SPEC = {"s": 1, "t": 2}
M, HP = 12, 9
HPF = np.zeros(M, dtype=bool)
HPF[[9, 10, 11]] = True


def _legal():
    lg = np.ones((3, M), dtype=bool)
    lg[1, 7] = False                       # species s cannot learn x
    lg[2, 9] = False                       # t: the untyped Hidden Power is not learnable but a typed one is
    return lg


def _table(min_species=4, min_shown=2):
    sides = [(False, [("s", ("a", "b", "c", "d"))])] * 3 + [(False, [("s", ("a", "b", "e", "f"))])] + \
            [(False, [("s", ("a", "b", "c", "x"))])] + [(True, [("s", ("a", "c", "e", "f"))])] + \
            [(False, [("t", ("a", "b", "c", "hiddenpowerfire"))])] + [(False, [("s", ("a", "b", "c", "zzz"))])]
    return L.build_ladder_table(sides, MOVES, SPEC, _legal(), HPF, HP, min_species=min_species, min_shown=min_shown)


def test_the_table_keeps_legal_sets_of_sides_without_a_species_twice_and_counts_the_rest():
    t = _table()
    c = t.info["counts"]
    assert c["sets_kept"] == 5 and c["sets_left_out_illegal"] == 1 and c["sets_left_out_species_twice"] == 1
    assert c["sets_left_out_unknown_name"] == 1
    assert t.n_sets(1) == 4 and t.n_sets(2) == 1                       # t's folded Hidden Power is legal (typed)
    assert t.has_table(1) and not t.has_table(2) and c["species_with_a_table"] == 1


def test_table_prob_is_the_counted_rule_with_the_prior_as_floor_and_fallback():
    t = _table()
    prior = np.full(M, 0.1)
    n, cnt = t.counts(1, [3])                                           # sets holding c: three of abcd
    assert n == 3 and cnt[4] == 3 and cnt[5] == 0
    p = t.prob(1, [3], prior)
    assert p[4] == pytest.approx((3 + 0.2) / 5) and p[5] == pytest.approx(0.2 / 5)
    assert np.array_equal(t.prob(1, [5, 3], prior), prior)            # n(S) = 0 < min_shown: the prior
    assert np.array_equal(t.prob(2, [1], prior), prior)               # no table for t: the prior
    assert t.conditions(1, [1]) and not t.conditions(1, [5])
    assert np.array_equal(t.prob(1, [5], prior), prior)               # n({e}) = 1 < 2


def test_prob_any_counts_whole_sets_and_falls_back_like_prob():
    t = _table()
    # sets of s holding a (all four): abcd x3, abef x1; holding c or e: all four
    assert t.prob_any(1, [1], [3, 5], 0.3) == pytest.approx((4 + 0.6) / 6)
    assert t.prob_any(1, [1], [6], 0.3) == pytest.approx((1 + 0.6) / 6)
    assert t.prob_any(1, [5], [3], 0.3) == 0.3                        # n({e}) = 1 < 2: the prior
    assert t.prob_any(2, [1], [3], 0.3) == 0.3                        # no table


def test_the_table_round_trips_through_its_file(tmp_path):
    t = _table()
    t.save(str(tmp_path / "t.npz"), str(tmp_path / "t.json"))
    u = L.LadderTable.load(str(tmp_path / "t.npz"))
    prior = np.full(M, 0.05)
    for sp, s in ((1, [1]), (1, [1, 2]), (1, [3]), (2, [1])):
        assert np.array_equal(t.prob(sp, s, prior), u.prob(sp, s, prior))
    assert (u.min_species, u.min_shown, u.a) == (4, 2, 2.0)
    assert L.shown_sets_passing(t)["k1_conditioned"] >= 1


def test_a_set_that_is_not_four_distinct_moves_raises():
    with pytest.raises(ValueError):
        L.build_ladder_table([(False, [("s", ("a", "a", "b", "c"))])], MOVES, SPEC, _legal(), HPF, HP)
