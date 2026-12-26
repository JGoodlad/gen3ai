import numpy as np

from main.insights.bank import switch_pure as S

TYPES = {"tyranitar": ("ROCK", "DARK"), "skarmory": ("STEEL", "FLYING"), "gengar": ("GHOST", "POISON"),
         "metagross": ("STEEL", "PSYCHIC"), "dugtrio": ("GROUND",), "magneton": ("ELECTRIC", "STEEL")}

HEAD = """|player|p1|ann|1|1510
|player|p2|bob|2|1480
|teamsize|p1|6
|teamsize|p2|6
|switch|p1a: Dug|Dugtrio, M|100/100
|switch|p2a: Lax|Snorlax, M|100/100
|turn|1""".splitlines()


def walk(body):
    return S.walk_choices(HEAD + body.strip().splitlines())


def kinds(g):
    return {k: (r.kind, r.move) for k, r in g.turns.items()}


def test_a_switch_a_move_and_a_pursuit_kill_of_the_one_that_was_leaving():
    g = walk("""
|switch|p1a: Bliss|Blissey, F|100/100
|move|p2a: Lax|Body Slam|p1a: Bliss
|-damage|p1a: Bliss|60/100
|turn|2
|-activate|p1a: Bliss|move: Pursuit
|move|p2a: Lax|Pursuit|p1a: Bliss|[from] Pursuit
|-damage|p1a: Bliss|0 fnt
|faint|p1a: Bliss
|switch|p1a: Dug|Dugtrio, M|100/100
|turn|3
|win|bob""")
    k = kinds(g)
    assert k[("p1", 1)] == ("switch", "") and k[("p2", 1)] == ("move", "bodyslam")
    assert k[("p1", 2)] == ("switch", "") and k[("p2", 2)] == ("move", "pursuit")     # caught leaving = chose to leave
    assert g.turns[("p1", 2)].fainted and not g.turns[("p2", 2)].fainted
    assert k[("p1", 3)] == ("unseen", "")                                             # the game ended there
    assert g.result == {"p1": 0.0, "p2": 1.0}
    r = g.turns[("p1", 1)]
    assert r.material == 0.0 and abs(r.material_1 + 0.4) < 1e-9 and abs(r.material_3 + 1.0) < 1e-9
    assert abs(g.turns[("p2", 1)].material_1 - 0.4) < 1e-9
    assert g.turns[("p1", 3)].left == 5 and g.turns[("p1", 3)].foe_left == 6


def test_a_replacement_a_cut_off_a_drag_and_a_foe_that_fainted_first():
    g = walk("""
|move|p2a: Lax|Self-Destruct|p1a: Dug
|-damage|p1a: Dug|0 fnt
|faint|p2a: Lax
|faint|p1a: Dug
|switch|p1a: Bliss|Blissey, F|100/100
|switch|p2a: Gar|Gengar, M|100/100
|turn|2
|move|p2a: Gar|Explosion|p1a: Bliss
|faint|p2a: Gar
|switch|p2a: Skarm|Skarmory, M|100/100
|turn|3
|move|p2a: Skarm|Roar|p1a: Bliss
|drag|p1a: Tar|Tyranitar, M|100/100
|turn|4""")
    k = kinds(g)
    assert k[("p1", 1)] == ("faint", "")                   # a replacement after a faint is not a chosen switch
    assert k[("p1", 2)] == ("cut", "")                     # the foe fainted first and the turn went on
    assert k[("p1", 3)] == ("drag", "")
    assert g.turns[("p1", 4)].kind == "unseen"


def test_what_a_sleeping_a_locked_and_a_recharging_pokemon_did():
    g = walk("""
|cant|p2a: Lax|slp
|move|p2a: Lax|Sleep Talk|p2a: Lax
|move|p2a: Lax|Body Slam|p1a: Dug|[from] move: Sleep Talk
|move|p1a: Dug|Petal Dance|p2a: Lax|[from]lockedmove
|turn|2
|cant|p2a: Lax|recharge
|cant|p1a: Dug|flinch
|turn|3
|cant|p2a: Lax|slp
|move|p1a: Dug|Baton Pass|p1a: Dug
|switch|p1a: Bliss|Blissey, F|100/100|[from] Baton Pass
|turn|4""")
    t = g.turns
    assert (t[("p2", 1)].kind, t[("p2", 1)].move, t[("p2", 1)].no_choice) == ("move", "sleeptalk", False)
    assert t[("p1", 1)].no_choice and t[("p2", 2)].no_choice and not t[("p1", 2)].no_choice
    assert (t[("p2", 3)].kind, t[("p2", 3)].why) == ("cant", "slp")
    assert (t[("p1", 3)].kind, t[("p1", 3)].move) == ("move", "batonpass")


def test_traps():
    ty = TYPES.__getitem__
    assert S.trapped_by_species("tyranitar", "dugtrio", ty)
    assert not S.trapped_by_species("skarmory", "dugtrio", ty) and not S.trapped_by_species("gengar", "dugtrio", ty)
    assert S.trapped_by_species("metagross", "magneton", ty) and not S.trapped_by_species("tyranitar", "magneton", ty)
    g = walk("""
|move|p2a: Lax|Mean Look|p1a: Dug
|-activate|p1a: Dug|trapped
|turn|2
|move|p1a: Dug|Earthquake|p2a: Lax
|turn|3
|switch|p2a: Gar|Gengar, M|100/100
|turn|4""")
    assert [g.turns[("p1", n)].held for n in (1, 2, 3, 4)] == [False, True, True, False]


def test_bands_leave_out_a_share_on_a_cut():
    b = S.share_band(np.array([0.1, 0.5, 0.500001, 0.6, 0.7001, 0.95]), (0.5, 0.7, 0.9))
    assert b.tolist() == [-1, -2, -2, 0, 1, 2]
    assert S.left_band(np.array([6, 5, 4, 3, 2, 1])).tolist() == [0, 0, 1, 1, 2, 2]


def test_matched_weights_the_control_by_peoples_strata_and_drops_thin_ones():
    s_a = np.array([0] * 80 + [1] * 20 + [2] * 5)
    y_a = np.array([1] * 40 + [0] * 40 + [1] * 20 + [1] * 5)
    s_c = np.array([0] * 20 + [1] * 80 + [2] * 3)
    y_c = np.array([1] * 20 + [1] * 40 + [0] * 40 + [0] * 3)
    m = S.matched(y_a, s_a, np.arange(105) // 2, y_c, s_c, np.arange(103) // 2, reps=200)
    assert abs(m["P"][0] - 0.6) < 1e-12 and abs(m["C"][0] - 0.9) < 1e-12 and abs(m["D"][0] + 0.3) < 1e-12
    assert m["rows_left_out_thin_strata"] == 5 and m["D"][1] < -0.3 < m["D"][2]


def test_contrast_compares_within_strata():
    s = np.repeat([0, 1], 40)
    one = np.tile([True, False], 40)
    v = np.where(s == 0, 0.0, 10.0) + np.where(one, 1.0, 0.0)
    c = S.contrast(v, one, ~one, s, np.arange(80) // 4, reps=200)
    assert abs(c["value"] - 1.0) < 1e-12 and abs(c["lo"] - 1.0) < 1e-9 and c["rows_one"] == 40


def test_the_class_needs_all_three_finals():
    a = (-0.15, -0.2, -0.1)
    assert S.verdict_switch([a, a, a], "MORE") == "MORE"
    assert S.verdict_switch([a, a, (-0.09, -0.12, -0.06)], "MORE") == "UNCLEAR"
    assert S.verdict_switch([(0.0, -0.04, 0.04)] * 3, "MORE") == "ABOUT-THE-SAME"
    assert S.verdict_switch([a, a, None], "MORE") == "UNCLEAR"
