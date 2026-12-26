from main.insights.bank import boom_pure as B

LOG = """|switch|p1a: Lax|Snorlax, M|100/100
|switch|p2a: Gross|Metagross|100/100
|turn|1
|move|p1a: Lax|Body Slam|p2a: Gross
|-damage|p2a: Gross|60/100
|move|p2a: Gross|Explosion|p1a: Lax
|-damage|p1a: Lax|10/100
|faint|p2a: Gross
|switch|p2a: Weez|Weezing|100/100
|turn|2
|move|p1a: Lax|Sleep Talk|p1a: Lax
|move|p1a: Lax|Self-Destruct|p2a: Weez|[from] move: Sleep Talk
|turn|3
|move|p2a: Weez|Explosion|p1a: Lax
|turn|4
""".splitlines()


def test_walk_turns_marks_own_uses_and_tracks_actives_and_hp():
    r = B.walk_turns(LOG)
    got = [(x.side, x.turn, x.species, round(x.hp, 2), x.used) for x in r]
    assert got == [("p1", 1, "snorlax", 1.0, False), ("p2", 1, "metagross", 1.0, True),
                   ("p1", 2, "snorlax", 0.1, False), ("p2", 2, "weezing", 1.0, False),     # called: not a use
                   ("p1", 3, "snorlax", 0.1, False), ("p2", 3, "weezing", 1.0, True),
                   ("p1", 4, "snorlax", 0.1, False), ("p2", 4, "weezing", 1.0, False)]
    assert B.hindsight(r) == [False, True, False, True, False, True, False, False]


def test_bands_and_hp_tokens():
    assert B.hp_fraction("250/341 par") == 250 / 341 and B.hp_fraction("0 fnt") == 0.0
    assert [B.hp_band(x) for x in (1.0, 0.67, 0.34, 0.335, None)] == [0, 1, 1, 2, -1]
    assert [B.turn_band(n) for n in (1, 5, 6, 15, 16)] == [0, 0, 1, 1, 2]
