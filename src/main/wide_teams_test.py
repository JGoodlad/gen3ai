"""``gen3_wide_team_v1``: the three kinds in precedence order, Hidden Power as one move, and the pool as loaded."""
import hashlib

from main import wide_teams as W


def _mon(species: str, *moves: str) -> str:
    return f"{species} @ Leftovers\nAbility: Pressure\nEVs: 252 HP\n" + "\n".join(f"- {m}" for m in moves)


def _team(*mons: str) -> str:
    return "\n\n".join(mons)


POOL = W.pool_sets_of([
    _team(_mon("Snorlax", "Body Slam", "Rest", "Curse", "Hidden Power [Bug]"),
          _mon("Skarmory", "Spikes", "Roar", "Rain Dance", "Drill Peck")),
    _team(_mon("Zapdos", "Thunderbolt", "Hidden Power [Ice]", "Baton Pass", "Substitute")),
])


def test_the_list_is_the_eighteen_rare_state_moves_and_taunt_is_not_one():
    assert len(W.RARE_STATE_MOVES) == len(set(W.RARE_STATE_MOVES)) == 18
    assert "taunt" not in W.RARE_STATE_MOVES
    assert {"reflect", "lightscreen", "safeguard", "healbell", "fakeout", "destinybond"} <= set(W.RARE_STATE_MOVES)
    assert W.KINDS == ("a", "b", "c") and set(W.KIND_WORDS) == set(W.KINDS)


def test_the_pool_sets_count_hidden_power_once_and_carry_fingerprints():
    assert POOL.n_teams == 2 and POOL.species == {"snorlax", "skarmory", "zapdos"}
    assert "hiddenpower" in POOL.moves and not [m for m in POOL.moves if m.startswith("hiddenpower") and m != "hiddenpower"]
    assert POOL.species_sha256 == hashlib.sha256(b"skarmory\nsnorlax\nzapdos").hexdigest()
    ident = POOL.ident()
    assert ident["version"] == W.WIDE_VERSION and ident["n_species"] == 3 and ident["n_moves"] == len(POOL.moves)
    assert ident["moves_sha256"] == W.fingerprint(POOL.moves) != ident["species_sha256"]


def test_a_team_of_pool_species_and_pool_moves_is_not_wide():
    w = W.classify(_team(_mon("Snorlax", "Body Slam", "Rest", "Curse", "Substitute"),
                         _mon("Zapdos", "Thunderbolt", "Drill Peck", "Roar", "Spikes")), POOL)
    assert not w.is_wide and w.kind is None
    assert w.features() == {"new_species": [], "new_moves": [], "rare_state_moves": []}


def test_a_hidden_power_of_a_type_the_pool_lacks_is_not_a_new_move():
    """Hidden Power is ONE move whatever its type: the pool holds Bug and Ice, the team carries Fire and a typeless one."""
    w = W.classify(_team(_mon("Snorlax", "Body Slam", "Hidden Power [Fire]"), _mon("Zapdos", "Hidden Power")), POOL)
    assert not w.is_wide and w.new_moves == ()


def test_kind_is_the_first_of_species_then_move_then_rare_state_and_every_feature_is_reported():
    a = W.classify(_team(_mon("Scizor", "Silver Wind", "Reflect"), _mon("Snorlax", "Rest")), POOL)
    assert a.kind == "a" and a.new_species == ("scizor",)
    assert a.new_moves == ("reflect", "silverwind") and a.rare_state_moves == ("reflect",)
    b = W.classify(_team(_mon("Snorlax", "Self-Destruct", "Rest")), POOL)
    assert b.kind == "b" and b.new_species == () and b.new_moves == ("selfdestruct",) and b.rare_state_moves == ()
    # a rare-state move the pool lacks is a NEW MOVE first (kind b), and is still reported as rare-state
    b2 = W.classify(_team(_mon("Snorlax", "Yawn", "Rest")), POOL)
    assert b2.kind == "b" and b2.rare_state_moves == ("yawn",)
    # a rare-state move the pool carries (Rain Dance) makes kind c: nothing new, only the rare state
    c = W.classify(_team(_mon("Zapdos", "Rain Dance", "Thunderbolt")), POOL)
    assert c.kind == "c" and c.new_species == () and c.new_moves == () and c.rare_state_moves == ("raindance",)
    assert all(x.is_wide for x in (a, b, b2, c))


def test_a_nickname_resolves_to_its_species():
    w = W.classify(_team("Big Guy (Snorlax) (M) @ Leftovers\nAbility: Immunity\n- Rest"), POOL)
    assert not w.is_wide
    w = W.classify(_team("Lax (Scizor) @ Leftovers\nAbility: Swarm\n- Rest"), POOL)
    assert w.kind == "a" and w.new_species == ("scizor",)


def test_the_real_pool_is_the_loaders_teams_never_a_glob():
    """The pool AS LOADED: an index row marked ``valid: false`` (the 24-mon boxes under ``others/schmuck_nick``) is not
    a team, so a species only such a file names stays a species the pool lacks."""
    from utils.paths import repo_path
    from utils.team_loader import TeamLoader

    pool = W.pool_sets()
    teams = TeamLoader(str(repo_path("data", "teams"))).get_all_teams()
    assert pool.n_teams == len(teams) >= 700
    assert pool == W.pool_sets_of(teams)
    assert {"tyranitar", "skarmory", "blissey"} <= pool.species and "hiddenpower" in pool.moves
    assert len(pool.species) < 120 and len(pool.moves) < 200, "a pool this broad is not the pool the rule was written for"
    for text in teams[:25]:
        assert not W.classify(text, pool).new_species and not W.classify(text, pool).new_moves
