"""E4's window walker and classifier on synthetic protocol lines; the matched-control statistic by hand."""
import numpy as np

from main.insights.bank import e4_pure as E

REQ = '|request|{"active":[{"moves":[]}]}'
FORCE = '|request|{"forceSwitch":[true]}'
WAIT = '|request|{"wait":true}'


def _game(*turns):
    lines = ["|start", "|switch|p1a: Ours|Swampert|100/100", "|switch|p2a: Boomer|Metagross|100/100"]
    for t, body in enumerate(turns, 1):
        lines += [f"|turn|{t}", REQ, *body]
    return lines


def test_explosion_then_replacement_is_boom_and_mover_fainted():
    w = E.windows(_game(["|move|p2a: Boomer|Explosion|p1a: Ours", "|-damage|p1a: Ours|20/100", "|faint|p2a: Boomer",
                         WAIT, "|switch|p2a: Next|Snorlax|100/100"], []), "p1")
    assert len(w) == 2 and w[0].mover == "Boomer" and w[0].mover_fainted and w[0].switch_after_faint
    assert w[0].mover_moves == ("explosion",) and w[0].closed and not w[0].ours_forced
    assert E.classify(w[0], "explosion") == E.BOOM
    assert E.classify(w[0], "earthquake") == E.FAINT_REPLACED
    assert not w[1].closed                                    # the game ended after the last request


def test_ko_of_ours_is_class_v_not_control():
    w = E.windows(_game(["|move|p2a: Boomer|Meteor Mash|p1a: Ours", "|faint|p1a: Ours", FORCE,
                         "|switch|p1a: Two|Zapdos|100/100"], []), "p1")
    assert len(w) == 3 and w[1].force                         # the forced request is a row, not a class
    assert w[0].ours_forced and w[0].ours_fainted and not w[0].opp_switch_in
    assert E.classify(w[0], "meteormash") == E.OURS_FORCED


def test_plain_move_is_control_and_called_move_is_not_the_movers():
    w = E.windows(_game(["|move|p2a: Boomer|Sleep Talk|p2a: Boomer", "|move|p2a: Boomer|Earthquake|p1a: Ours|[from]Sleep Talk"],
                        []), "p1")
    assert w[0].mover_moves == ("sleeptalk",)
    assert E.classify(w[0], "sleeptalk") == E.CONTROL
    assert E.classify(w[0], None) == E.NOT_A_MOVE


def test_mover_fainted_before_moving_not_executed():
    w = E.windows(_game(["|move|p1a: Ours|Earthquake|p2a: Boomer", "|faint|p2a: Boomer", WAIT,
                         "|switch|p2a: Next|Snorlax|100/100"], []), "p1")
    assert w[0].mover_fainted and w[0].mover_moves == () and E.classify(w[0], "meteormash") == E.FAINT_REPLACED


def test_move_then_our_roar_is_other():
    w = E.windows(_game(["|move|p2a: Boomer|Agility|p2a: Boomer", "|move|p1a: Ours|Roar|p2a: Boomer",
                         "|drag|p2a: Next|Snorlax|100/100"], []), "p1")
    assert E.classify(w[0], "agility") == E.OTHER


def test_chosen_move_parsing():
    assert E.chosen_move("move Hidden Power Fire") == "hiddenpower"
    assert E.chosen_move("move 2") is None and E.chosen_move("switch 3") is None and E.chosen_move(None) is None


def test_matched_mean_by_hand():
    # species 7: target 3 turns, control values 0.2, 0.4 (mean 0.3); species 9: target 1 turn, control 1.0;
    # species 5: control only (weight 0). Expected (3 * 0.3 + 1 * 1.0) / 4 = 0.475.
    game = np.array([0, 0, 1, 1, 1, 2, 2, 2])
    sp = np.array([7, 7, 7, 9, 7, 7, 9, 5])
    tgt = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    ctl = ~tgt
    val = np.array([0, 0, 0, 0, 0.2, 0.4, 1.0, 0.9])
    _g, s, _sp = E.matched_columns(game, sp, tgt, ctl, val)
    assert abs(float(E.stat_matched(s.sum(0))) - 0.475) < 1e-12
