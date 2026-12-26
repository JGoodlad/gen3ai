"""THE JUDGES CAN RULE AGAINST THE PICK (``designs/tools/luck_judges.md`` §4): in the planted game ``clean_win`` the
forward's pick (Flash) loses where the choice played (Thunderbolt) wins on the spot. Both judges must say so, with
nearly the whole game as the difference; and with the labels swapped they must rule for the pick."""
from __future__ import annotations

import pytest

from main.luck import engine as E
from main.luck import game as G
from main.luck import judge as J
from main.luck import planted as P

pytestmark = [pytest.mark.sim]


def planted_differences():
    """``(one step, playouts)``: Thunderbolt minus Flash at the second decision of ``clean_win``, as
    :func:`judge.paired` gives them."""
    g = G.from_log(P.build("clean_win"), "p1", source="clean_win")
    rr = E.Reroller(P.wrong_forward)
    play = J.Playouts(P.wrong_forward, n_cores=2)
    one = J.OneStep(P.wrong_forward)
    prov = E.TruthStates(g, redraws=0)
    try:
        st = g.steps[1]
        states = [prov.base(st).opened()]
        flash, bolt = P.MOVE1 + 1, P.MOVE1
        assert J.ranked(P.wrong_forward(g.rows[1:2], g.masks[1:2])[0, :11], g.masks[1])[0] == flash
        ex = one.run(states, "p1", [flash, bolt], "planted", 32)
        ref = J.one_step(rr, states, "p1", [flash, bolt], "planted", 32)
        assert all(abs(ex[a][0] - ref[a][0]) < 1e-5 for a in (flash, bolt)), "the lockstep judge is the reference's"
        wins = play.run(states, "p1", [flash, bolt], "planted-b", 32, max_turns=st.turn + J.HORIZON)
        return (ex[bolt][0] - ex[flash][0], float(wins[bolt].mean() - wins[flash].mean()),
                ex[flash][0], float(wins[flash].mean()))
    finally:
        prov.close()
        rr.close()
        play.close()
        one.close()


def test_both_judges_rule_against_a_pick_that_loses():
    one_step, playouts, e_flash, w_flash = planted_differences()
    assert one_step > 0.7 and playouts > 0.9
    assert e_flash < 0.3 and w_flash < 0.1
    assert J.verdict(one_step, 0.01)["verdict"] == "choice"
    assert J.verdict(-one_step, 0.01)["verdict"] == "pick"
