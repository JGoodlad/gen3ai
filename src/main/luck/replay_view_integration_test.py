"""``replay_view`` and ``picks`` through the real simulator, on planted games written out as a player's own replay:
the requests come back byte for byte, a line the simulator does not print stops the rebuild and is named, and the
choice table has one row a decision with the game's own choices, estimates and what the opponent was seen to do."""
from __future__ import annotations

import numpy as np
import pytest

from main.luck import game as G
from main.luck import picks as PK
from main.luck import planted as P
from main.luck import replay_view as RV

pytestmark = [pytest.mark.sim]


def _as_replay(g: G.Game, path) -> None:
    """The game as a player's own replay: its exact HP, clock lines, ``#removed`` markers, an escaped slash and no
    request."""
    with open(path, "w") as f:
        f.write("#removed join\n")
        for ln in g.info.lines:
            if ln.startswith("|request|"):
                continue
            if ln.startswith("|t:|"):
                ln = "|t:|1700000000"
            f.write(ln.replace("/", "\\/") + "\n")
            if ln.startswith("|turn|"):
                f.write("#removed timer\n")


def test_a_players_replay_gets_its_requests_back_byte_for_byte(tmp_path):
    """``replay_view.rebuild``: a planted game written as a player's own replay (its exact HP, the opponent's in
    percent, clock lines, ``#removed`` markers, an escaped slash, no request) comes back with every request the
    simulator shipped, every command, and the same steps; the frames read off it are the game's own rows."""
    g = G.from_log(P.build("early_wake"), "p1")
    path = tmp_path / "replay.log"
    _as_replay(g, path)
    assert RV.viewer_side(RV.read_log(str(path))) == "p1"
    rb = RV.rebuild(str(path), g.info.team)
    assert rb.stop is None and rb.game.info.lines == g.info.lines
    # Milotic wakes, moves first and knocks Breloom out: Breloom's last choice never executed, so no line shows it and
    # a stand-in (its first move that reproduces the lines) is in the commands, marked
    last = len(g.steps) - 1
    assert not any(ln.startswith("|move|p1a: Breloom") for s in g.steps[last].writes for ln in g.segments[s])
    assert rb.unseen_own == [last] and rb.game.info.cmds[:last] == g.info.cmds[:last]
    assert [(s.k, s.writes, s.ends) for s in rb.game.steps] == [(s.k, s.writes, s.ends) for s in g.steps]
    assert rb.game.result == g.result and any("REBUILT" in n for n in rb.notes)
    fr = RV.frames(rb)
    assert len(fr) == len(g.steps) and all(np.array_equal(f["row"], g.rows[i]) for i, f in enumerate(fr))
    assert all(np.array_equal(f["mask"], g.masks[i]) for i, f in enumerate(fr))


def test_a_line_the_simulator_does_not_print_stops_the_rebuild_and_is_named(tmp_path):
    """No world prints the line, so the search always spends its whole budget: 4 steps say what 40 did, at a tenth of
    the time. The control: the same log WITHOUT the line rebuilds to its end on that budget, so the line stops it."""
    g = G.from_log(P.build("harmless_crit"), "p1")
    path = tmp_path / "replay.log"
    lines = [ln for ln in g.info.lines if not ln.startswith("|request|")]
    from main.value_search.honest_inc import HonestIncSampler

    def rebuilt() -> RV.Rebuilt:
        path.write_text("\n".join(lines) + "\n")
        return RV.rebuild(str(path), g.info.team, sampler=HonestIncSampler(playout_check=False, max_steps=4))

    control = rebuilt()
    assert control.stop is None and control.game.info.lines == g.info.lines and control.game.result == g.result
    at = max(i for i, ln in enumerate(lines) if ln.startswith("|move|p2a: Milotic"))
    unknown = "|-activate|p2a: Milotic|ability: Something New"
    lines.insert(at + 1, unknown)
    rb = rebuilt()
    assert rb.stop is not None and rb.stop["turn"] == 1
    assert rb.stop["game_line"] == unknown and rb.stop["simulator_line"].startswith("|-damage|p1a: Jolteon|")
    assert rb.game.result is None and rb.game.ended_by == "open", "nothing after the line is read"
    assert len(rb.game.steps) == 1 and rb.game.steps[0].cmd is None


class _StubPanel:
    """A panel that knows nothing: the first legal action is its pick, every position is worth 0.5."""

    def read(self, row, mask, tokens):
        legal = sorted(i for i in tokens if mask[i] == 1)
        pick = [{"token": tokens[i], "p": (0.6 if n == 0 else 0.4 / max(1, len(legal) - 1))} for n, i in enumerate(legal)]
        return {"win": 0.5, "pick": pick, "theirs": [{"kind": "move", "label": "Surf", "p": 0.7},
                                                     {"kind": "move", "label": "Recover", "p": 0.3}],
                "theirs_move_share": 1.0, "their_active": {"species": "Milotic"}}


def test_the_choice_table_has_one_row_a_decision_and_no_verdict(tmp_path):
    g = G.from_log(P.build("free_choice"), "p1")
    path = tmp_path / "replay.log"
    _as_replay(g, path)
    rb = RV.rebuild(str(path), g.info.team)
    assert rb.stop is None and rb.unseen_own == []
    rows = PK.decision_table(rb.game, RV.frames(rb), _StubPanel(), unseen_own=rb.unseen_own)
    assert [(r["decision"], r["turn"], r["choice"]) for r in rows] == [(0, 1, "move thunderbolt"), (1, 2, "move thunderbolt")]
    first, last = rows
    assert first["pick"] == "move thunderbolt" and first["agreed"] and first["odds_for_choice"] == 0.6
    assert [o["action"] for o in first["odds"]] == ["move thunderbolt", "move agility"]
    assert first["win_before"] == 0.5 and first["win_after"] == 0.5, "the next decision's estimate"
    assert last["win_after"] == 1.0, "the game's result after the last decision of a game played out"
    assert first["they_did"] == "move surf" and first["expected_of_them"][0] == {"action": "Surf", "p": 0.7}
    assert first["left"] == {"ours": 1, "theirs": 1, "theirs_seen": 1} and first["kind"] == "move or switch"
    assert first["position"]["ours"]["species"] == "Jolteon" and first["position"]["theirs"]["species"] == "Milotic"
    assert all(r["rebuilt"] and r["choice_seen"] and r["flags"] == [] for r in rows)
    assert not any(k in r for r in rows for k in ("verdict", "better", "mistake")), "the network's numbers, no verdict"
