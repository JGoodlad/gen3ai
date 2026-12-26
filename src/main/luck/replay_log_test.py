"""The plain-log event list (:mod:`main.luck.replay_log`): what it lists, and that it never calls itself luck."""
from __future__ import annotations

from main.luck import replay_log as RL

LOG = """|player|p1|Alice|1|1400
|player|p2|Opponent|2|1300
|start
|turn|1
|move|p1a: Raikou|Thunderbolt|p2a: Registeel
|-crit|p2a: Registeel
|-damage|p2a: Registeel|10/100
|move|p2a: Registeel|Meteor Mash|p1a: Raikou|[miss]
|-miss|p2a: Registeel|p1a: Raikou
|turn|2
#removed chat
|cant|p1a: Raikou|par
|move|p2a: Registeel|Body Slam|p1a: Raikou
|-damage|p1a: Raikou|50/100
|-status|p1a: Raikou|par
|turn|3
|move|p1a: Raikou|Thunder Wave|p2a: Registeel
|-status|p2a: Registeel|par
|-curestatus|p1a: Raikou|slp|[msg]
|win|Alice
""".splitlines()


def test_the_chance_events_are_listed_by_turn_with_who_they_went_for():
    ev = RL.events(LOG, side="p1")
    got = [(e["turn"], e["text"], e["you"]) for e in ev]
    assert got == [
        (1, "Raikou's Thunderbolt was a critical hit on Registeel", True),
        (1, "Registeel's Meteor Mash missed", True),
        (2, "Raikou was fully paralysed", False),
        (2, "Raikou was paralysed by Registeel's Body Slam (a side effect)", False),
        (3, "Raikou woke up", True),
    ], "a status move's own effect (Thunder Wave) is not a chance event"


def test_the_record_says_it_is_not_a_luck_figure(tmp_path):
    p = tmp_path / "r.log"
    p.write_text("\n".join(LOG))
    rec = RL.read(str(p), "p1")
    assert rec["is_luck_figure"] is False and rec["winner"] == "Alice" and rec["turns"] == 3
    assert "luck" not in {k for k in rec if k not in ("is_luck_figure",)}
    txt = RL.text(rec)
    assert "not a luck figure" in txt and "[for you]" in txt and "damage rolls" in txt
