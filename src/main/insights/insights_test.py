"""``python -m main.insights`` on games this file writes itself (the add-on's format, through its saver): the fact sheet,
the checker's refusals, the register's derived counts, and the pipeline's steps read back from the files alone."""
import json
import stat
from pathlib import Path
from typing import Any, Dict, List

import pytest

from main.assist import games as V
from main.assist.games_test import GAME, OTHER, Game, mon, readers  # noqa: F401  (readers: the autouse fixture the games need)
from main.insights import __main__ as M
from main.insights import facts as F
from main.insights import one_game
from main.insights import pipeline as P
from main.insights import register as R
from main.insights import review as W
from main.insights import store

SWITCH = [("switch", "skarmory", "Switch to Skarmory", 0.6), ("move", "surf", "Surf", 0.3), ("other_move", "", "Any other move", 0.1)]


def play(games: Path, gid: str = GAME, t: int = 1_798_000_000_000) -> None:
    """Four turns: a different choice and a swing; the same choice; a choice that could not work by rule; the same again."""
    g = Game(games, gid, t=t)
    g.ask("move thunderbolt", 0.60, mon("Suicune"), intent=SWITCH, probs={"move thunderbolt": 0.8, "move toxic": 0.1995, "move leechseed": 0.0005})
    g.play("move toxic", "|move|p2a: Suicune|Protect|p2a: Suicune", "|move|p1a: Zapdos|Toxic|p2a: Suicune", "|-activate|p2a: Suicune|Protect")
    g.ask("move thunderbolt", 0.42, mon("Swampert", 55, "PAR"), intent=SWITCH)
    g.play("move thunderbolt", "|move|p1a: Zapdos|Thunderbolt|p2a: Swampert", "|move|p2a: Swampert|Surf|p1a: Zapdos")
    g.ask("move thunderbolt", 0.45, mon("Swampert", 55, "PAR"), intent=SWITCH, probs={"move thunderbolt": 0.973, "move toxic": 0.027})
    g.play("move toxic", "|move|p1a: Zapdos|Toxic|p2a: Swampert", "|-fail|p2a: Swampert", "|move|p2a: Swampert|Surf|p1a: Zapdos")
    g.ask("move thunderbolt", 0.47, mon("Swampert", 30, "PAR"), intent=SWITCH)
    g.play("move thunderbolt", "|switch|p2a: Skarmory|Skarmory|100/100", "|move|p1a: Zapdos|Thunderbolt|p2a: Skarmory")
    g.end()


def run(capsys: Any, root: Path, games: Path, *argv: Any, code: int = 0) -> str:
    got = M.main([str(x) for x in argv] + ["--root", str(root), "--games", str(games)])
    out = capsys.readouterr()
    assert got == code, out.err + out.out
    return out.out + out.err


@pytest.fixture()
def dirs(tmp_path: Path) -> Any:
    games, root = tmp_path / "games", tmp_path / "insights"
    games.mkdir()
    play(games)
    return root, games


def obs(**more: Any) -> Dict[str, Any]:
    return {"id": "o1", "turns": [1, 3], "kind": "status choice", "whose": "owner", "confidence": "low",
            "saw": "On both turns the pick was move thunderbolt (80.0%, then 97.3%) and the owner used move toxic; on turn 3 it failed.",
            "claim": "A made-up claim about this made-up game.", "for": "Zapdos in, both usable: the owner uses Toxic.",
            "against": "The same position: the owner attacks.", "test": "Find such positions in public games of 1500+ players.", **more}


def write_review(root: Path, one: List[Dict[str, Any]], two: Dict[str, Any], gid: str = GAME) -> None:
    ps = W.paths(root, gid)
    store.write_json(ps["pass1"], {"schema": W.PASS1, "game": gid, "reviewer": "a test", "prompt_sha256": W.prompt_sha256(), "observations": one})
    store.write_json(ps["pass2"], {"schema": W.PASS2, "game": gid, **two})


NEW = {"links": [{"observation": "o1", "new_pattern": {"id": "made-up-one", "title": "A made-up pattern"}}], "against": [], "question": None}


def refusals(root: Path, gid: str = GAME) -> List[str]:
    return [r["why"] for r in W.check(root, gid)["refused"]]


# -- facts -----------------------------------------------------------------------------------------------------------------
def test_the_fact_sheet_holds_every_decision_and_every_number_its_text_prints(dirs, capsys):
    root, games = dirs
    said = run(capsys, root, games, "facts")
    assert GAME in said and "4 decisions, 2 different" in said
    f = F.read(root, GAME)
    text = F.paths(root, GAME)[1].read_text()
    assert f["counts"] == {"decisions": 4, "with_your_choice": 4, "same": 2, "different": 2, "different_with_the_pick_on_screen": 2, "not_seen": 0,
                           "could_not_work_by_rule": 1, "bets_on_a_switch": 0, "not_checked_by_rule": 0}
    one, two, three, four = f["decisions"]
    assert (one["choice"], one["pick"], one["agreed"], one["choice_class"], one["pick_class"]) == ("move toxic", "move thunderbolt", False, "status", "attack")
    assert one["options"] == [{"action": "move thunderbolt", "p": 0.8}, {"action": "move toxic", "p": 0.1995}] and one["options_not_listed"] == 1
    assert one["legal"] == ["move thunderbolt", "move toxic", "move leechseed"], "a filter asks about every legal option, also one the text only counts"
    assert (one["they_did"], one["they_did_named"], one["they_did_p"]) == ("used Protect", False, 0.1) and four["they_did_named"] is True and four["they_did_p"] == 0.6
    assert one["expected_switch"] == 0.6 and one["left"] == {"ours": 6, "theirs": 6, "theirs_seen": 1} and one["phase"] == "early"
    assert one["fainted"] == {"ours": [], "theirs": []} and one["their_set"] is None, "the test's panel view holds no sets"
    assert three["by_rule"][0]["why"] == "Swampert was already paralysed" and three["failed"] == "it failed" and not two["by_rule"]
    assert [s["turn"] for s in f["swings"]] == [1] and f["differences_by_kind"] == [{"kind": "you status, the model attack", "turns": [1, 3]}]
    assert f["header"]["their_seen"] == ["Swampert", "Skarmory"] and f["header"]["our_team"] == ["Zapdos", "Skarmory"] and f["worth_a_review"]
    for part in ("[turn 1]", "you: move toxic (the model gave it 20.0%) DIFFERENT; the pick had been on screen 1.5 s", "win estimate 60.0%, then 42.0% (-18.0)",
                 "SAME: move thunderbolt 90.0%", "by rule, could not work (owner: move toxic): Swampert was already paralysed",
                 "they used Protect (not one of the model's named guesses; all its unnamed ones together had 10.0%)", "they switched to Skarmory (the model had given that 60.0%)",
                 "not on this sheet: luck (no luck.json beside the game yet)", "none has passed its test, so NO choice on this sheet is known to be right or wrong"):
        assert part in text, part
    blocks = F.text_blocks(f)
    assert set(blocks) == {"game", "1", "2", "3", "4"} and all(sorted(set(F.numbers_in(body))) == f["numbers"][k] for k, body in blocks.items())
    assert {"80.0%", "20.0%", "-18.0", "1.5"} <= set(f["numbers"]["1"]) and "97.3%" in f["numbers"]["3"] and "97.3%" not in f["numbers"]["1"]
    assert F.allowed(f, [1, 3]) >= {"1", "3", "2", "97.3%", "80.0%"} and "45.0%" not in F.allowed(f, [1])


def test_a_number_is_read_as_written_and_never_out_of_a_name_or_an_id(tmp_path):
    assert F.numbers_in("12.3% then +4.5, −6.7 and 89% of 404; turn 3.") == ["12.3%", "+4.5", "-6.7", "89%", "404", "3"]
    assert F.numbers_in("Porygon2 in game 0123456789abcdef0123, c0ffee12, between 40-45% on 2031-02-03 at 04:05") == ["40", "45%", "2031", "02", "03", "04"], "a refusal too many is the safe side"


def test_the_files_beside_the_game_reach_the_sheet_and_a_verdict_only_from_a_judge_that_passed(dirs, capsys):
    root, games = dirs
    run(capsys, root, games, "facts")
    before = F.read(root, GAME)
    rq = [d["rqid"] for d in before["decisions"]]
    (games / f"{GAME}.luck.json").write_text(json.dumps({
        "schema": "gen3_luck_v1", "ended_by": "played", "hidden_sets": True, "steps_covered": 4, "steps_total": 4,
        "headline": {"points": 7, "low": -8, "high": 22, "word": "a made-up word", "clear_of_zero": False},
        "ledger": {"start": 0.6, "luck": -0.118, "follow_up": 0.0, "remainder": 0.2, "end": 1.0, "end_is": "the result"},
        "top_events": [{"turn": 1, "name": "their Protect", "odds": 0.25, "credit": -0.09, "se": 0.01}]}))
    (games / f"{GAME}.expect.json").write_text(json.dumps({"schema": "gen3_expect_v1", "game": GAME, "decisions": [
        {"rqid": rq[0], "turn": 1, "now": 0.6, "next": 0.42, "e_pick": 0.61, "e_choice": 0.55, "drift": 0.01, "choice": -0.06, "their_choice": -0.08, "dice": -0.05, "se_choice": 0.01, "states": 6},
        {"rqid": rq[2], "turn": 3, "now": 0.45, "next": 0.47, "drift": 0.0, "choice": -0.02, "their_choice": None, "dice": None, "their_choice_and_dice": 0.04},
        {"rqid": rq[1], "turn": 2, "skipped": "no state offers it"}]}))
    judge = {"schema": "gen3_judge_v1", "game": GAME, "judges": {"expect": {"test_passed": False, "test": None}},
             "decisions": [{"rqid": rq[0], "turn": 1, "judge": "expect", "verdict": "pick", "delta": -0.06, "low": -0.09, "high": -0.03}]}
    (games / f"{GAME}.judge.json").write_text(json.dumps(judge))
    assert "1 game: facts" in run(capsys, root, games, "pending"), "new files beside a game make its sheet old"
    run(capsys, root, games, "facts")
    f, text = F.read(root, GAME), F.paths(root, GAME)[1].read_text()
    for part in ("luck: +7 points (from -8 to +22), \"a made-up word\", not clear of zero", "dice, turn 1: their Protect (odds 25.0%, raw size, before the report's correction, -9.0)",
                 "split of the change: your choice -6.0, their choice -8.0, dice -5.0, the estimate's own drift +1.0", "their choice and the dice together +4.0",
                 "not on this sheet: judge (no judge has passed its test)"):
        assert part in text, part
    assert f["decisions"][1]["split"] is None and f["decisions"][0]["verdict"] is None and "judge expect" not in text
    assert W.verdict_words("Toxic was a mistake.", f) and not W.judged(f, [1])
    judge["judges"]["expect"]["test_passed"] = True
    (games / f"{GAME}.judge.json").write_text(json.dumps(judge))
    run(capsys, root, games, "facts")
    f, text = F.read(root, GAME), F.paths(root, GAME)[1].read_text()
    assert f["decisions"][0]["verdict"]["verdict"] == "pick" and "judge expect (its test passed): pick, -6.0 (from -9.0 to -3.0)" in text and f["judges_passed"] == ["expect"]
    assert W.judged(f, [1]) and not W.judged(f, [1, 3]), "a verdict may be quoted only where every turn named has one"
    (games / f"{GAME}.luck.json").write_text(json.dumps({"schema": "gen3_luck_v1", "steps": [], "left_out": [{"k": 0, "why": "no state could be built"}]}))
    run(capsys, root, games, "facts")
    assert "not on this sheet: luck (the luck report scored no step (no state could be built))" in F.paths(root, GAME)[1].read_text()


def test_everything_is_written_private_and_nothing_into_the_games_folder(dirs, capsys):
    root, games = dirs
    was = sorted(p.name for p in games.iterdir())
    run(capsys, root, games, "facts")
    run(capsys, root, games, "pending")
    assert sorted(p.name for p in games.iterdir()) == was
    assert all(stat.S_IMODE(p.stat().st_mode) == (0o700 if p.is_dir() else 0o600) for p in [root, *root.rglob("*")])


# -- the checker -----------------------------------------------------------------------------------------------------------
def test_a_review_whose_numbers_are_on_the_sheet_is_taken_and_one_that_is_not_is_refused(dirs, capsys):
    root, games = dirs
    run(capsys, root, games, "facts")
    write_review(root, [obs()], NEW)
    assert "REFUSED" in run(capsys, root, games, "check", GAME, code=1), "pass one was never closed: `patterns` was not run"
    assert "no open pattern" in run(capsys, root, games, "patterns", GAME)
    assert "the review is taken" in run(capsys, root, games, "check", GAME)
    for change, why in (
            ({"saw": "The pick was move thunderbolt at about 80% on turn 1."}, "saw quotes 80%, which the sheet does not print for turns 1, 3 or for the game"),
            ({"saw": "The pick had 97.3%.", "turns": [1]}, "saw quotes 97.3%, which the sheet does not print for turns 1 or for the game"),
            ({"saw": "The owner used Toxic on 444 turns."}, "saw quotes 444, which"),
            ({"turns": [1, 9]}, "the game has no decision on turn 9"),
            ({"turns": []}, "turns is a list of turn numbers, at least one"),
            ({"kind": "vibes"}, "kind 'vibes' is not one of the register's"),
            ({"kind": "other"}, "kind other needs proposed_kind"),
            ({"kind": "other", "proposed_kind": "X: too short a name"}, "kind other needs proposed_kind"),
            ({"whose": "nobody"}, "whose is one of: owner, model, opponent, panel"),
            ({"confidence": "certain"}, "confidence is one of: low, medium, high"),
            ({"against": " "}, "it does not say: against"),
            ({"against": "Zapdos in, both usable: the owner uses Toxic."}, "the claim could not be false"),
            ({"saw": "Toxic on turn 3 was a mistake."}, "\"mistake\" says a choice was right or wrong"),
            ({"claim": "The owner should have attacked."}, "\"should have\" says a choice was right or wrong"),
            ({"bet_on": "luck"}, "bet_on is switch or stay"),
            ({"extra": 1}, "it holds what an observation has no place for: extra")):
        write_review(root, [obs(**change)], NEW)
        got = refusals(root)
        assert len(got) == 1 and why in got[0], (change, got)
    write_review(root, [obs(), obs()], NEW)
    assert any("an id of its own" in r for r in refusals(root))
    ps = W.paths(root, GAME)
    store.write_json(ps["pass1"], {**store.read_json(ps["pass1"]), "observations": [obs()], "prompt_sha256": "the latest"})
    assert any("prompt_sha256 is not a hash" in r for r in refusals(root))
    store.write_json(ps["pass1"], {**store.read_json(ps["pass1"]), "prompt_sha256": "0" * 64})
    W.open_pass_two(root, GAME, reopen=True)
    c = W.check(root, GAME)
    assert c["ok"] and c["warnings"] == ["pass one followed an older review prompt than this checkout's"], "a review written by an older prompt stays a review"
    ps["pass1"].write_text("{")
    assert "it is not JSON" in refusals(root)[0]


def test_the_owner_s_own_words_may_be_quoted_and_a_two_turn_count_is_a_number_of_the_review(dirs, capsys):
    root, games = dirs
    (games / V.NOTES).write_text(json.dumps({GAME: {"note": "the owner, after the game: \"a made-up note - this was 1 suboptimal turn of a test\""}}))
    run(capsys, root, games, "facts")
    f = F.read(root, GAME)
    assert not W.verdict_words("The owner wrote \"this was 1 suboptimal turn of a test\" of turn 3.", f)
    assert W.verdict_words("A suboptimal turn 3, and \"clearly a blunder\" too.", f) == ["suboptimal", "blunder"], "only what the owner said is let through"
    write_review(root, [obs(saw="On 2 turns the owner used move toxic where the pick was move thunderbolt; the owner wrote \"a made-up note\".")], NEW)
    assert W.check_pass1(store.read_json(W.paths(root, GAME)["pass1"]), f, R.KINDS) == []


def test_pass_one_is_closed_once_the_register_was_shown(dirs, capsys):
    root, games = dirs
    run(capsys, root, games, "facts")
    write_review(root, [obs(saw="The pick was at 99%.")], NEW)
    assert "saw quotes 99%" in run(capsys, root, games, "patterns", GAME, code=1) and not W.paths(root, GAME)["opened"].exists(), "a pass one that does not stand is not shown the register"
    write_review(root, [obs()], NEW)
    run(capsys, root, games, "patterns", GAME)
    write_review(root, [obs(confidence="high")], NEW)
    assert "pass one has changed since" in run(capsys, root, games, "patterns", GAME, code=1)
    assert "it changed after the register was shown" in run(capsys, root, games, "check", GAME, code=1)
    run(capsys, root, games, "patterns", GAME, "--reopen")
    assert store.read_json(W.paths(root, GAME)["opened"])["blind"] is False and "the review is taken" in run(capsys, root, games, "check", GAME)


def test_pass_two_links_every_observation_names_real_patterns_and_asks_one_question_about_a_surprising_turn(dirs, capsys):
    root, games = dirs
    run(capsys, root, games, "facts")
    R.append(root, [{"ev": "pattern", "id": "old-one", "title": "An older pattern", "kind": "status choice", "whose": "owner", "claim": "c", "for": "f", "against": "a", "test": "t",
                     "conditions": {"spikes_down": "our Spikes are on their side"}},
                    {"ev": "pattern", "id": "gone", "title": "Dropped", "kind": "clocks", "whose": "model", "claim": "c", "for": "f", "against": "a", "test": "t"},
                    {"ev": "state", "pattern": "gone", "to": "dropped", "reason": "a test"}], "a test")
    write_review(root, [obs()], NEW)
    shown = run(capsys, root, games, "patterns", GAME)
    assert "old-one" in shown and "condition spikes_down: our Spikes are on their side" in shown and "gone" not in shown
    R.append(root, [{"ev": "pattern", "id": "model-side", "title": "A pattern of the model's", "kind": "clocks", "whose": "model", "claim": "c", "for": "f", "against": "a", "test": "t"},
                    {"ev": "pattern", "id": "seen-once", "title": "Noticed in one game", "kind": "clocks", "whose": "model", "claim": "c", "for": "its text for", "against": "a", "test": "t"},
                    {"ev": "attach", "pattern": "seen-once", "stance": "for", "source": "a review", "game": OTHER, "turns": [2]},
                    {"ev": "state", "pattern": "model-side", "to": "worth testing", "reason": "a test"}, {"ev": "state", "pattern": "old-one", "to": "worth testing", "reason": "a test"}], "a test")
    good = {"links": [{"observation": "o1", "pattern": "old-one", "stance": "for", "turns": [3], "conditions": {"spikes_down": False}}],
            "for": [{"pattern": "old-one", "turns": [1], "saw": "The owner used move toxic (20.0%).", "conditions": {"spikes_down": None}}],
            "against": [{"pattern": "old-one", "turns": [2], "saw": "Thunderbolt was the pick at 90.0% and the owner used it."}],
            "no_occasion": ["model-side"], "question": {"turn": 3, "observation": "o1", "text": "What did you expect Swampert to do on turn 3?"}}
    write_review(root, [obs()], good)
    assert refusals(root) == [], "model-side was added after the register was shown, so this review need not speak of it; it may"
    shown = run(capsys, root, games, "patterns", GAME, "--reopen")
    assert "A. THE 2 ESTABLISHED PATTERNS" in shown and "B. NOTICED IN ONE GAME ONLY (1)" in shown and "seen-once  (model's) Noticed in one game\n    counts for: its text for" in shown
    assert store.read_json(W.paths(root, GAME)["opened"])["shown"] == ["model-side", "old-one"], "a pattern noticed in one game is listed to link to, not to be accounted for"
    for change, why in (({"no_occasion": []}, "it does not say what this game held for: model-side (each open pattern goes in a link, under for or against, or in no_occasion)"),
                        ({"no_occasion": ["model-side", "old-one"]}, "old-one is counted above and also listed as having no occasion"),
                        ({"no_occasion": ["model-side", "gone"]}, "'gone' is not an open pattern"),
                        ({"links": [{"observation": "o1", "pattern": "old-one", "stance": "for", "turns": [2]}]}, "its turns are some of the observation's own turns"),
                        ({"for": [{"pattern": "old-one", "turns": [1], "saw": "The owner used move toxic (21%)."}]}, "saw quotes 21%"),
                        ({"for": [{"pattern": "old-one", "turns": [1], "saw": "x", "conditions": {"band": True}}]}, "conditions holds true, false or null")):
        write_review(root, [obs()], {**good, **change})
        got = refusals(root)
        assert len(got) == 1 and why in got[0], (change, got)
    write_review(root, [obs()], {**good, "links": [{"observation": "o1", "pattern": "model-side", "stance": "for"}], "for": [], "against": [], "no_occasion": ["old-one"]})
    c = W.check(root, GAME)
    assert c["ok"] and c["warnings"] == ["o1 is the owner's and model-side is the model's: its turns count there all the same"]
    write_review(root, [obs()], good)
    for change, why in (
            ({"links": []}, "pass two does not link it"),
            ({"links": [{"observation": "o9", "pattern": "old-one", "stance": "for"}]}, "a link names one observation of pass one"),
            ({"links": [{"observation": "o1", "pattern": "gone", "stance": "for"}]}, "the register has no open pattern 'gone'"),
            ({"links": [{"observation": "o1", "pattern": "old-one", "stance": "maybe"}]}, "stance is for or against"),
            ({"links": [{"observation": "o1", "pattern": "old-one", "stance": "for", "conditions": {"band": True}}]}, "conditions holds true, false or null for the conditions of old-one: spikes_down"),
            ({"links": [{"observation": "o1", "pattern": "old-one", "stance": "for", "new_pattern": {"id": "x", "title": "X"}}]}, "one of the two"),
            ({"links": [{"observation": "o1", "new_pattern": {"id": "old-one", "title": "Again"}}]}, "the id old-one is taken by another pattern: link to it with \"pattern\""),
            ({"links": [{"observation": "o1", "new_pattern": {"id": "Not A Slug", "title": "X"}}]}, "new_pattern is {id: lower-case-words-with-hyphens"),
            ({"against": [{"pattern": "old-one", "turns": [2], "saw": "The pick was at 91%."}]}, "saw quotes 91%"),
            ({"against": [{"pattern": "nope", "turns": [2], "saw": "x"}]}, "it names an open pattern"),
            ({"question": {"turn": 2, "text": "What did you expect on turn 2?"}}, "turn 2 is not a surprising one"),
            ({"question": {"turn": 3, "text": "Tell me about turn 3."}}, "a question is {turn, text ending in a question mark"),
            ({"question": {"turn": 3, "text": "Was Toxic the wrong choice on turn 3?"}}, "ask what they expected, not whether it was right"),
            ({"question": {"turn": 3, "text": "Why Toxic at 12% on turn 3?"}}, "it quotes 12%"),
            ({"question": {"turn": 3, "text": "Why " + "so " * 90 + "long?"}}, "one short question")):
        write_review(root, [obs()], {**good, **change})
        got = refusals(root)
        assert why in got[0] and len(got) == (2 if "o9" in str(change) else 1), (change, got)   # (o9: the link is refused, and o1 is then linked by nothing)
    assert W.surprising(F.read(root, GAME)) == [1, 3]


# -- the register ----------------------------------------------------------------------------------------------------------
PATTERN = {"ev": "pattern", "id": "seed-bet", "title": "Leech Seed as a bet on a switch", "kind": "bet on their action", "whose": "owner", "claim": "c", "for": "f", "against": "a", "test": "t",
           "conditions": {"spikes": "the fodder survives the Spikes", "band": "a Choice Band is about"}}


def attach(turns: List[int], stance: str = "for", game: str = GAME, **more: Any) -> Dict[str, Any]:
    return {"ev": "attach", "pattern": "seed-bet", "stance": stance, "source": "a test", "game": game, "turns": turns, "date": "2026-12-25", "model_sha256": "ab" * 32, **more}


def test_counts_are_derived_from_the_log_and_one_more_event_undoes_any_of_them(tmp_path):
    root = store.root(tmp_path / "r")
    R.append(root, [PATTERN, attach([10, 12, 13], came_off=[False, False, True], conditions={"spikes": True, "band": False}),
                    attach([12, 20], "against"), attach([4], game=OTHER, model_sha256="cd" * 32, date="2026-12-27", conditions={"spikes": False, "band": None}),
                    {"ev": "attach", "pattern": "seed-bet", "stance": "against", "source": "the audit, section 6", "note": "people do it 40%"}], "a test")
    p = R.view(R.load(root))["patterns"]["seed-bet"]
    assert p["counts"] == {"for": 4, "against": 1}, "turn 12 counts once, for the event that named it first; evidence from elsewhere is listed, not counted"
    assert (p["games"], p["first_seen"], p["last_seen"], p["came_off"]) == ([GAME, OTHER], "2026-12-25", "2026-12-27", {"came off": 1, "did not": 2})
    assert p["by_model"] == {"abababab": {"for": 3, "against": 1}, "cdcdcdcd": {"for": 1, "against": 0}}
    assert p["by_condition"]["spikes"] == {"yes": {"for": 3, "against": 0, "came off": 1, "did not": 2}, "no": {"for": 1, "against": 0, "came off": 0, "did not": 0}}
    assert p["by_condition"]["band"]["not known"]["for"] == 1 and [e["source"] for e in p["evidence"]] == ["the audit, section 6"]
    assert p["state"] == "noticed" and p["suggest"] == "worth testing", "three turns over two games"
    R.append(root, [{"ev": "retract", "target": 1, "reason": "the reviewer misread the turns"}], "a test")
    p = R.view(R.load(root))["patterns"]["seed-bet"]
    assert p["counts"] == {"for": 1, "against": 2} and p["came_off"] is None and p["suggest"] is None, "with the first event gone, turn 12 is the second one's"
    R.append(root, [attach([30, 31, 32], "against", OTHER)], "a test")
    assert R.view(R.load(root))["patterns"]["seed-bet"]["suggest"] == "dropping or rewording", "five turns against and fewer for"
    R.append(root, [{"ev": "retract", "target": len(R.load(root)) - 1, "reason": "only to show the suggestion"}], "a test")
    text = R.in_words(R.view(R.load(root)))
    assert "1 for, 2 against, over 2 games (first 2026-12-25, last 2026-12-27)" in text and "evidence against from elsewhere: the audit, section 6: people do it 40%" in text
    assert len((root / store.LOG).read_text().splitlines()) == 8 and stat.S_IMODE((root / store.LOG).stat().st_mode) == 0o600, "nothing is ever rewritten"


def test_states_merges_and_what_the_register_refuses(tmp_path):
    root = store.root(tmp_path / "r")
    R.append(root, [PATTERN, {**PATTERN, "id": "screen-turn-one", "title": "Light Screen on turn 1", "conditions": {}}, {**attach([1]), "pattern": "screen-turn-one"}, attach([9], "against")], "a test")

    def no(e: Dict[str, Any]) -> str:
        with pytest.raises(R.Refused) as exc:
            R.append(root, [e], "a test")
        return str(exc.value)
    assert "tested needs result" in no({"ev": "state", "pattern": "seed-bet", "to": "tested", "reason": "r"})
    assert "only a pattern tested true is proposed" in no({"ev": "state", "pattern": "seed-bet", "to": "proposed", "reason": "r"})
    assert "a state is one of" in no({"ev": "state", "pattern": "seed-bet", "to": "confirmed", "reason": "r"})
    assert "it needs reason" in no({"ev": "state", "pattern": "seed-bet", "to": "dropped"})
    assert "there is no pattern 'nope'" in no(attach([1]) | {"pattern": "nope"})
    assert "names a game (20 hex digits) AND its turns" in no({k: v for k, v in attach([1]).items() if k != "turns"})
    assert "this pattern has no condition 'weather'" in no(attach([1], conditions={"weather": True}))
    assert "came_off holds true or false for each turn" in no(attach([1, 2], came_off=[True]))
    assert "its id is taken" in no(PATTERN) and "what counts against must differ" in no({**PATTERN, "id": "x", "against": "f"})
    assert "kind is one of" in no({**PATTERN, "id": "x", "kind": "vibes"}) and "not an event of the register" in no({"ev": "delete", "pattern": "seed-bet"})
    assert "it holds what a state event has no place for: count" in no({"ev": "state", "pattern": "seed-bet", "to": "dropped", "reason": "r", "count": 9})
    assert "this game has its one question already" in (R.append(root, [{"ev": "question", "game": GAME, "turn": 3, "asked": "Why?"}], "t") and no({"ev": "question", "game": GAME, "turn": 4, "asked": "And?"}))
    assert "no question was asked" in no({"ev": "answer", "game": OTHER, "answer": "x"})
    R.append(root, [{"ev": "kind", "kind": "team building", "what": "what the six are"}, {**PATTERN, "id": "x", "kind": "team building"}], "a test")
    R.append(root, [{"ev": "state", "pattern": "seed-bet", "to": "worth testing", "reason": "the owner asked"},
                    {"ev": "state", "pattern": "seed-bet", "to": "tested", "reason": "the audit", "result": {"verdict": "true", "numbers": "60% against 30%", "where": "handoffs/x.md"}},
                    {"ev": "state", "pattern": "seed-bet", "to": "proposed", "reason": "a proposal page was written"},
                    {"ev": "merge", "pattern": "screen-turn-one", "into": "seed-bet", "reason": "the same thing"},
                    {"ev": "answer", "game": GAME, "answer": "I expected a switch"}], "a test")
    v = R.view(R.load(root))
    p = v["patterns"]["seed-bet"]
    assert (p["state"], p["result"]["verdict"], [h["to"] for h in p["history"]]) == ("proposed", "true", ["noticed", "worth testing", "tested", "proposed"])
    assert p["counts"] == {"for": 1, "against": 1} and v["patterns"]["screen-turn-one"]["merged_into"] == "seed-bet" and "screen-turn-one" not in R.open_patterns(v)
    assert "it was merged into seed-bet" in no({**attach([2]), "pattern": "screen-turn-one"})
    assert v["games"][GAME]["question"]["answer"] == "I expected a switch" and v["games"][GAME]["question"]["asked"] == "Why?"
    R.append(root, [{"ev": "reword", "pattern": "seed-bet", "for": "their active is asleep and they switch it out", "reason": "the first reviews read it too widely"}], "a test")
    p = R.view(R.load(root))["patterns"]["seed-bet"]
    assert p["for"] == "their active is asleep and they switch it out" and p["reworded"][0]["was"] == {"for": "f"} and p["counts"] == {"for": 1, "against": 1}, "what was attached stays"
    assert "reworded for (the first reviews read it too widely)" in R.in_words(R.view(R.load(root)), "seed-bet")
    assert "what counts against must differ" in no({"ev": "reword", "pattern": "seed-bet", "for": "a", "reason": "r"}) and "at least one of" in no({"ev": "reword", "pattern": "seed-bet", "reason": "r"})
    R.append(root, [{"ev": "reword", "pattern": "seed-bet", "conditions": {"already_boosted": "their active holds a boost"}, "reason": "a sub-case"}, attach([44], conditions={"already_boosted": True})], "a test")
    p = R.view(R.load(root))["patterns"]["seed-bet"]
    assert set(p["conditions"]) == {"spikes", "band", "already_boosted"} and p["by_condition"]["already_boosted"]["yes"]["for"] == 1 and p["counts"] == {"for": 2, "against": 1}
    R.append(root, [{"ev": "retract", "target": len(R.load(root)) - 1, "reason": "only to show the condition"}], "a test")
    assert "conditions holds each new condition's name" in no({"ev": "reword", "pattern": "seed-bet", "conditions": {"x": 3}, "reason": "r"})
    assert "has things attached to it" in no({"ev": "retract", "target": 0, "reason": "unmake the pattern"})
    merge = next(e["n"] for e in R.load(root) if e["ev"] == "merge")
    R.append(root, [{"ev": "retract", "target": merge, "reason": "they are two things"}], "a test")
    v = R.view(R.load(root))
    assert v["patterns"]["seed-bet"]["counts"] == {"for": 0, "against": 1} and v["patterns"]["screen-turn-one"]["counts"] == {"for": 1, "against": 0}
    assert "retracted already" in no({"ev": "retract", "target": merge, "reason": "again"}) and "cannot be retracted" in no({"ev": "retract", "target": len(R.load(root)) - 1, "reason": "x"})
    with pytest.raises(R.Refused):
        R.append(root, [{"ev": "state", "pattern": "x", "to": "dropped", "reason": "r"}, {"ev": "state", "pattern": "x", "to": "tested", "reason": "r"}], "a test")
    assert R.view(R.load(root))["patterns"]["x"]["state"] == "noticed", "a batch is added whole or not at all"


def test_a_filter_counts_occasions_and_hits_over_every_sheet(dirs, capsys):
    root, games = dirs
    play(games, OTHER, t=1_798_000_100_000)
    run(capsys, root, games, "facts")
    R.append(root, [PATTERN, {"ev": "filter", "pattern": "seed-bet", "occasion": {"our": "zapdos", "options_has": "toxic", "not_their_status": ["PSN", "TOX"]},
                              "hit": {"their_status": "par"}}], "a test")
    shown = run(capsys, root, games, "register", "show", "seed-bet")
    assert "by its filter over 2 fact sheets: it happened on 2 of 4 occasions" in shown
    R.append(root, [{"ev": "filter", "pattern": "seed-bet", "occasion": {"their": ["swampert"], "their_hp": {"below": 55}}, "hit": {"they_kind": "switch"}}], "a test")
    v = R.view(R.load(root), [F.read(root, g) for g in (GAME, OTHER)])
    assert v["patterns"]["seed-bet"]["by_filter"]["where"] == [{"game": GAME, "turn": 4, "hit": True}, {"game": OTHER, "turn": 4, "hit": True}], "55 is not below 55"
    for bad, why in (({"weather": "sand"}, "a filter cannot ask about 'weather'"), ({"their_hp": 50}, "their_hp takes {below: x}"), ({"options_has": ["toxic"]}, "takes one text")):
        with pytest.raises(R.Refused, match=why):
            R.append(root, [{"ev": "filter", "pattern": "seed-bet", "occasion": bad, "hit": {"agreed": True}}], "a test")
    assert not R.matches({"their_status": "PAR"}, R.row_of({"position": None})), "a fact that is not known never matches"


# -- the pipeline ----------------------------------------------------------------------------------------------------------
def test_a_game_goes_through_every_step_and_pending_reads_where_it_stands_from_the_files(dirs, capsys):
    root, games = dirs
    quiet = Game(games, OTHER, t=1_798_000_100_000)             # a second game in which nothing differs
    quiet.ask("move thunderbolt", 0.6, mon("Skarmory"), intent=SWITCH)
    quiet.play("move thunderbolt", "|move|p1a: Zapdos|Thunderbolt|p2a: Skarmory")
    quiet.end()
    Game(games, "c" * 20, where="demo").end()                  # on our own server: never the owner's
    (games / "battle-gen3ou-1.log").write_text("not ours")

    def step() -> Dict[str, str]:
        return {r["game"]: r["step"] for r in json.loads(run(capsys, root, games, "pending", "--json"))["games"]}
    assert step() == {GAME: "facts", OTHER: "facts"}
    assert "2 games: facts" in run(capsys, root, games, "pending")
    run(capsys, root, games, "facts")
    assert step() == {GAME: "review", OTHER: "skip"}
    assert "refused: skip needs --why" in run(capsys, root, games, "skip", OTHER[:6], code=2)
    run(capsys, root, games, "skip", OTHER[:6], "--why", "nothing to review")
    brief = run(capsys, root, games, "brief", GAME)
    assert f"goes ONLY under `{root / store.WORK}`" in brief and (root / store.WORK).is_dir()
    assert W.prompt_sha256() in brief and str(F.paths(root, GAME)[1]) in brief and "- `bet on their action`:" in brief and "main.insights patterns <id>" in brief
    write_review(root, [obs(bet_on="switch", kind="other", proposed_kind="Made Up Lore: what is made up")], {"links": []})
    W.paths(root, GAME)["pass2"].unlink()
    assert step()[GAME] == "pass two"
    run(capsys, root, games, "patterns", GAME)
    write_review(root, [obs(bet_on="switch", kind="other", proposed_kind="Made Up Lore: what is made up")],
                 {**NEW, "question": {"turn": 3, "observation": "o1", "text": "What did you expect Swampert to do?"}, "against": []})
    assert step()[GAME] == "check" and "refused" in run(capsys, root, games, "merge", GAME, code=2)
    run(capsys, root, games, "check", GAME)
    assert step()[GAME] == "merge"
    assert "1 attached, 1 new patterns, 1 question for the owner" in run(capsys, root, games, "merge", GAME, "--by", "a test")
    v = R.view(R.load(root))
    p = v["patterns"]["made-up-one"]
    assert p["kind"] == "made up lore" and v["kinds"]["made up lore"] == "what is made up", "the list of kinds grows by the kind a review proposes"
    assert p["counts"] == {"for": 2, "against": 0} and p["came_off"] == {"came off": 0, "did not": 2} and p["whose"] == "owner" and p["by_model"] == {"abababab": {"for": 2, "against": 0}}
    assert step() == {GAME: "summary", OTHER: "summary"}
    said = run(capsys, root, games, "summary", GAME, OTHER)
    for part in (f"Game {GAME[:8]}", "you chose as the model did on 2 of 4 decisions.", "By rule, 1 choice could not work on the Pokemon that was in (turn 3)",
                 "Noticed (nobody knows yet which choice was right): turns 1, 3: A made-up pattern", "One question (turn 3): What did you expect Swampert to do?",
                 "and 1 more, most of them leads noticed in one game only"):
        assert part in said, part
    assert len(said.splitlines()) <= 8, "one screen"
    mine, other = (one_game.path(root, g).read_text() for g in (GAME, OTHER))
    assert "A made-up pattern" in mine and "A made-up pattern" not in other and "1 of 1 decisions" in other, "each file is about its own game"
    run(capsys, root, games, "sent", GAME, OTHER)
    assert step() == {GAME: "answer", OTHER: "done"}
    assert "asked about turn 3: What did you expect Swampert to do?" in run(capsys, root, games, "pending")
    ask = games / f"{GAME}.ask.json"                          # (the add-on's look-back shows it at that choice: the format's section 7)
    third = F.read(root, GAME)["decisions"][2]["rqid"]
    assert json.loads(ask.read_text()) == {"id": f"{GAME}-t3", "rqid": third, "text": "What did you expect Swampert to do?"} and stat.S_IMODE(ask.stat().st_mode) == 0o600
    run(capsys, root, games, "answer", GAME, "I expected Skarmory to come in", "--reason", "a bet on a switch")
    assert not ask.exists(), "an answered question is no longer asked"
    q = R.view(R.load(root))["games"][GAME]["question"]
    assert (q["reason"], q["win"]) == ("a bet on a switch", 0.45), "the win estimate at the question's turn goes with the kind of reason"
    assert step() == {GAME: "done", OTHER: "done"} and "2 of 2 games done; nothing else is pending" in run(capsys, root, games, "pending")
    sheet = F.paths(root, GAME)[1].read_text()
    assert "asked of the owner about turn 3: \"What did you expect Swampert to do?\" The answer: \"I expected Skarmory to come in\" (the kind of reason: a bet on a switch; the win estimate then: 45.0%)" in sheet
    week = run(capsys, root, games, "weekly")
    assert "1 games reviewed, 1 skipped; 1 new patterns; 1 things attached" in week and "New kinds of observation: made up lore" in week and "  a bet on a switch: 1 (45.0%)" in week and "noticed (1):" in week and "A made-up pattern (owner's): 2 for, 0 against over 1 games" in week
    assert "no finished public game" in run(capsys, root, games, "check", "ffff", code=2)
    assert len(P.owner_games(games)) == 2


def test_an_answer_typed_in_the_look_back_reaches_the_register_with_the_next_facts(dirs, capsys):
    """The saved-games format, section 7: a ``note`` after the end with ``why: "answer"`` and the question it answers."""
    root, games = dirs
    run(capsys, root, games, "facts")
    R.append(root, [{"ev": "question", "game": GAME, "turn": 3, "asked": "What did you expect?"}, {"ev": "merged", "game": GAME}, {"ev": "sent", "game": GAME}], "a test")
    assert P.sync_asks(root, games) == [] and (games / f"{GAME}.ask.json").exists()
    g = Game(games, "f" * 20)                                   # (a writer for the pieces that follow the game's end)
    path = next(p for p in games.iterdir() if p.name.startswith(GAME) and "ask" not in p.name)
    whole = V.read(path)
    rq = F.read(root, GAME)["decisions"][2]["rqid"]
    g.saver, g.game, g.piece, g.prev, g.seq, g.ev = g.saver, GAME, len(whole["pieces"]), whole["pieces"][-1]["sha256"], whole["events"][-1]["seq"] + 1, []
    for text, asked in (("something else", {"id": "another-question", "text": "?"}), ("a first try", {"id": f"{GAME}-t3", "text": "What did you expect?"}),
                        ("I expected Skarmory to come in", {"id": f"{GAME}-t3", "text": "What did you expect?"})):
        g.add("note", on="decision", rqid=rq, turn=3, text=text, why="answer", asked=asked)
        g.send()
    assert "1 closed game has new files beside it" in run(capsys, root, games, "pending")
    run(capsys, root, games, "facts")
    q = R.view(R.load(root))["games"][GAME]["question"]
    assert q["answer"] == "I expected Skarmory to come in" and not (games / f"{GAME}.ask.json").exists(), "the last answer to OUR question counts"
    assert "The answer: \"I expected Skarmory to come in\"" in F.paths(root, GAME)[1].read_text()
    assert json.loads(run(capsys, root, games, "pending", "--json"))["games"][0]["step"] == "done"


def test_two_sessions_adding_at_once_never_share_an_event_number(tmp_path):
    """The register's numbers are its lines: the operator and a worker both add to it."""
    import multiprocessing
    root = store.root(tmp_path / "r")
    R.append(root, [PATTERN], "a test")
    ctx = multiprocessing.get_context("fork")
    workers = [ctx.Process(target=_add_many, args=(root, i)) for i in range(4)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(60)
    log = R.load(root)
    assert [e["n"] for e in log] == list(range(1 + 4 * 25)) and all(w.exitcode == 0 for w in workers)
    assert R.view(log)["patterns"]["seed-bet"]["counts"] == {"for": 100, "against": 0}


def _add_many(root: Path, who: int) -> None:
    for t in range(25):
        R.append(root, [attach([who * 100 + t])], f"session {who}")


def test_a_reviewer_of_several_games_proposes_a_pattern_once_and_links_it_in_the_others(dirs, capsys):
    root, games = dirs
    play(games, OTHER, t=1_798_000_100_000)
    run(capsys, root, games, "facts")
    for gid in (GAME, OTHER):                                  # pass one for both games, then the register for both: as the brief says
        write_review(root, [obs()], NEW, gid)
    for gid in (GAME, OTHER):
        run(capsys, root, games, "patterns", gid)
        run(capsys, root, games, "check", gid)
    assert "1 attached, 1 new patterns" in run(capsys, root, games, "merge", GAME)
    assert "the review is taken" in run(capsys, root, games, "check", OTHER), "the pattern exists now, under the title this review gives it"
    assert "1 attached, 0 new patterns" in run(capsys, root, games, "merge", OTHER)
    p = R.view(R.load(root))["patterns"]["made-up-one"]
    assert p["counts"] == {"for": 4, "against": 0} and p["games"] == sorted([GAME, OTHER])
    write_review(root, [obs()], {**NEW, "links": [{"observation": "o1", "new_pattern": {"id": "made-up-one", "title": "Something else"}}]}, OTHER)
    assert "is taken by another pattern" in run(capsys, root, games, "check", OTHER, code=1)


def test_pending_names_the_three_strongest_suggestions_and_counts_the_rest(dirs, capsys):
    root, games = dirs
    run(capsys, root, games, "facts")
    ids = [f"{i}" * 20 for i in range(1, 6)]
    events: List[Dict[str, Any]] = []
    for i in range(5):                                         # pattern i is seen in i + 2 games, three turns each
        events.append({**PATTERN, "id": f"lead-{i}", "title": f"Lead {i}", "conditions": {}})
        events += [{"ev": "attach", "pattern": f"lead-{i}", "stance": "for", "source": "a review", "game": g, "turns": [1, 2, 3]} for g in ids[:i + 2][:5]]
    R.append(root, events, "a test")
    said = run(capsys, root, games, "pending")
    assert [ln.split()[1] for ln in said.splitlines() if ln.startswith("suggested:")] == ["lead-3", "lead-4", "lead-2"], "the most turns for it, net of those against, first"
    assert "and 2 more suggested for testing" in said
    R.append(root, [{"ev": "attach", "pattern": "lead-3", "stance": "against", "source": "a review", "game": g, "turns": [7, 8, 9, 10]} for g in ids[:4]], "a test")
    said = run(capsys, root, games, "pending")
    assert [ln.split()[1] for ln in said.splitlines() if ln.startswith("suggested:")] == ["lead-4", "lead-2", "lead-1"]
    assert "1 noticed pattern has more counted against than for (drop or reword), the first: lead-3 (15 for, 16 against)" in said


def test_a_review_the_register_has_taken_is_judged_against_the_register_it_was_written_for(dirs, capsys):
    """Its own new pattern is merged away, reworded or dropped later: a check run again must not call the review wrong for that."""
    root, games = dirs
    run(capsys, root, games, "facts")
    R.append(root, [{**PATTERN, "id": "before-it"}, {**PATTERN, "id": "right-before-it"}], "a test")
    write_review(root, [obs()], {"links": []})
    run(capsys, root, games, "patterns", GAME)
    write_review(root, [obs()], {**NEW, "question": {"turn": 3, "observation": "o1", "text": "What did you expect Swampert to do?"}})
    run(capsys, root, games, "check", GAME)
    before, sheet = len(R.load(root)), store.sha256(F.paths(root, GAME)[0])
    run(capsys, root, games, "merge", GAME, "--by", "a test")
    assert "the register took this review already" in run(capsys, root, games, "merge", GAME, code=2)
    log = R.load(root)
    done, then = W.accepted(log, GAME, *(store.sha256(W.paths(root, GAME)[k]) for k in ("pass1", "pass2")))
    assert len(then) == before and done["ev"] == "merged" and done["facts_sha256"] == sheet, "the log up to the merge's own first event, no further"
    R.append(root, [{"ev": "merge", "pattern": "made-up-one", "into": "before-it", "reason": "one pattern"}], "a test")
    said = run(capsys, root, games, "check", GAME)
    assert "the review is taken" in said and f"event {done['n']}: judged against the register as it was then" in said
    # a passage changed after the merge is a new review: today's register judges it, and its pattern is taken
    two = store.read_json(W.paths(root, GAME)["pass2"])
    write_review(root, [obs()], {**{k: two[k] for k in ("links", "against")}, "question": None})
    assert "the id made-up-one is taken" in run(capsys, root, games, "check", GAME, code=1)


def test_a_sheet_made_again_after_a_review_was_taken_is_said_and_a_real_error_still_refuses(dirs, capsys):
    root, games = dirs
    run(capsys, root, games, "facts")
    write_review(root, [obs()], {"links": []})
    run(capsys, root, games, "patterns", GAME)
    write_review(root, [obs()], NEW)
    run(capsys, root, games, "check", GAME)
    run(capsys, root, games, "merge", GAME, "--by", "a test")
    path = F.paths(root, GAME)[0]
    sheet = store.read_json(path)
    was = store.sha256(path)
    sheet["numbers"]["3"].remove("97.3%")
    store.write_json(path, sheet)
    c = W.check(root, GAME)
    assert c["ok"] and "made again since" in c["warnings"][0] and "saw quotes 97.3%" in c["warnings"][0]
    log = R.load(root)                                                # the same sheet as at the merge: then the refusal is real
    now = store.sha256(path)
    (root / store.LOG).write_text("".join(json.dumps({**e, "facts_sha256": now} if e.get("facts_sha256") == was else e) + "\n" for e in log))
    c = W.check(root, GAME)
    assert not c["ok"] and "saw quotes 97.3%" in c["refused"][0]["why"]


# -- the text about one game -----------------------------------------------------------------------------------------------
def reviewed(capsys: Any, root: Path, games: Path, gid: str, two: Dict[str, Any], one: Any = None) -> None:
    write_review(root, one or [obs()], {"links": []}, gid)
    run(capsys, root, games, "patterns", gid)
    write_review(root, one or [obs()], two, gid)
    run(capsys, root, games, "check", gid)
    run(capsys, root, games, "merge", gid)


def test_merge_writes_each_game_a_text_about_that_game_alone_in_plain_words(dirs, capsys):
    root, games = dirs
    play(games, OTHER, t=1_798_000_100_000)
    run(capsys, root, games, "facts")
    reviewed(capsys, root, games, GAME, {**NEW, "question": {"turn": 3, "observation": "o1", "text": "What did you expect Swampert to do?"}})
    path = one_game.path(root, GAME)
    said = path.read_text()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and not one_game.path(root, OTHER).exists(), "a game without a review has no text"
    for part in ("You chose as the model did on 2 of 4 decisions. You chose differently on turns 1 and 3.",
                 "On turn 3 your choice could not work as things stood: Swampert was already paralysed. It can still have been meant for a Pokemon coming in.",
                 "moved most on turn 1 (from 60% to 42%).", "- Turns 1 and 3: A made-up pattern.", "A question about turn 3: What did you expect Swampert to do?"):
        assert part in said, part
    assert "made-up-one" not in said and GAME[:8] not in said and not W.VERDICT.search(said.replace("Nobody knows yet which choices were right.", ""))
    # the other game holds the same pattern the other way round: its text says so, and names nothing of the first game
    reviewed(capsys, root, games, OTHER, {"links": [{"observation": "o1", "pattern": "made-up-one", "stance": "against", "turns": [1]}], "against": [], "question": None})
    other = one_game.path(root, OTHER).read_text()
    assert "- Turn 1, where this did NOT happen: A made-up pattern." in other and "A question" not in other
    assert path.read_text() == said, "a second game's review leaves the first game's text alone"
    run(capsys, root, games, "summary", GAME, OTHER)
    assert (path.read_text(), one_game.path(root, OTHER).read_text()) == (said, other), "one combined screen is printed; the files stay one a game"
    run(capsys, root, games, "answer", GAME, "I expected Skarmory")
    assert "You answered: \"I expected Skarmory\"" in path.read_text()


def test_write_missing_writes_what_is_missing_or_old_and_nothing_else(dirs, capsys):
    root, games = dirs
    play(games, OTHER, t=1_798_000_100_000)
    run(capsys, root, games, "facts")
    reviewed(capsys, root, games, GAME, NEW)
    path = one_game.path(root, GAME)
    said = path.read_text()
    assert run(capsys, root, games, "summary", "--write-missing").startswith("0 texts written")
    for spoil in (path.unlink, lambda: path.write_text("a text about several games")):
        spoil()
        assert run(capsys, root, games, "summary", "--write-missing").startswith("1 texts written")
        assert path.read_text() == said and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not one_game.path(root, OTHER).exists()
    for argv in (("summary",), ("summary", GAME, "--write-missing")):
        assert "refused: summary takes the games, or --write-missing alone" in run(capsys, root, games, *argv, code=2)


def test_a_retracted_note_goes_and_a_note_with_an_internal_name_or_about_the_record_is_only_counted(dirs, capsys):
    root, games = dirs
    run(capsys, root, games, "facts")
    reviewed(capsys, root, games, GAME, NEW)
    path = one_game.path(root, GAME)
    for title in ("At the X99 pin a made-up thing", "A made-up |cant| line", "See made-up-one-again", "The made_up_field", "The owner's bad choice"):
        R.append(root, [{"ev": "reword", "pattern": "made-up-one", "title": title, "reason": "a test"}], "a test")
        one_game.write_missing(root)
        assert title not in path.read_text() and "1 more note is not shown here." in path.read_text(), title
    R.append(root, [{"ev": "reword", "pattern": "made-up-one", "title": "Will-O-Wisp, a made-up title", "reason": "a test"}], "a test")
    one_game.write_missing(root)
    assert "- Turns 1 and 3: Will-O-Wisp, a made-up title." in path.read_text()
    R.append(root, [{"ev": "reword", "pattern": "made-up-one", "title": "Is it made up?", "reason": "a test"}], "a test")
    one_game.write_missing(root)
    assert "- Turns 1 and 3: Is it made up?\n" in path.read_text()
    n = next(e["n"] for e in R.load(root) if e["ev"] == "attach")
    R.append(root, [{"ev": "retract", "target": n, "reason": "a test"}], "a test")
    one_game.write_missing(root)
    assert "noticed" not in path.read_text() and "not shown" not in path.read_text()


def test_a_long_review_keeps_whole_notes_inside_what_the_look_back_shows(dirs, capsys):
    root, games = dirs
    run(capsys, root, games, "facts")
    many = [obs(id=f"o{i}") for i in range(1, 10)]
    reviewed(capsys, root, games, GAME, {**NEW, "links": [{"observation": o["id"], "new_pattern": {"id": f"made-up-{o['id']}", "title": f"Made up {o['id']} " + "word " * 200}} for o in many]}, many)
    said = one_game.path(root, GAME).read_text()
    shown = [ln for ln in said.splitlines() if ln.startswith("- ")]
    assert 0 < len(shown) < 9 and len(said) <= one_game.LIMIT and f"{9 - len(shown)} more notes are not shown here." in said
    assert all(ln.endswith("word .") or ln.endswith("word.") for ln in shown)
