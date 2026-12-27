"""``python -m main.luck <game>``: how lucky was one side over one game (``designs/tools/luck_tracker.md``).

    python -m main.luck ~/.cache/gen3ai/chrome_addon/owner_games/<id>.jsonl      # a game the add-on saved
    python -m main.luck <capture.json> --side p1 [--truth]                       # a banked ws_frontend capture
    python -m main.luck <replay.log> [--side p2]                                 # a plain log: the event list only

It prints the report and writes the record as JSON (``--json``; default ``<game>.luck.json`` beside a saved game).
A saved game and a capture read without ``--truth`` are scored as their viewer saw them: the opponent's sets are
sampled from Smogon sets that reproduce every line seen. A plain replay log holds no request and no exact HP, so it
gets the list of chance events, marked as not a luck figure. CPU only, one thread.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence


def default_model(model_id: Optional[str] = None) -> str:
    """The add-on's catalogue model (its ``best``, or ``model_id``): the estimate the panel shows."""
    from utils.paths import main_models_dir, src_path

    cat = json.loads(Path(src_path("main", "assist", "catalogue.json")).read_text())
    want = model_id or cat["best"]
    row = next((m for m in cat["models"] if m["id"] == want), None)
    if row is None:
        raise SystemExit(f"the catalogue holds no model {want!r}")
    return os.path.expanduser(row["path"].replace("{models}", str(main_models_dir())))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.luck", description=__doc__.split("\n\n")[0])
    ap.add_argument("game", help="a saved game (.jsonl), a ws_frontend capture (.json) or a plain replay log")
    ap.add_argument("--side", choices=("p1", "p2"), default=None, help="the seat to read (a capture; a plain log)")
    ap.add_argument("--truth", action="store_true", help="a capture: use both true teams (the validation's reading)")
    ap.add_argument("--model", default=None, help="a checkpoint zip (default: the add-on catalogue's best)")
    ap.add_argument("--worlds", type=int, default=6, help="sampled opponent teams (default 6)")
    ap.add_argument("--seeds", type=int, default=32, help="dice seeds per step (default 32)")
    ap.add_argument("--budget", type=float, default=360.0,
                    help="seconds for the game (default 360): CPU time of the scoring; half of it, as wall time, for "
                         "finding the opponent's teams (checked between two writes, so one long search can overrun it)")
    ap.add_argument("--json", default=None, help="where to write the record")
    a = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    path = Path(a.game)
    kind = ".jsonl" if path.name.endswith(".jsonl.gz") else path.suffix.lower()
    if kind not in (".jsonl", ".json"):
        from main.luck import replay_log as RL

        rec = RL.read(str(path), a.side)
        print(RL.text(rec))
        if a.json:
            Path(a.json).write_text(json.dumps(rec, indent=1))
        return 0

    from main.luck import engine as E
    from main.luck import game as G
    from main.luck import report as R
    from main.luck import tracker as T
    from main.luck import worlds as WD

    extras: Dict[str, Any] = {}
    if kind == ".jsonl":
        from main.luck import saved as SV

        game, extras = SV.read(str(path))
        out_json = a.json or str(path)[: str(path).index(".jsonl")] + ".luck.json"
        model_id = (extras.get("model") or {}).get("id")
        try:
            model = a.model or default_model(model_id)
        except SystemExit:
            model = default_model()
            extras["notes"].append(f"the saved advice's model {model_id!r} is not in the catalogue; the catalogue's "
                                   "best estimates this report")
    else:
        if a.side is None:
            raise SystemExit("--side is needed for a capture")
        game = G.from_capture(str(path), a.side)
        out_json = a.json
        model = a.model or default_model()
    fwd = E.model_forward(model)
    rr = E.Reroller(fwd)
    hidden = not (a.truth and game.truth is not None)
    prov = WD.HiddenStates(game, n_worlds=a.worlds, budget_s=a.budget / 2) if hidden else E.TruthStates(game)
    try:
        rec = T.track(prov.game if hidden else game, prov, rr, T.Config(n_seeds=a.seeds, budget_s=a.budget),
                      key=Path(a.game).name)
    finally:
        prov.close()
        rr.close()
    rqids = extras.get("rqids")
    if rqids:                                       # a saved game: each decision carries its request id (the join key)
        for row in list(rec.get("steps") or []) + list(rec.get("top_events") or []) + list(rec.get("left_out") or []):
            row["rqid"] = rqids[row["k"]] if row.get("k") is not None and row["k"] < len(rqids) else None
    rec["model"] = str(model)
    rec["hidden_sets"] = hidden
    rec["build"] = getattr(prov, "record", None)
    if rec.get("luck"):
        rec["headline"] = R.headline(rec, hidden)
        ev = R.events(rec)
        # the events the report lists, already corrected by the factor (credit in win-probability units), for readers
        # of the record that must not apply the factor themselves
        rec["headline_events"] = [
            {"turn": e["turn"], "k": e["k"], "rqid": (rqids[e["k"]] if rqids and e["k"] < len(rqids) else None),
             "name": e["name"], "kind": e["kind"], "odds": e["odds"], "credit": round(e["points"] / 100.0, 5),
             "se": round(e["se_points"] / 100.0, 5), "most": e is ev["most"],
             "teams_low": None if e["teams_low"] is None else round(e["teams_low"] / 100.0, 5),
             "teams_high": None if e["teams_high"] is None else round(e["teams_high"] / 100.0, 5),
             "material_blind": e["material_blind"]} for e in ev["top"]]
    panel = extras.get("panel")
    if panel and rec.get("estimates"):
        pairs = [(p, e) for p, e in zip(panel, rec["estimates"]) if p is not None]
        if pairs:
            worst = max(abs(p - e) for p, e in pairs)
            rec["panel"] = {"decisions": len(pairs), "max_abs_difference": round(worst, 4)}
            if worst > 0.01:
                extras["notes"].append(f"the panel's win figure and this report's estimate differ by up to "
                                       f"{100 * worst:.0f} points at some decisions (another model, or a team rebuilt "
                                       "from the request)")
    rec["notes"] = list(extras.get("notes") or [])
    print(R.text(rec, hidden=hidden, extras=extras))
    if out_json:
        Path(out_json).write_text(json.dumps(rec, indent=1))
        print(f"\n(record written to {out_json})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
