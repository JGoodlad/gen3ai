"""THE NETWORK'S PANEL AT EACH DECISION OF A GAME, IN WORDS (``designs/tools/luck_tracker.md`` §8.1): what the add-on
would have shown for a row. The arrays are ``main.assist.readout``'s; the rules that name and order them are the
add-on decoder's (``src/main/assist/extension/decode.js``), ported here for the values a review reads: our pick with
every legal action's odds, the win estimate, what the opponent is expected to do, and its active Pokemon's believed
moves, nature and Speed. Names come from the add-on's own tables (``python -m main.assist.tables``).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np

HP_NUM = 237            # the untyped Hidden Power's move number (the decoder's constant)


def tables() -> dict:
    from utils.paths import src_path

    with open(src_path("main", "assist", "extension", "tables.json")) as f:
        return json.load(f)


class Panel:
    """One loaded model's readout and the tables that name its arrays."""

    def __init__(self, model_path: str):
        import torch

        from main.assist.readout import build_readout
        from main.play import load_policy

        torch.set_num_threads(1)
        self.mod = build_readout(load_policy(str(model_path), "cpu").policy)
        self.t = tables()

    def _species(self, num: int) -> str:
        return (self.t["species"].get(str(num)) or ["", f"species #{num}"])[1]

    def _move(self, num: int) -> str:
        return (self.t["moves"].get(str(num)) or ["", f"move #{num}"])[1]

    def read(self, row: np.ndarray, mask: np.ndarray, tokens: Dict[int, str]) -> Dict[str, Any]:
        """The panel's values for one decision."""
        from main.assist.readout import run_row

        out = run_row(self.mod, row, mask)
        pick = sorted(({"token": tokens[i], "p": float(np.exp(out["logp"][i]))} for i in tokens if mask[i] == 1),
                      key=lambda r: -r["p"])
        F = len(out["intent_p"])
        K = F - 8
        theirs: List[Dict[str, Any]] = []
        for c in range(F):
            if not out["intent_live"][c]:
                continue
            num, p = int(out["intent_cand"][c]), float(out["intent_p"][c])
            if c < K:
                theirs.append({"kind": "move", "label": self._move(num), "p": p})
            elif c == K:
                theirs.append({"kind": "other_move", "label": "Any other move", "p": p})
            elif c < F - 1:
                theirs.append({"kind": "switch", "label": f"Switch to {self._species(num)}", "p": p})
            else:
                theirs.append({"kind": "other_species", "label": "Switch to another unseen one", "p": p})
        theirs.sort(key=lambda r: -r["p"])
        L = self.t["layout"]
        active: Optional[int] = None
        for j in range(6):
            b = L["opp_team"] + j * L["mon"]
            if row[b + L["species_known"]] > 0.5 and row[b + L["active"]] > 0.5:
                active = j
        card: Dict[str, Any] = {}
        if active is not None:
            b = L["opp_team"] + active * L["mon"]
            M = out["move_p"].shape[-1]
            mp = np.array(out["move_p"]).reshape(6, M)[active].astype(np.float64).copy()
            hp_nums = [int(n) for n in self.t["hp_nums"]]
            typed = [float(mp[n]) for n in hp_nums]
            for n in hp_nums:
                mp[n] = 0.0
            mp[HP_NUM] = min(1.0, sum(typed))
            order = np.argsort(-mp, kind="stable")
            best_type = self.t["hp_types"][int(np.argmax(typed))] if sum(typed) > 0 else ""
            share = max(typed) / sum(typed) if sum(typed) > 0 else 0.0
            moves = []
            for n in order[:8]:
                name = self._move(int(n))
                if int(n) == HP_NUM and share >= 0.5:
                    name = f"Hidden Power {best_type}"
                moves.append({"move": name, "p": float(mp[int(n)])})
            N = out["nature_p"].shape[-1]
            nat = np.array(out["nature_p"]).reshape(6, N)[active]
            top = np.argsort(-nat, kind="stable")[:2]
            spread = np.array(out["spread"]).reshape(6, 5)[active]
            card = {"species": self._species(int(row[b])), "moves": moves,
                    "nature": [{"nature": self.t["natures"].get(str(int(n)), f"#{int(n)}"), "p": float(nat[int(n)])}
                               for n in top],
                    "speed": float(spread[4])}
        return {"win": float(out["win_prob"][0]), "pick": pick, "theirs": theirs,
                "theirs_move_share": float(sum(r["p"] for r in theirs if r["kind"] in ("move", "other_move"))),
                "their_active": card}


# ------------------------------------------------------------------------------------------------ a game's table
def _their_active(lines: List[str], opp: str) -> Dict[str, Any]:
    """The opponent's active Pokemon and its shown HP, off the viewer's lines so far."""
    sp, hp = None, None
    for ln in lines:
        p = ln.split("|")
        if len(p) > 4 and p[1] in ("switch", "drag", "replace") and p[2].startswith(opp):
            sp, hp = p[3].split(",")[0], p[4]
        elif len(p) > 3 and p[1] in ("-damage", "-heal", "-sethp") and p[2].startswith(opp + "a"):
            hp = p[3]
        elif len(p) > 2 and p[1] == "faint" and p[2].startswith(opp + "a"):
            hp = "0 fnt"
    return {"species": sp, "hp": hp}


def _label(token: Optional[str]) -> Optional[str]:
    return token


def _left(lines: List[str]) -> Dict[str, Any]:
    """Pokemon left on each side and how many of each side's have been seen, off the viewer's lines so far."""
    size = {"p1": 6, "p2": 6}
    seen: Dict[str, set] = {"p1": set(), "p2": set()}
    fainted: Dict[str, set] = {"p1": set(), "p2": set()}
    for ln in lines:
        p = ln.split("|")
        if len(p) > 3 and p[1] == "teamsize" and p[2] in size:
            size[p[2]] = int(p[3])
        elif len(p) > 3 and p[1] in ("switch", "drag", "replace"):
            seen[p[2][:2]].add(p[3].split(",")[0])
        elif len(p) > 2 and p[1] == "faint":
            fainted[p[2][:2]].add(p[2])
    return {s: {"left": size[s] - len(fainted[s]), "seen": len(seen[s])} for s in ("p1", "p2")}


def saved_frames(path: str) -> List[Optional[dict]]:
    """The frames the add-on SAVED with its advice (the reader's exact row, mask and tokens), one per decision of a
    saved game in order; None where it gave no advice. Nothing here is rebuilt."""
    import base64

    from main.luck import saved as SV
    from main.luck.game import is_decision
    import re

    events = SV.load_game(path)["events"]
    order: List[int] = []
    for e in events:
        if e.get("k") == "in" and not e.get("rejoin"):
            for ln in e["lines"]:
                if ln.startswith("|request|") and ln[len("|request|"):].strip() and is_decision(ln):
                    m = re.search(r'"rqid":(\d+)', ln)
                    order.append(int(m.group(1)) if m else -1)
    by: Dict[int, dict] = {}
    for e in events:
        if e.get("k") == "advice" and e.get("status") == "ok" and e.get("frame"):
            f = e["frame"]
            by[int(e["rqid"])] = {"row": np.frombuffer(base64.b64decode(f["b64"]), dtype="<f4").astype(np.float32),
                                  "mask": np.array([int(x) for x in f["mask"]], dtype=np.uint8),
                                  "tokens": {int(k): v for k, v in f["tokens"].items()}}
    return [by.get(r) for r in order]


def decision_table(game: Any, frames: List[Optional[dict]], panel: Panel, unseen_own: Optional[List[int]] = None,
                   top: int = 5, rebuilt: bool = True) -> List[Dict[str, Any]]:
    """One row per decision of the viewer: the position in brief, its choice, the network's odds for that choice, the
    network's pick with every legal action's odds, the win estimate before and after, what the network expected of
    the opponent and what the opponent was seen to do, and flags. No verdict: these are the network's own numbers."""
    from main.value_search import info_set as IS

    segs = game.segments
    side, opp = game.side, game.info.opp
    reads = [None if f is None else panel.read(f["row"], f["mask"], f["tokens"]) for f in frames]
    out: List[Dict[str, Any]] = []
    unseen = set(unseen_own or [])
    for st in game.steps:
        if st.k >= len(reads):
            break
        r = reads[st.k]
        if r is None:
            out.append({"decision": st.k, "turn": st.turn, "rebuilt": rebuilt, "choice": st.cmd,
                        "flags": ["the add-on gave no advice at this decision"]})
            continue
        rq = json.loads(segs[st.seg][-1][len("|request|"):])
        mons = (rq.get("side") or {}).get("pokemon", [])
        me = next((p for p in mons if p.get("active")), mons[0] if mons else {})
        act = (rq.get("active") or [{}])[0]
        so_far = [ln for s in segs[: st.seg + 1] for ln in s]
        kind = "replace a fainted Pokemon" if "forceSwitch" in rq else "move or switch"
        choice = None if st.cmd is None else st.cmd
        if choice == "move hiddenpower":            # a log names the move bare; the request types it
            choice = next((x["token"] for x in r["pick"] if x["token"].startswith("move hiddenpower")), choice)
        p_choice = next((x["p"] for x in r["pick"] if _same(x["token"], choice)), None) if choice else None
        nxt_r = reads[st.k + 1] if st.k + 1 < len(reads) else None
        nxt = nxt_r["win"] if nxt_r is not None else (game.result if (st.ends and game.ended_by == "played")
                                                      else None)
        left = _left(so_far)
        did = IS.intent(segs[st.writes[0]:], opp) if st.writes else None
        own_lines = [ln for s in st.writes for ln in segs[s]]
        flags: List[str] = []
        if st.k in unseen:
            flags.append("the player's own choice never executed; a stand-in is shown")
        pick = r["pick"][0]
        if pick["token"].startswith("switch ") and (act.get("trapped") or act.get("maybeTrapped")):
            flags.append("the pick is a switch and the request says the active Pokemon is or may be trapped")
        if choice and _same(pick["token"], choice):
            mine = [ln for ln in own_lines if ln.startswith(f"|-fail|{side}a") or (ln.startswith("|move|" + side)
                                                                                   and "[miss]" in ln)]
            if mine:
                flags.append("the pick was played and failed or missed: " + mine[0][:80])
        if any(ln.startswith("|error|") for ln in own_lines):
            flags.append("the simulator refused a choice here")
        out.append({
            "decision": st.k, "turn": st.turn, "kind": kind, "rebuilt": rebuilt,
            "left": {"ours": left[side]["left"], "theirs": left[opp]["left"], "theirs_seen": left[opp]["seen"]},
            "position": {"ours": {"species": (me.get("details") or "").split(",")[0], "condition": me.get("condition")},
                         "theirs": _their_active(so_far, opp)},
            "choice": choice, "choice_seen": st.k not in unseen and choice is not None,
            "odds_for_choice": None if p_choice is None else round(p_choice, 4),
            "pick": pick["token"], "pick_odds": round(pick["p"], 4), "agreed": bool(choice and _same(pick["token"], choice)),
            "odds": [{"action": x["token"], "p": round(x["p"], 4)} for x in r["pick"]],
            "win_before": round(r["win"], 4), "win_after": None if nxt is None else round(float(nxt), 4),
            "expected_of_them": [{"action": x["label"], "p": round(x["p"], 4)} for x in r["theirs"][:top]],
            "expected_move_share": round(r["theirs_move_share"], 4),
            "they_did": did or ("not seen (it did not act, or only we chose)" if st.writes else None),
            "their_active_believed": r["their_active"], "flags": flags,
        })
    return out


def _same(a: Optional[str], b: Optional[str]) -> bool:
    def norm(t: Optional[str]) -> str:
        if not t:
            return ""
        kind, _, rest = t.partition(" ")
        rest = "".join(c for c in rest.lower() if c.isalnum())
        if kind == "move" and rest.startswith("hiddenpower"):
            rest = "hiddenpower"
        return kind + " " + rest
    return norm(a) == norm(b)
