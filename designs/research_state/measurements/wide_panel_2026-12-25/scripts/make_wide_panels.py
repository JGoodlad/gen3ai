#!/usr/bin/env python3
"""Draw ``wide72`` and its matched control ``nonwide72`` by the rule ``../README.md`` "The draw rule" states.

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD/src nice -n 19 python <this> --supply     # counts only, draws nothing
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD/src nice -n 19 python <this>              # the draw (refuses to redraw)
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD/src nice -n 19 python <this> --check      # exit 1 unless it reproduces

It plays nothing, loads no model and reads no result, rating or win rate: team text only. A frozen record, not a
tool: what a later tool needs lives in ``src/main/wide_teams.py`` (the definition of wide) and the registry.

ONE walk of ONE seeded shuffle of Metamon's ``hl_05_26/gen3ou`` files fills both panels; a candidate differs between
them only in the wide rule. ``--source`` names the archive (default: the copy ``heldout72`` was drawn from). The human
corpus ``hr_spec_v1.r3`` is read from its local directory for the exclusion ONLY; nothing of it is written anywhere
but COUNTS and the rule's name beside a public candidate's id.

Writes, beside this script's parent: ``teams_wide72/``, ``teams_nonwide72/`` (``team_NNNNNN.txt``, the source file's
stem), ``wide72_manifest.json``, ``nonwide72_manifest.json`` and ``draw_log.jsonl`` (every examined candidate's fate).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent.parent
REL = "designs/research_state/measurements/wide_panel_2026-12-25"
SCHEMA = "wide_panel_manifest_v1"
SEED = 20261225                      # the shuffle AND the Hidden Power repair (team_seed(SEED, team id))
SOURCE_DEFAULT = Path.home() / "gen3ai_archive" / "metamon_cache_2026-09-24" / "teams" / "hl_05_26" / "gen3ou"
SOURCE_N_FILES = 22_862
WIDE, NONWIDE = "wide72", "nonwide72"
#: wide72's quota per kind (a species the pool lacks / a move it lacks / a rare-state move) and nonwide72's size.
QUOTA = {"a": 24, "b": 24, "c": 24, "nonwide": 72}
PANEL_OF = {"a": WIDE, "b": WIDE, "c": WIDE, "nonwide": NONWIDE}
#: The registered panels a drawn team must not copy or near-copy (named, so the draw reproduces after these two
#: panels are themselves registered), and the diagnostic ones.
REF_PANELS = ("home72", "away", "heldout72", "heldout72_hpfix", "forum72", "p72", "forum216b")
DIAG_PANELS = ("rc72", "rc72b")
#: The panels ``w_forum_v1``'s build excluded (its manifest's ``panel_registry.panels``): its rule 4 as it ran.
W_FORUM_PANELS_AT_BUILD = REF_PANELS
#: The training corpora, by the radius THEIR OWN builder (or the registry) refuses a held-out neighbour at.
CORPORA_R4 = (("w_forum_v1", "ABC"), ("d3_setmut_v1", "ALL"), ("n1_proc_v1", "ALL"), ("x62_recomb_v1", "ALL"),
              ("x63_union_v1", "ALL"))
CORPORA_R3 = ("n1_proc_v1", "x62_recomb_v1")
HUMAN_CORPUS = "hr_spec_v1.r3"
R4, R3 = 4, 3
#: x62's in-draw rule refuses a partial six sharing >= 3 mon sets with ONE held-out team, and every set it draws is a
#: pool mon set: a team holding at most this many pool mon sets can never fire it.
MAX_POOL_SETS = 2
#: Candidates per validator / engine call. The output does not depend on it (fates are assigned in candidate order).
CHUNK = 250
STATIC_RULES = ("pool", "panel", "corpus_r4", "human_corpus_r4", "corpus_r3", "n1p72_r3", "human_corpus_r3",
                "w_forum_source", "pool_sets")
VALIDATION_RULES = ("validator", "engine", "level", "hidden_power")

STAT_ORDER = [("hp", "HP"), ("atk", "Atk"), ("def", "Def"), ("spa", "SpA"), ("spd", "SpD"), ("spe", "Spe")]
HP_RE = re.compile(r"^-\s*Hidden Power\s*\[?\s*([A-Za-z]*)\s*\]?\s*$", re.IGNORECASE)
NICK_RE = re.compile(r"^(?P<nick>.+?)\s*\((?P<species>[^()]+)\)(?P<rest>\s*(\((?:M|F)\))?\s*(@.*)?)$")
IV_RE = re.compile(r"(\d+)\s+(HP|Atk|Def|SpA|SpD|Spe)", re.IGNORECASE)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------------ the sanitiser
def fix_block(block: str) -> str:
    """heldout72's sanitiser (``heldout_teams_kakuna_2026-10-18/scripts/make_heldout72.py``) with the validator's
    Hidden Power IV table, as ``heldout72_hpfix`` ran it: nickname-free, every Hidden Power ``Hidden Power [Type]``
    with that type's ``IVs:`` line (a typeless one takes the type its IVs give)."""
    from agents.gen3_data import hp_repair as h
    from main.anchors.team_overlap import hidden_power_type

    lines = [ln.rstrip() for ln in block.strip().split("\n")]
    m = NICK_RE.match(lines[0])
    if m and m.group("species").strip() not in ("M", "F"):
        lines[0] = f"{m.group('species').strip()}{m.group('rest')}"
    ivs: Dict[str, int] = {}
    for ln in lines:
        if ln.strip().lower().startswith("ivs:"):
            ivs = {k.lower(): int(v) for v, k in IV_RE.findall(ln)}
    hp_type = None
    for i, ln in enumerate(lines):
        mm = HP_RE.match(ln.strip())
        if mm:
            hp_type = (mm.group(1) or hidden_power_type(ivs)).capitalize()
            lines[i] = f"- Hidden Power [{hp_type}]"
    if hp_type is None:
        return "\n".join(lines)
    lines = [ln for ln in lines if not ln.strip().lower().startswith("ivs:")]
    parts = [f"{h.HP_IVS[hp_type][k]} {lab}" for k, lab in STAT_ORDER]
    first_move = next(i for i, ln in enumerate(lines) if ln.startswith("-"))
    lines.insert(first_move, "IVs: " + " / ".join(parts))
    return "\n".join(lines)


def fix_team(text: str) -> str:
    blocks = [b for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]
    return "\n\n".join(fix_block(b) for b in blocks) + "\n"


def candidate_text(raw: str, tid: str) -> Tuple[str, List[Dict[str, Any]], int]:
    """``(the team as it would be written, its Hidden Power repairs, its repair seed)`` of one source file."""
    from agents.gen3_data import hp_repair as h

    seed = h.team_seed(SEED, tid)
    repaired, recs = h.repair_team(raw, seed)
    return fix_team(repaired), [r.as_dict() for r in recs], seed


# ------------------------------------------------------------------------- w_forum_v1's build, as it ran, recomputed
def w_forum_source_rows() -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """``(id, text)`` of every ``w_forum_v1`` source row that survives its pool and panel rules (its rules 1-6: the
    rows it hands to the validator), and the proof that this recompute IS that build: carried on through the
    builder's own functions it must give the committed corpus row for row and the manifest's capped-out count.

    Why these rows: ``build_w_forum`` applies its panel rule BEFORE its seeded per-tier shuffle and curator cap, so a
    panel team near ANY row that reaches the shuffle would re-permute tier C and re-select the capped curators' teams
    (measured 2026-12-25: one such row moved 856 corpus ids). The 9 rows the engine could not run are included so
    that not even the manifest's drop counts move."""
    from agents.gen3_data.hp_repair import repair_team, team_seed
    from main import heldout_panels as HP
    from main.anchors.team_overlap import Reference, parse_items, parse_team
    from main.team_strength.panel import team_id as tsr_team_id
    from utils import team_corpora as TC
    from utils.ladder_corpus.build import KINDS
    from utils.paths import repo_path
    from utils.team_corpora import build_w_forum as B
    from utils.team_loader import TeamLoader

    rows, _prov = B.source_rows()
    for r in rows:
        new, recs = repair_team(r["text"], team_seed(B.HP_SEED, r["id"]))
        if recs:
            r["text"] = new.strip()
    pool = TeamLoader(str(repo_path("data", "teams"))).get_all_teams()
    pool_ref = Reference(parse_items([(f"pool{i:03d}", t) for i, t in enumerate(pool)]))
    surv = []
    for r in rows:
        if pool_ref.keys[parse_team(r["text"], r["id"]).key]:
            continue
        if HP.hits([(r["id"], r["text"])], W_FORUM_PANELS_AT_BUILD):
            continue
        if any(m in B.CRASH_MOVES for m in B.moves_of(r["text"])) or r["sub_format"] not in B.FORMATS:
            continue
        surv.append(r)
    sd = B.showdown_rows({r["id"]: r["text"] for r in surv})
    ok = [r for r in surv if sd[r["id"]]["verdict"] == "ok"]
    unplayable = B.engine_unplayable([sd[r["id"]] for r in ok])
    playable = [r for r in ok if not [i for kind, key in KINDS for i in sd[r["id"]][key] if i in unplayable[kind]]]
    playable.sort(key=lambda r: (B.TIER_ORDER.index(r["tier"]), r["id"]))
    seen, uniq = set(), []
    for r in playable:
        k = parse_team(r["text"]).key
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    kak, _x26 = B.tsr_kakuna_ratings()
    graded = [r for r in uniq if not ((tid := tsr_team_id(r["text"])) in kak and kak[tid] < B.STRENGTH_CUT_ELO)]
    by_tier: Dict[str, List[Dict[str, Any]]] = {t: [] for t in B.TIER_ORDER}
    for r in graded:
        by_tier[r["tier"]].append(r)
    ordered = []
    for t in B.TIER_ORDER:
        ids = sorted(by_tier[t], key=lambda r: r["id"])
        random.Random(B.ORDER_SEED).shuffle(ids)
        ordered += ids
    cap = B.curator_cap(dict(collections.Counter(r["curator"] for r in ordered)), B.CURATOR_SHARE_CAP)
    taken: collections.Counter = collections.Counter()
    kept, capped_out = [], []
    for r in ordered:
        if taken[r["curator"]] >= cap:
            capped_out.append(r)
            continue
        taken[r["curator"]] += 1
        kept.append(r)
    final = [r for r in kept if not B.level_defects(r["id"], r["text"], sd[r["id"]]["packed"])]
    corpus = TC.load_corpus(B.NAME, "ABC")
    man = json.loads((TC.CORPORA[B.NAME] / TC.MANIFEST_NAME).read_text())
    if tuple(r["id"] for r in final) != corpus.ids or tuple(r["text"] for r in final) != corpus.texts:
        raise SystemExit("the recompute of w_forum_v1's build does not give the committed corpus")
    if len(capped_out) != sum(man["curator_cap"]["dropped_by_tier"].values()):
        raise SystemExit(f"the recompute caps out {len(capped_out)} teams, the manifest "
                         f"{man['curator_cap']['dropped_by_tier']}")
    proof = {"rows_to_the_validator": len(surv), "reach_the_shuffle": len(graded), "kept": len(final),
             "capped_out": len(capped_out), "engine_unplayable": len(ok) - len(playable),
             "panels_at_build": list(W_FORUM_PANELS_AT_BUILD), "corpus_data_sha256": corpus.data_sha256,
             "reproduces_the_committed_corpus": True}
    return [(r["id"], r["text"]) for r in surv], proof


# ------------------------------------------------------------------------------------------------ the references
class Refs:
    """Every reference the static rules read, with the identity of each (what the manifest records)."""

    def __init__(self) -> None:
        from main import heldout_panels as HP, wide_teams as W
        from main.anchors.session import team_set_digest
        from main.anchors.team_overlap import Reference, parse_items
        from utils import team_corpora as TC
        from utils.paths import repo_path
        from utils.team_corpora import build_x62_recomb as BX, human as HUM
        from utils.team_loader import TeamLoader

        pool_texts = TeamLoader(str(repo_path("data", "teams"))).get_all_teams()
        pool_teams = parse_items([(f"pool{i:03d}", t) for i, t in enumerate(pool_texts)])
        self.wide_pool = W.pool_sets()
        if self.wide_pool != W.pool_sets_of(pool_texts):
            raise SystemExit("the wide module's pool is not the loader's pool")
        self.pool = Reference(pool_teams)
        self.pool_set_keys = {m.key for t in pool_teams for m in t.mons}
        x62_draws = {m.key for occ in BX.pool_occurrences(pool_texts).values() for _b, m, _s in occ}
        if not x62_draws <= self.pool_set_keys:
            raise SystemExit("x62 can draw a mon set this script does not count as a pool mon set")
        self.panels = {p: Reference(parse_items(HP.panel_team_texts(p))) for p in REF_PANELS + DIAG_PANELS}
        self.corpora = {}
        self.ident: Dict[str, Any] = {"pool": {"n": len(pool_texts), "distinct_mon_sets": len(self.pool_set_keys)},
                                      "panels": {}, "corpora": {}}
        for p in REF_PANELS + DIAG_PANELS:
            self.ident["panels"][p] = {"n": len(self.panels[p].teams),
                                       "content_digest": HP.panel_entry(p)["content_digest"]}
        for name, tier in CORPORA_R4:
            c = TC.load_corpus(name, tier)
            self.corpora[name] = Reference(parse_items(list(zip(c.ids, c.texts))))
            self.ident["corpora"][name] = {"tier": tier, "n": len(c), "data_sha256": c.data_sha256,
                                           "tier_sha256": c.tier_sha256}
        n1p72 = BX.n1p72_items()                     # each file checked against n1p72's own manifest
        self.n1p72 = Reference(parse_items(n1p72))
        # by CONTENT, not by its manifest's sha256: n1_proc_v1's builder rewrites that manifest (it stamps the
        # registry's sha256) whenever a panel is registered, these two included
        self.ident["panels"]["n1p72"] = {"n": len(n1p72), "dir": BX.N1P72_REL,
                                         "content_digest": team_set_digest([t for _, t in n1p72])}
        hc = HUM.load(HUMAN_CORPUS)
        self.human = Reference(parse_items([(f"h{i}", t) for i, t in enumerate(hc.texts)]))   # labels never leave
        self.ident["corpora"][HUMAN_CORPUS] = {"tier": hc.tier, "n": len(hc), "data_sha256": hc.data_sha256,
                                               "tier_sha256": hc.tier_sha256, "human_data": True,
                                               "note": "LOCAL ONLY; counts and sha256 only"}
        wf_rows, self.w_forum_proof = w_forum_source_rows()
        self.w_forum_source = Reference(parse_items(wf_rows))

    def static_fails(self, team: Any) -> List[Tuple[str, str]]:
        """Every static rule ``team`` fails, in rule order, as ``(rule, reference)``. Nothing of the human corpus
        but the rule's name is returned."""
        out: List[Tuple[str, str]] = []
        k, lab = self.pool.max_shared(team)
        if k >= R4:
            out.append(("pool", f"{lab}:{k}"))
        for p, ref in self.panels.items():
            k, lab = ref.max_shared(team)
            if k >= R4:
                out.append(("panel", f"{p}:{lab}:{k}"))
        near_corpus = {name: ref.max_shared(team) for name, ref in self.corpora.items()}
        for name, (k, lab) in near_corpus.items():
            if k >= R4:
                out.append(("corpus_r4", f"{name}:{lab}:{k}"))
        kh = self.human.max_shared(team)[0]
        if kh >= R4:
            out.append(("human_corpus_r4", HUMAN_CORPUS))
        for name in CORPORA_R3:
            k, lab = near_corpus[name]
            if k == R3:
                out.append(("corpus_r3", f"{name}:{lab}:{k}"))
        k, lab = self.n1p72.max_shared(team)
        if k >= R3:
            out.append(("n1p72_r3", f"{lab}:{k}"))
        if kh == R3:
            out.append(("human_corpus_r3", HUMAN_CORPUS))
        k, lab = self.w_forum_source.max_shared(team)
        if k >= R4:
            out.append(("w_forum_source", f"{lab}:{k}"))
        n_pool_sets = sum(1 for m in team.mons if m.key in self.pool_set_keys)
        if n_pool_sets > MAX_POOL_SETS:
            out.append(("pool_sets", str(n_pool_sets)))
        return out


def hp_bad(verdict: Dict[str, Any]) -> list:
    """The Hidden Power sets of one ``hp_set_check`` verdict that do not play their named type at power 70 as
    written, or whose IVs the validator rewrites (heldout72_hpfix's check 3; forum72 / P72's rule)."""
    return [s for s in verdict.get("sets", []) if s.get("hp_move") and (
        s.get("hp_type") != s["hp_move"].split()[-1] or s.get("power") != 70
        or s.get("ivs_after_validate") != s.get("ivs_in"))]


def validation_fail(text: str, sd: Dict[str, Any], hp: Dict[str, Any], unplayable: Dict[str, set]) -> Optional[str]:
    """The first validation rule a statically clean candidate fails, or None."""
    from utils.ladder_corpus.build import KINDS
    from utils.team_corpora import build_w_forum as B

    if sd["verdict"] != "ok":
        return f"validator:{sd['verdict']}: {str(sd.get('why', ''))[:120]}"
    bad = sorted(f"{kind}:{i}" for kind, key in KINDS for i in sd[key] if i in unplayable[kind])
    if bad:
        return "engine:" + ",".join(bad)
    lv = B.level_defects("candidate", text.strip(), sd["packed"])
    if lv:
        return "level:" + ",".join(lv)
    if not hp.get("valid") or hp_bad(hp):
        return "hidden_power:" + json.dumps(hp_bad(hp) or hp.get("errors"), sort_keys=True)[:200]
    return None


# ------------------------------------------------------------------------------------------------------ the walk
def order(source: Path) -> List[str]:
    names = sorted(p.name for p in source.glob("*.gen3ou_team"))
    if len(names) != SOURCE_N_FILES:
        raise SystemExit(f"{source}: {len(names)} team files, the rule names {SOURCE_N_FILES}")
    random.Random(SEED).shuffle(names)
    return names


def classify(text: str, refs: Refs, label: str = "") -> Tuple[Any, Any, str]:
    """``(Team, Wide verdict, class)``: class is the kind (a / b / c) of a wide team, else ``nonwide``."""
    from main import wide_teams as W
    from main.anchors.team_overlap import parse_team

    team = parse_team(text, label)
    w = W.classify(text, refs.wide_pool)
    return team, w, (w.kind or "nonwide")


def six(team: Any, text: str) -> bool:
    return len(team.mons) == 6 and len(text.strip().split("\n\n")) == 6


def supply(source: Path, refs: Refs) -> Dict[str, Any]:
    """Over the WHOLE source, text only (no validator, no order effect): per class, how many candidates fail each
    static rule at all, how many fail it first, and how many pass all of them."""
    classes = ("a", "b", "c", "nonwide")
    n = collections.Counter()
    first = {c: collections.Counter() for c in classes}
    any_ = {c: collections.Counter() for c in classes}
    not_six = 0
    for name in order(source):
        text, _recs, _seed = candidate_text((source / name).read_text(), name.rsplit(".", 1)[0])
        team, _w, cls = classify(text, refs)
        if not six(team, text):
            not_six += 1
            continue
        n[cls] += 1
        fails = refs.static_fails(team)
        if not fails:
            first[cls]["PASS"] += 1
            continue
        first[cls][fails[0][0]] += 1
        for rule in {r for r, _ in fails}:
            any_[cls][rule] += 1
    return {"what": "the whole source, static rules only (before the validator, the engine, the level and Hidden "
                    "Power checks and the neighbour-of-a-drawn-team rule); no order enters it",
            "files": SOURCE_N_FILES, "not_six_mons": not_six,
            "by_class": {c: {"candidates": n[c], "pass_every_static_rule": first[c]["PASS"],
                             "first_failed": {r: first[c][r] for r in STATIC_RULES},
                             "failed_at_all": {r: any_[c][r] for r in STATIC_RULES}} for c in classes}}


def draw(source: Path, refs: Refs) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]], int]:
    """``({panel: accepted teams in order}, the draw log, candidates examined)``."""
    from main.anchors.team_overlap import Reference
    from utils.bridge.hp_set_check import check_teams
    from utils.ladder_corpus.build import KINDS, engine_verdicts
    from utils.team_corpora import build_w_forum as B

    names = order(source)
    taken: collections.Counter = collections.Counter()
    drawn: Dict[str, List[Dict[str, Any]]] = {WIDE: [], NONWIDE: []}
    drawn_teams: List[Any] = []
    log: List[Dict[str, Any]] = []

    def full() -> bool:
        return all(taken[c] >= q for c, q in QUOTA.items())

    i = 0
    while not full():
        if i >= len(names):
            raise SystemExit(f"the source ran out: {dict(taken)} of {QUOTA}")
        chunk = []
        for idx in range(i, min(i + CHUNK, len(names))):
            name = names[idx]
            tid = name.rsplit(".", 1)[0]
            raw = (source / name).read_bytes()
            text, recs, seed = candidate_text(raw.decode(), tid)
            team, w, cls = classify(text, refs, tid)
            c = {"i": idx, "file": name, "id": tid, "raw": raw, "text": text, "repairs": recs, "seed": seed,
                 "team": team, "wide": w, "class": cls, "six": six(team, text)}
            c["static"] = refs.static_fails(team) if c["six"] else []
            chunk.append(c)
        i += len(chunk)
        # a class whose quota is full stays full, so its candidates need no validator call
        ask = [c for c in chunk if c["six"] and not c["static"] and taken[c["class"]] < QUOTA[c["class"]]]
        sd = B.showdown_rows({c["id"]: c["text"].strip() for c in ask}) if ask else {}
        hp = dict(zip([c["id"] for c in ask], check_teams([c["text"] for c in ask]))) if ask else {}
        verdicts = engine_verdicts([sd[c["id"]] for c in ask]) if ask else {}
        unplayable = {kind: {x for x, v in verdicts.get(kind, {}).items() if v != "ran"} for kind, _ in KINDS}
        for c in chunk:
            row: Dict[str, Any] = {"i": c["i"], "file": c["file"], "class": c["class"] if c["six"] else None}
            if not c["six"]:
                row["fate"] = "rejected:not_six"
            elif taken[c["class"]] >= QUOTA[c["class"]]:
                row["fate"] = "skipped:quota_full"
            elif c["static"]:
                rule, ref = c["static"][0]
                row["fate"] = f"rejected:{rule}"
                row["ref"] = ref
                row["also"] = sorted({r for r, _ in c["static"][1:]})
            else:
                why = validation_fail(c["text"], sd[c["id"]], hp[c["id"]], unplayable)
                k, lab = Reference(drawn_teams).max_shared(c["team"])
                if why:
                    row["fate"] = "rejected:" + why.split(":", 1)[0]
                    row["ref"] = why.split(":", 1)[1]
                elif k >= R4:
                    row["fate"] = "rejected:drawn"
                    row["ref"] = f"{lab}:{k}"
                else:
                    panel = PANEL_OF[c["class"]]
                    taken[c["class"]] += 1
                    drawn_teams.append(c["team"])
                    drawn[panel].append(c)
                    row["fate"] = f"accepted:{panel}"
                    row["n"] = len(drawn[panel])
            log.append(row)
            if full():
                break
    return drawn, log, log[-1]["i"] + 1


# ------------------------------------------------------------------------------------------------- the outputs
def overlap_hist(drawn: Sequence[Dict[str, Any]], refs: Refs, other: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """After the fact: the histogram of each drawn team's most shared mon sets with ONE team of each reference."""
    from main.anchors.team_overlap import Reference

    named = {"pool": refs.pool, **{f"panel:{p}": r for p, r in refs.panels.items()}, "panel:n1p72": refs.n1p72,
             **{f"corpus:{n}": r for n, r in refs.corpora.items()}, f"corpus:{HUMAN_CORPUS}": refs.human,
             "w_forum_source_rows": refs.w_forum_source,
             "the_other_new_panel": Reference([c["team"] for c in other])}
    out = {}
    for name, ref in named.items():
        hist = collections.Counter(ref.max_shared(c["team"])[0] for c in drawn)
        out[name] = {str(k): hist.get(k, 0) for k in range(7)}
    teams = [c["team"] for c in drawn]
    out["within_panel"] = {"max": max(Reference(teams[:j] + teams[j + 1:]).max_shared(t)[0]
                                      for j, t in enumerate(teams))}
    pool_sets = collections.Counter(sum(1 for m in c["team"].mons if m.key in refs.pool_set_keys) for c in drawn)
    out["pool_mon_sets_held"] = {str(k): pool_sets.get(k, 0) for k in range(7)}
    return out


def build(source: Path) -> Dict[str, bytes]:
    """Every output file's bytes, by path relative to the measurement folder."""
    from agents.gen3_data.hp_repair import REPAIR_VERSION
    from main import heldout_panels as HP, wide_teams as W
    from main.anchors.session import team_set_digest
    from main.anchors.team_overlap import OVERLAP_VERSION
    from utils.team_corpora import check_label_encodable

    refs = Refs()
    sup = supply(source, refs)
    drawn, log, examined = draw(source, refs)
    fates = collections.Counter()
    for row in log:
        fates[(row["class"] or "none", row["fate"])] += 1
    files: Dict[str, bytes] = {}
    common = {
        "schema": SCHEMA,
        "drawn_by": f"{REL}/scripts/make_wide_panels.py",
        "rule": f"{REL}/README.md 'The draw rule' (committed before the draw)",
        "source": {"what": "Metamon's public hl_05_26/gen3ou team set (replay reconstructions; unrevealed fields are "
                           "usage draws), the archived copy heldout72 was drawn from",
                   "dir": "~/gen3ai_archive/metamon_cache_2026-09-24/teams/hl_05_26/gen3ou", "files": SOURCE_N_FILES},
        "seed": SEED,
        "order": "file names sorted, shuffled ONCE with random.Random(seed); ONE walk fills both panels",
        "quota": QUOTA,
        "hp_repair": {"version": REPAIR_VERSION, "seed": SEED,
                      "seed_rule": "team_seed(seed, team id) = the first 8 bytes of "
                                   "sha256(f'{version}|{seed}|{team id}'), big-endian; then heldout72's sanitiser "
                                   "with the validator's IV table (as heldout72_hpfix)"},
        "wide_rule": {"version": W.WIDE_VERSION, "rare_state_moves": list(W.RARE_STATE_MOVES), "pool": refs.wide_pool.ident()},
        "matcher": OVERLAP_VERSION,
        "exclusions": {"radius_4": "exact copy or >= 4 shared mon sets with ONE team", "radius_3": ">= 3",
                       "max_pool_mon_sets": MAX_POOL_SETS, "rules_in_order": list(STATIC_RULES),
                       "validation_in_order": list(VALIDATION_RULES), "then": "drawn (radius 4, either new panel)",
                       "references": refs.ident, "w_forum_v1_build_recomputed": refs.w_forum_proof},
        "supply": sup,
        "candidates_examined": examined,
        "fates_by_class": {f"{c}|{f}": n for (c, f), n in sorted(fates.items())},
        "draw_log": f"{REL}/draw_log.jsonl",
    }
    for panel in (WIDE, NONWIDE):
        teams = drawn[panel]
        other = drawn[NONWIDE if panel == WIDE else WIDE]
        texts = {c["id"]: c["text"] for c in teams}
        check_label_encodable(list(texts), list(texts.values()), f"the {panel} draw")
        HP.check_distinct(panel, [(f"{tid}.txt", t) for tid, t in texts.items()], {})
        for tid, t in texts.items():
            files[f"teams_{panel}/{tid}.txt"] = t.encode()
        per = {}
        for c in teams:
            w = c["wide"]
            if (panel == WIDE) != w.is_wide:
                raise SystemExit(f"{c['id']}: wide={w.is_wide} in {panel}")
            per[c["id"]] = {"source_file": c["file"], "source_sha256": _sha(c["raw"]), "sha256": _sha(c["text"].encode()),
                            "order_index": c["i"], "kind": w.kind, "wide_features": w.features(),
                            "hp_repaired": bool(c["repairs"]), "team_seed": c["seed"], "repairs": c["repairs"]}
        kinds = collections.Counter(c["wide"].kind for c in teams)
        role = ("the wide panel: ladder-derived teams that hold a species or move the pool lacks, or a rare-state "
                "move; NOT part of U") if panel == WIDE else \
               ("wide72's matched control: non-wide teams from the same source by the same rule; NOT part of U")
        man = {**common, "name": panel, "role": role, "n": len(teams),
               "content_digest": team_set_digest(list(texts.values())),
               "by_kind": {k: kinds.get(k, 0) for k in W.KINDS} if panel == WIDE else {"nonwide": len(teams)},
               "hp_repaired_teams": sum(1 for c in teams if c["repairs"]),
               "hp_repaired_mons": sum(len(c["repairs"]) for c in teams),
               "overlap": overlap_hist(teams, refs, other),
               "teams": per}
        files[f"{panel}_manifest.json"] = (json.dumps(man, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()
    got = collections.Counter(c["class"] for p in (WIDE, NONWIDE) for c in drawn[p])
    if dict(got) != QUOTA:
        raise SystemExit(f"the draw did not fill its quotas: {dict(got)} != {QUOTA}")
    files["draw_log.jsonl"] = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in log).encode()
    return files


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", default=str(SOURCE_DEFAULT), help="the hl_05_26/gen3ou directory")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--supply", action="store_true", help="print the whole-source supply counts; draw nothing")
    g.add_argument("--check", action="store_true", help="exit 1 unless the committed files reproduce")
    a = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    source = Path(a.source).expanduser()
    if a.supply:
        print(json.dumps(supply(source, Refs()), indent=1, sort_keys=True))
        return 0
    files = build(source)
    if a.check:
        have = {}
        for rel in files:
            p = HERE / rel
            have[rel] = p.read_bytes() if p.is_file() else None
        extra = sorted(str(p.relative_to(HERE)) for d in (f"teams_{WIDE}", f"teams_{NONWIDE}")
                       for p in (HERE / d).glob("*") if str(p.relative_to(HERE)) not in files)
        bad = sorted(rel for rel, b in files.items() if have[rel] != b)
        print("reproduces the committed panels" if not bad and not extra else
              f"DOES NOT reproduce the committed panels: {bad[:10]} extra {extra[:10]}")
        return 0 if not bad and not extra else 1
    for d in (f"teams_{WIDE}", f"teams_{NONWIDE}"):
        if (HERE / d).exists() and any((HERE / d).iterdir()):
            raise SystemExit(f"{HERE / d} exists: a registered panel is never redrawn in place")
    for rel, b in files.items():
        (HERE / rel).parent.mkdir(parents=True, exist_ok=True)
        (HERE / rel).write_bytes(b)
    for panel in (WIDE, NONWIDE):
        m = json.loads(files[f"{panel}_manifest.json"])
        print(panel, m["n"], m["content_digest"], json.dumps(m["by_kind"]), "examined", m["candidates_examined"],
              "manifest sha256", _sha(files[f"{panel}_manifest.json"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
