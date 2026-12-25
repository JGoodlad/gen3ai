"""The drift scan's SOURCE CENSUS: every message kind, tag and text a gen 3 battle can print, read off the Showdown
source it executes, with a fingerprint of that source — so a change upstream is NAMED even when every replay
still reads.

The scan's older source check (``main.live.effect_scan``) derives the lines of four effect keywords and executes
them. It could not see the change that refused Mirror Move and Assist on 2026-12-25 (a ``[from]`` tag on a ``|move|``
line), and no replay scan can see a rule that changed without a new line (Encore lasting one turn less). This module
reads the WHOLE of what gen 3 runs (``agents.observation.gen3_effect_sources.reachable_spans``: each gen3-legal
entry's handlers in the layer of the mod chain gen 3 takes them from, plus ``sim/*.ts`` and the chain's
``scripts.ts`` / ``rulesets.ts`` whole, plus the server's battle room) and takes five things off it:

* **keywords** — the first argument of every ``add`` / ``addMove`` / ``addSplit`` call, and the keyword of every
  line the battle room writes itself (``|-message|`` for a forfeit, ``|inactive|``, ``|bigerror|``);
* **tags** — every bracket tag an emission can carry, per keyword: ``[from] ability:*``, ``[from] psn``, ``[of]``,
  ``[still]`` (``attrLastMove``), and every tag the source builds as text (``attrs += `|[from] ${…}```). A COMPUTED
  ``[from]`` keeps its expression verbatim, because that expression IS the form the line takes (``[from]
  ${sourceEffect.fullname}`` is how the called-move tag changed);
* **texts** — every ``-hint`` / ``-message`` / ``message`` / ``bigerror`` text;
* **callers** — every gen3-legal move or condition that makes a Pokemon use another move (``useMove(``): the
  ``|move|…|[from] <Caller>`` class;
* **code** — a hash of every span, keyed ``file::entry.key``: the list of what changed upstream, to the handler.

Three checks (:func:`check`):

1. **every keyword is one the reader knows** (it answers ``unknown protocol keyword`` to none of them) — a new
   message kind upstream FAILS here before any game prints it;
2. **every caller reads in both tag forms** (``[from] <Name>`` and ``[from] move: <Name>``), executed on the live
   reader as ``effect_scan`` executes its lines;
3. **nothing differs from the committed baseline** (``source_census_baseline.json``, the census of the last master
   commit a person or agent REVIEWED): each new or vanished keyword, tag, text and caller, and each changed span of
   code, is listed. A difference is not by itself a reader bug; it is the instruction to read the upstream change,
   teach the reader what it needs, and re-baseline (``python -m main.live.source_census baseline --showdown <dir>
   --commit <sha>``) in the same commit.

    python -m main.live.source_census check --showdown <checkout>      # exit 0 = no difference, 1 = named ones
    python -m main.live.source_census show --showdown <checkout>       # the census as JSON
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agents.observation import gen3_effect_sources as G
from utils.paths import src_path

BASELINE = src_path("main", "live", "source_census_baseline.json")
SCHEMA = "gen3_source_census_v1"
ROOM_FILE = "server/room-battle.ts"

#: Keywords the source census finds in ``sim/`` that no gen 3 battle can print AND that the reader's schema does not
#: hold at all, each with the guard that proves it. A keyword the reader knows and refuses as impossible in gen 3
#: (``-mega``, ``swap``) needs no entry; a keyword in neither class FAILS the check.
NOT_GEN3_KEYWORDS: Dict[str, str] = {
    "-candynamax": "`sim/battle.ts` endTurn: only `if (this.gameType === 'multi')` and `side.canDynamaxNow()`; gen 3 "
                   "OU is singles and has no Dynamax",
}

_CALL = re.compile(r"\b(addMove|addSplit|add|attrLastMove|hint)\(")
_KW = re.compile(r"^-?[a-z][a-z:]*$")
_ROOM_LINE = re.compile(r"[`'\"]\|(-?[a-z][a-z:]*)\|")
_STR = re.compile(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"|`((?:[^`\\]|\\.)*)`")
_TEXT_KW = ("-hint", "-message", "message", "bigerror")
_TAG_TEXT = re.compile(r"^\|\[[a-z]+\]")


def _code(text: str) -> str:
    """``text`` with its ``//`` comments blanked (same length, same lines): an apostrophe in a comment would
    otherwise open a string. A ``//`` counts as a comment when the line before it has balanced quotes."""
    out = []
    for line in text.split("\n"):
        at = line.find("//")
        while at >= 0:
            head = line[:at]
            if all(head.count(q) % 2 == 0 for q in "'\"`") and not head.rstrip().endswith(":"):
                line = head + " " * (len(line) - at)
                break
            at = line.find("//", at + 2)
        stripped = line.lstrip()
        if stripped.startswith(("*", "/*")):
            line = " " * len(line)
        out.append(line)
    return "\n".join(out)


def _strings(expr: str) -> List[str]:
    return [next(g for g in m.groups() if g is not None) for m in _STR.finditer(expr)]


def _tag(expr: str) -> Optional[str]:
    """An argument expression as a TAG (``None``: not one). A literal or template that starts with ``[``; a
    ``[from]`` keeps its kind (``item:*`` / ``ability:*`` / ``move:*``), its bare text, or — computed — its
    expression."""
    e = " ".join(expr.split())
    if len(e) < 3 or e[0] not in "'\"`" or e[1] != "[":
        return None
    body = e[1:]
    end = body.find("]")
    if end < 0:
        return None
    name, rest = body[: end + 1], body[end + 1:]
    close = rest.find(e[0])
    inner, after = (rest[:close], rest[close + 1:]) if close >= 0 else (rest, "")
    inner = inner.strip()
    if name != "[from]":
        return name + ("*" if inner or after.strip() else "")
    if "${" in inner or after.strip():
        for kind in ("item:", "ability:", "move:"):
            if inner.startswith(kind):
                return f"[from] {kind}*"
        return f"[from] {inner}{' ' + after.strip() if after.strip() else ''}"
    kind = inner.split(":", 1)[0] if ":" in inner else None
    return f"[from] {kind}:*" if kind in ("item", "ability", "move") else f"[from] {inner}"


def census(showdown_root: Path) -> Dict[str, Any]:
    """The census of the Showdown tree at ``showdown_root`` (see the module doc)."""
    root = Path(showdown_root)
    keywords: Dict[str, int] = {}
    tags: Dict[str, int] = {}
    texts: Dict[str, int] = {}
    computed_keywords: Dict[str, int] = {}
    callers: Dict[str, List[str]] = {}
    code: Dict[str, str] = {}

    def bump(d: Dict[str, int], k: str) -> None:
        d[k] = d.get(k, 0) + 1

    def emission(kw_expr: str, rest: List[str]) -> None:
        kws = [G.literal(kw_expr)] if G.literal(kw_expr) is not None else \
            [s for s in _strings(kw_expr) if _KW.match(s)]
        if not kws:
            bump(computed_keywords, " ".join(kw_expr.split()))
            return
        for kw in kws:
            bump(keywords, kw)
            for a in rest:
                t = _tag(a)
                if t is not None:
                    bump(tags, f"{kw} {t}")
            if kw in _TEXT_KW and rest:
                bump(texts, f"{kw}: {' '.join(rest[0].split())}")

    for sp in G.reachable_spans(root):
        key = f"{sp.file}::{sp.entry}.{sp.key}" if sp.entry else sp.file
        code[key] = hashlib.sha256(sp.text.encode("utf-8")).hexdigest()[:16]
        if sp.entry and ".useMove(" in sp.text and sp.kind in ("moves", "conditions"):
            callers.setdefault(sp.entry, []).append(sp.file)
        # a tag built as TEXT rather than passed as an argument (`attrs += `|[from] ${…}``, the called-move tag)
        text = _code(sp.text)
        for m in _STR.finditer(text):
            quote = m.group(0)[0]
            body = next(g for g in m.groups() if g is not None)
            if _TAG_TEXT.match(body):
                t = _tag(quote + body.lstrip("|") + quote)
                if t is not None:
                    bump(tags, f"(text) {t}")
        for m in _CALL.finditer(text):
            try:
                args, _ = G.split_args(text, m.end())
            except ValueError:
                continue
            fn = m.group(1)
            if fn == "attrLastMove":
                for a in args:
                    t = _tag(a)
                    if t is not None:
                        bump(tags, f"move {t}")
            elif fn == "hint":
                if args:
                    bump(keywords, "-hint")
                    bump(texts, f"-hint: {' '.join(args[0].split())}")
            elif fn == "addSplit":
                for arr in args[1:]:
                    if arr.startswith("["):
                        inner, _ = G.split_args(arr, 1)
                        if inner:
                            emission(inner[0], inner[1:])
            elif args and (G.literal(args[0]) is not None or any(_KW.match(s) for s in _strings(args[0]))):
                emission(args[0], args[1:])
            elif args and fn == "addMove":
                emission(args[0], args[1:])
    room = root / ROOM_FILE
    room_keywords: Dict[str, int] = {}
    if room.exists():
        text = room.read_text(encoding="utf-8", errors="replace")
        code[ROOM_FILE] = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        for line in text.split("\n"):
            if "add(" in line or "send" in line:
                for m in _ROOM_LINE.finditer(line):
                    bump(room_keywords, m.group(1))
                    for kw in _TEXT_KW:
                        if m.group(1) == kw:
                            bump(texts, f"{kw} (room): {' '.join(line.strip().split())}")
    return {"schema": SCHEMA, "keywords": dict(sorted(keywords.items())), "room_keywords": dict(sorted(room_keywords.items())),
            "computed_keywords": dict(sorted(computed_keywords.items())), "tags": dict(sorted(tags.items())),
            "texts": dict(sorted(texts.items())), "callers": {k: sorted(set(v)) for k, v in sorted(callers.items())},
            "code": dict(sorted(code.items()))}


def diff(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Dict[str, List[str]]]:
    """Section → ``{"added", "removed", "changed"}`` (the keys; ``changed`` only for ``code``). Site COUNTS are not
    compared: a second call site of a known line is not a new line."""
    out: Dict[str, Dict[str, List[str]]] = {}
    for sec in ("keywords", "room_keywords", "computed_keywords", "tags", "texts", "callers", "code"):
        b, n = base.get(sec, {}), new.get(sec, {})
        d = {"added": sorted(set(n) - set(b)), "removed": sorted(set(b) - set(n)),
             "changed": sorted(k for k in set(b) & set(n) if sec == "code" and b[k] != n[k])}
        if any(d.values()):
            out[sec] = d
    return out


def unknown_keywords(keywords: List[str]) -> List[str]:
    """The keywords the live reader does not know at all (its ``unknown protocol keyword`` refusal). One it knows
    and refuses as impossible in gen 3 (``-mega``) is not unknown: its gen guard is the simulator's code."""
    from main.live.effect_scan import PREAMBLE
    from main.live.reader import ROOM_SKIP, LiveReader, ReaderRefusal

    bad: List[str] = []
    reader = LiveReader()
    try:
        for kw in keywords:
            if kw in ROOM_SKIP or kw in NOT_GEN3_KEYWORDS or kw in ("request", ""):
                continue
            try:
                reader.open("p1", "p1user", None)
                reader.feed(list(PREAMBLE))
                reader.feed([f"|{kw}|p2a: Snorlax"])
            except ReaderRefusal as exc:
                if "unknown protocol keyword" in str(exc):
                    bad.append(kw)
                reader.close()
                reader = LiveReader()
    finally:
        reader.close()
    return bad


def caller_lines(callers: List[str]) -> Dict[str, List[str]]:
    """Each caller id → the writes that show it calling a move in the bare and in the full-name tag form."""
    from agents import gen3_data

    out: Dict[str, List[str]] = {}
    moves = gen3_data.moves.raw()
    for cid in callers:
        name = (moves.get(cid) or {}).get("name")
        if not name:
            continue
        for tag in (f"[from] {name}", f"[from] move: {name}"):
            out[f"{cid} {tag}"] = [f"|move|p2a: Snorlax|{name}|p2a: Snorlax", f"|move|p2a: Snorlax|Tackle|p1a: Zappy|{tag}"]
    return out


def refused_callers(callers: List[str]) -> Dict[str, str]:
    """The caller forms the live reader refuses or cannot encode (absent = it reads)."""
    from main.live.effect_scan import PREAMBLE
    from main.live.reader import LiveReader, ReaderRefusal

    bad: Dict[str, str] = {}
    reader = LiveReader()
    try:
        for label, lines in caller_lines(callers).items():
            try:
                reader.open("p1", "p1user", None)
                reader.feed(list(PREAMBLE))
                reader.feed(lines)
                err = reader.probe()
                if err is not None:
                    bad[label] = f"encode: {err}"
            except ReaderRefusal as exc:
                bad[label] = f"refused ({exc.kind}): {exc}"
                reader.close()
                reader = LiveReader()
    finally:
        reader.close()
    return bad


def load_baseline(path: Path = BASELINE) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check(showdown_root: str, *, baseline: Optional[Path] = None, label: str = "") -> Tuple[int, Dict[str, Any]]:
    """The drift gate's SOURCE CENSUS check → ``(0 clean | 1 findings, the report)``. Prints what it finds."""
    root = Path(showdown_root)
    label = label or str(root)
    new = census(root)
    base = load_baseline(baseline or BASELINE)
    report: Dict[str, Any] = {"baseline_commit": base.get("commit"), "diff": diff(base["census"], new)}
    report["unknown_keywords"] = unknown_keywords(sorted(set(new["keywords"]) | set(new["room_keywords"])))
    report["refused_callers"] = refused_callers(sorted(new["callers"]))
    print(f"[census] {label}: {len(new['keywords'])} keywords, {len(new['tags'])} keyword+tag forms, "
          f"{len(new['texts'])} texts, {len(new['callers'])} move callers, {len(new['code'])} spans of gen 3 code; "
          f"baseline = master {str(base.get('commit'))[:8]}")
    bad = False
    if report["unknown_keywords"]:
        bad = True
        print(f"[census] ✗ message kinds the live reader does NOT know: {report['unknown_keywords']} — classify each "
              "in src/rust_sim/src/core_events/schema.rs (read it, or declare what it carries and why we use none "
              "of it), with a test built from a real line")
    for form, why in report["refused_callers"].items():
        bad = True
        print(f"[census] ✗ a called move the live reader refuses: {form}: {why[:160]}")
    for sec, d in report["diff"].items():
        bad = True
        n = sum(len(v) for v in d.values())
        print(f"[census] ✗ {sec}: {n} difference(s) from the baseline")
        for kind in ("added", "removed", "changed"):
            for k in d[kind][:25]:
                print(f"     {kind:8s} {k}")
            if len(d[kind]) > 25:
                print(f"     … and {len(d[kind]) - 25} more {kind}")
    if report["diff"]:
        print("[census]   what to do: read the upstream change behind each line (the report names the handler), teach "
              "the reader a new or changed message with a regression test, record a changed RULE where the "
              "simulator's owner will see it, then re-baseline: python -m main.live.source_census baseline "
              "--showdown <dir> --commit <sha>")
    if not bad:
        print("[census] ✓ the source gen 3 executes prints nothing the baseline does not, and is unchanged.")
    return (1 if bad else 0), report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.live.source_census", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "show", "baseline"):
        p = sub.add_parser(name)
        p.add_argument("--showdown", required=True, help="a Showdown checkout holding sim/, data/ (and server/)")
        if name == "baseline":
            p.add_argument("--commit", required=True, help="the checkout's commit (recorded in the baseline)")
        if name == "check":
            p.add_argument("--baseline", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "show":
        print(json.dumps(census(Path(a.showdown)), indent=1, sort_keys=True))
        return 0
    if a.cmd == "baseline":
        BASELINE.write_text(json.dumps({"schema": SCHEMA, "commit": a.commit, "census": census(Path(a.showdown))},
                                       indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[census] baseline written: {BASELINE} (master {a.commit[:8]})")
        return 0
    rc, _ = check(a.showdown, baseline=Path(a.baseline) if a.baseline else None)
    return rc


if __name__ == "__main__":
    sys.exit(main())
