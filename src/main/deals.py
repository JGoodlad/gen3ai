"""DEALS: no registration plays a deal another registration holds, unless one of the two says so
(``designs/tools/deals.md``, the design of record).

A DEAL is what fixes a game before a model moves: both sides' teams and the battle's seed. A read that calls its games
FRESH claims that no other read has played its deals; twice in December 2026 that was prose and it was wrong (AVG's
finals replayed G1's 63 cells, same files and schedule seed 0; H1 OPP-T's control would have replayed G3's). Here the
claim is checked by machine, from the committed files alone.

**What identifies a deal, by family** (:data:`ANCHOR`, :data:`CROSS`):

* ``anchor`` -- a Kakuna unit of a ``main.reads`` spec (``gen3_read_spec_v1``): ``(team set, unit seed, game)``.
  ``main.x35.kakuna`` passes the unit seed as ``--team-seed`` and ``--seed-base``, so the team set and the seed fix
  both sides' team draws and every game's battle seed; game ``g`` of a 20-game unit is the deal a per-game unit ``g``
  plays. The opponent and our model are NOT part of it: they say who plays the deal, so two arms on one deal are
  paired (common random numbers), and the format is ``gen3ou`` throughout. A group's imported models play nothing.
* ``cross`` -- a cell of a ``main.refcal.cross`` registration: ``(the two files' sha256, leg, schedule seed)``. A
  game's seed is ``main.h2h.play.cycle_seed`` of the schedule seed, the two content hashes (order-free) and the
  batch (one a cell); the leg's panel, or the pool, is the team source. Two registrations that share a cell REPLAY
  it game for game.

**The record is derived, never kept by hand** (:func:`survey`): a CLAIM is a committed file that names deals: every
``gen3_read_spec_v1`` JSON under :data:`MEASUREMENTS` (drafts and smoke specs too: a named seed is a taken seed), and
the manifest of every ``main.refcal.spec.REGISTRATIONS`` entry, with that entry's legs and schedule seed.

**The rule.** Two claims that share a deal are refused unless

* ONE of them declares it, in ``deal_reuse.json`` beside its claim file (:data:`SIDECAR`, schema
  :data:`REUSE_SCHEMA`): ``{"reuse": [{"claim": "<file in this directory>", "of": "<the other claim, repo-relative>",
  "deals": <the exact count shared>, "why": "<the design reason, citing the PREREG>"}]}``. The count is checked, so
  a declaration cannot outlive a change of either file; one that shares nothing, or names no claim, is refused too;
* or BOTH were registered before this check (:data:`LEGACY`, a CLOSED list of ``path: sha256``; an entry is only ever
  removed). Their overlaps were prose and are not judged; a legacy file that changes is a new claim.

So FRESH is the default and needs no word: a new registration with no ``deal_reuse.json`` shares no deal with any
committed claim, or it does not land. It is refused in three places, each before a game: ``src/main/deals_test.py``
(the routine gate, so the registration commit cannot ship), ``python -m main.reads check-spec`` and ``plan``, and
``python -m main.refcal.cross plan`` / ``drive`` (:func:`refuse`).

    python -m main.deals check                      # every claim of this checkout; exit 1 names each problem
    python -m main.deals show --claim <file>        # one claim: its deals, who shares them, the entry to paste
    python -m main.deals free --width 40 [--from N] # the lowest block of unit seeds no committed spec names

NOT in the record (``designs/tools/deals.md``): the S lane of a read spec, games played outside a spec or a
registration (a rehearsal, a smoke, Kakuna units planned without a spec, the ``main.x7N`` crosses), and cells that
exist only as ledger rows. STDLIB, ``utils.paths``, ``main.refcal.spec`` and ``main.x35.kakuna``'s grammar only: it sits
under the cross's plan, which must not open a CUDA context, and off the anchor lane's play path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

from utils.paths import repo_path

#: where a committed read spec lives, and the one tree :func:`survey` scans
MEASUREMENTS = "designs/research_state/measurements"
#: the claims registered before the check: ``{"schema", "claims": {repo-relative path: sha256}}``
LEGACY = "designs/research_state/deal_claims_legacy.json"
LEGACY_SCHEMA = "gen3_deal_claims_legacy_v1"
#: a directory's declarations of reuse, beside the claim files they speak for
SIDECAR = "deal_reuse.json"
REUSE_SCHEMA = "gen3_deal_reuse_v1"
READ_SPEC_SCHEMA = "gen3_read_spec_v1"
ANCHOR, CROSS = "anchor", "cross"
#: a spec is small; a larger JSON under the tree is a record and is never opened
_SPEC_MAX_BYTES = 1 << 20

Deal = Tuple[Any, ...]


class DealError(Exception):
    """A claim that shares a deal nobody declared, or a declaration that is not one."""


@dataclass(frozen=True)
class Claim:
    """One committed file that names deals. ``path`` (repo-relative, posix) is its identity."""
    path: str
    family: str
    #: the spec's ``read`` id, or the registration's name
    name: str
    sha256: str
    deals: FrozenSet[Deal]
    #: ``cross`` only: the row id each cell is played for (what a refusal names)
    rows: Mapping[Deal, str] = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True)
class Reuse:
    """Two claims that share ``deals`` deals. ``status``: ``declared`` (a sidecar names the pair and the count),
    ``legacy`` (both registered before the check) or ``UNDECLARED`` (refused)."""
    a: str
    b: str
    deals: int
    status: str
    what: str
    why: str = ""


@dataclass(frozen=True)
class Problem:
    """Why the tree is refused; ``claims`` are the claim paths it concerns (``()`` = the tree's own)."""
    claims: Tuple[str, ...]
    text: str


@dataclass(frozen=True)
class Survey:
    claims: Dict[str, Claim]
    reuse: Tuple[Reuse, ...]
    legacy: FrozenSet[str]
    problems: Tuple[Problem, ...]

    def problems_of(self, path: str) -> List[str]:
        return [p.text for p in self.problems if path in p.claims]

    def standing(self, path: str) -> Dict[str, Any]:
        """One claim's standing, as ``check-spec`` and ``show`` print it."""
        c = self.claims[path]
        shared = [{"with": r.b if r.a == path else r.a, "deals": r.deals, "status": r.status, "what": r.what,
                   **({"why": r.why} if r.why else {})} for r in self.reuse if path in (r.a, r.b)]
        return {"checked": True, "claim": path, "family": c.family, "deals": len(c.deals), "legacy": path in self.legacy,
                "fresh": not shared, "shared": shared, "problems": self.problems_of(path)}


# ----------------------------------------------------------------------------------------------- the deals of a file
def anchor_deals(doc: Mapping[str, Any]) -> FrozenSet[Deal]:
    """The ``(team set, unit seed, game)`` a read spec's anchor groups PLAY (module docstring). The grammar is
    ``main.x35.kakuna``'s own, as ``main.reads.spec`` reads it; anything else raises (``KakunaError``, ``KeyError``,
    ``TypeError``, ``ValueError``), which :func:`survey` reports as a claim it cannot read."""
    from main.x35.kakuna import UNIT_GAMES, parse_teamsets, parse_unit_seeds

    out = set()
    for g in (doc.get("anchor") or {}).values():
        imported = set((g.get("import") or {}).get("models") or ())
        if not [m for m in g["models"] if m not in imported]:
            continue                                   # every cell of the group is another state's: nothing is played
        seeds = g["unit_seeds"]
        seeds = parse_unit_seeds(",".join(str(s) for s in seeds) if isinstance(seeds, list) else str(seeds))
        games = g.get("games")
        for ts in parse_teamsets(",".join(g["teamsets"])):
            for s in seeds:
                for n in (range(UNIT_GAMES) if games is None else games[str(s)]):
                    out.add((ts, int(s), int(n)))
    return frozenset(out)


def cross_cells(doc: Mapping[str, Any], legs: Sequence[str], schedule_seed: int) -> Dict[Deal, str]:
    """``{(lower sha256, higher sha256, leg, schedule seed): row id}`` of a cross manifest: every row against every
    reference on the row's own ``legs`` (else the registration's). A row or reference with no sha256 yet (a slot an
    amendment fills) names no cell."""
    out: Dict[Deal, str] = {}
    refs = [r["sha256"] for r in doc.get("references") or () if _is_sha(r.get("sha256"))]
    for e in doc.get("calibrated") or ():
        if not _is_sha(e.get("sha256")):
            continue
        for leg in e.get("legs") or legs:
            for ref in refs:
                lo, hi = sorted((e["sha256"], ref))
                out[(lo, hi, str(leg), int(schedule_seed))] = str(e.get("id"))
    return out


def _is_sha(x: Any) -> bool:
    return isinstance(x, str) and len(x) == 64 and all(ch in "0123456789abcdef" for ch in x)


def _ranges(xs: Iterable[int]) -> str:
    out: List[str] = []
    lo = prev = None
    for x in sorted(set(xs)):
        if prev is not None and x == prev + 1:
            prev = x
            continue
        if lo is not None:
            out.append(str(lo) if lo == prev else f"{lo}-{prev}")
        lo = prev = x
    if lo is not None:
        out.append(str(lo) if lo == prev else f"{lo}-{prev}")
    return ",".join(out)


def describe(family: str, deals: Iterable[Deal], rows: Optional[Mapping[Deal, str]] = None) -> str:
    """The shared deals in a reader's words: the unit seeds of each team set, or the cells of each leg and seed."""
    deals = sorted(deals)
    if family == ANCHOR:
        by: Dict[str, List[Deal]] = {}
        for d in deals:
            by.setdefault(d[0], []).append(d)
        return "; ".join(f"{ts}: unit seeds {_ranges(d[1] for d in ds)} ({len(ds)} games)" for ts, ds in by.items())
    legs: Dict[Tuple[int, str], int] = {}
    for d in deals:
        legs[(d[3], d[2])] = legs.get((d[3], d[2]), 0) + 1
    seeds = sorted({s for s, _leg in legs})
    text = "; ".join(f"schedule seed {s}: " + ", ".join(f"{leg} {n} cells" for (s2, leg), n in legs.items() if s2 == s)
                     for s in seeds)
    ids = sorted({rows[d] for d in deals if d in rows}) if rows else []
    return text + (f"; rows {', '.join(ids)}" if ids else "")


# ------------------------------------------------------------------------------------------------------- the claims
def root_of(path: "str | Path") -> Optional[Path]:
    """The checkout whose :data:`MEASUREMENTS` tree holds ``path`` (None = the file is under none: not a claim)."""
    p = Path(path).resolve()
    tail = Path(MEASUREMENTS).parts
    for anc in p.parents:
        if anc.parts[-len(tail):] == tail:
            return Path(*anc.parts[:-len(tail)])
    return None


def _rel(root: Path, path: Path) -> Optional[str]:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None


def _claims(root: Path, registrations: Mapping[str, Any]) -> Tuple[Dict[str, Claim], List[Problem]]:
    claims: Dict[str, Claim] = {}
    probs: List[Problem] = []
    tree = root / MEASUREMENTS
    for f in sorted(tree.rglob("*.json")) if tree.is_dir() else ():
        if not f.is_file() or f.stat().st_size > _SPEC_MAX_BYTES:
            continue
        b = f.read_bytes()
        if READ_SPEC_SCHEMA.encode() not in b:
            continue
        try:
            doc = json.loads(b)
        except ValueError:
            continue
        if not (isinstance(doc, dict) and doc.get("schema") == READ_SPEC_SCHEMA):
            continue
        rel = f.relative_to(root).as_posix()
        try:
            deals = anchor_deals(doc)
        except Exception as exc:                       # noqa: BLE001 - any malformed group: named, never skipped
            probs.append(Problem((rel,), f"{rel}: its anchor groups cannot be read ({type(exc).__name__}: {exc}), so "
                                         f"the deals it names are unknown"))
            continue
        claims[rel] = Claim(rel, ANCHOR, str(doc.get("read")), hashlib.sha256(b).hexdigest(), deals)
    for name, reg in registrations.items():
        f = Path(reg.manifest) if Path(reg.manifest).is_absolute() else root / reg.manifest
        rel = _rel(root, f)
        if rel is None:
            continue                                   # a manifest outside this tree (a test's stand-in) claims nothing here
        if not f.is_file():
            probs.append(Problem((), f"registration {name}: its manifest {rel} is not in this checkout, so the cells "
                                     f"it names are unknown"))
            continue
        b = f.read_bytes()
        try:
            cells = cross_cells(json.loads(b), reg.legs, reg.schedule_seed)
        except Exception as exc:                       # noqa: BLE001
            probs.append(Problem((rel,), f"{rel}: the manifest cannot be read ({type(exc).__name__}: {exc}), so the "
                                         f"cells it names are unknown"))
            continue
        if rel in claims:
            probs.append(Problem((rel,), f"{rel}: the manifest of two registrations ({claims[rel].name}, {name})"))
            continue
        claims[rel] = Claim(rel, CROSS, name, hashlib.sha256(b).hexdigest(), frozenset(cells), cells)
    return claims, probs


def _legacy(root: Path, claims: Mapping[str, Claim], given: Optional[Mapping[str, str]]) -> Tuple[FrozenSet[str],
                                                                                                 List[Problem]]:
    probs: List[Problem] = []
    if given is None:
        f = root / LEGACY
        if not f.is_file():
            return frozenset(), probs
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
            given = dict(doc["claims"]) if doc.get("schema") == LEGACY_SCHEMA else None
        except (ValueError, KeyError, TypeError, AttributeError):
            given = None
        if given is None:
            return frozenset(), [Problem((), f"{LEGACY}: not a {LEGACY_SCHEMA} file")]
    ok = set()
    for path, sha in given.items():
        c = claims.get(path)
        if c is None:
            probs.append(Problem((path,), f"{LEGACY} names {path}, which is no claim of this checkout: remove the entry"))
        elif c.sha256 != sha:
            probs.append(Problem((path,), f"{path} changed since it was listed in {LEGACY} (sha256 {c.sha256[:12]}, "
                                          f"listed {str(sha)[:12]}): it is a new claim now; remove the entry and "
                                          f"declare what it shares"))
        else:
            ok.add(path)
    return frozenset(ok), probs


def _declared(root: Path, claims: Mapping[str, Claim]) -> Tuple[Dict[FrozenSet[str], Dict[str, Any]], List[Problem]]:
    out: Dict[FrozenSet[str], Dict[str, Any]] = {}
    probs: List[Problem] = []
    tree = root / MEASUREMENTS
    for f in sorted(tree.rglob(SIDECAR)) if tree.is_dir() else ():
        rel = f.relative_to(root).as_posix()
        here = f.parent.relative_to(root).as_posix()
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except ValueError as exc:
            probs.append(Problem((), f"{rel}: not JSON ({exc})"))
            continue
        entries = doc.get("reuse") if isinstance(doc, dict) else None
        if not isinstance(doc, dict) or doc.get("schema") != REUSE_SCHEMA or set(doc) != {"schema", "reuse"} \
                or not isinstance(entries, list) or not entries:
            probs.append(Problem((), f"{rel}: not {{\"schema\": \"{REUSE_SCHEMA}\", \"reuse\": [a declaration, ...]}}"))
            continue
        for n, e in enumerate(entries):
            w = f"{rel} reuse[{n}]"
            if not isinstance(e, dict) or set(e) != {"claim", "of", "deals", "why"}:
                probs.append(Problem((), f"{w}: exactly the fields claim, of, deals, why"))
                continue
            claim, of, count, why = e["claim"], e["of"], e["deals"], e["why"]
            mine = f"{here}/{claim}" if isinstance(claim, str) else None
            named = tuple(x for x in (mine, of) if isinstance(x, str))
            if mine is None or "/" in claim or mine not in claims:
                probs.append(Problem(named, f"{w}: claim {claim!r} is not a claim file of this directory"))
            elif not isinstance(of, str) or of not in claims or of == mine:
                probs.append(Problem(named, f"{w}: of {of!r} is not another claim of this checkout (a repo-relative "
                                            f"read spec or cross manifest)"))
            elif isinstance(count, bool) or not isinstance(count, int) or count < 1:
                probs.append(Problem(named, f"{w}: deals {count!r} is not a positive count"))
            elif not isinstance(why, str) or not why.strip():
                probs.append(Problem(named, f"{w}: why is empty (the design reason, citing the PREREG)"))
            elif frozenset((mine, of)) in out:
                probs.append(Problem(named, f"{w}: {mine} and {of} are declared twice (once is the record)"))
            else:
                out[frozenset((mine, of))] = {"deals": count, "why": why.strip(), "at": w}
    return out, probs


def survey(root: Optional[Path] = None, *, registrations: Optional[Mapping[str, Any]] = None,
           legacy: Optional[Mapping[str, str]] = None) -> Survey:
    """Every claim of the checkout ``root`` (default: this code's), every pair that shares a deal, and every problem
    (module docstring, "The rule"). ``registrations`` defaults to ``main.refcal.spec.REGISTRATIONS``; ``legacy`` to
    the checkout's :data:`LEGACY` file (absent = none)."""
    if registrations is None:
        from main.refcal.spec import REGISTRATIONS as registrations
    root = Path(root) if root is not None else repo_path()
    claims, probs = _claims(root, registrations)
    old, more = _legacy(root, claims, legacy)
    probs += more
    declared, more = _declared(root, claims)
    probs += more
    reuse: List[Reuse] = []
    paths = sorted(claims)
    for i, a in enumerate(paths):
        for b in paths[i + 1:]:
            ca, cb = claims[a], claims[b]
            shared = ca.deals & cb.deals if ca.family == cb.family else frozenset()
            decl = declared.pop(frozenset((a, b)), None)
            if not shared:
                if decl is not None:
                    probs.append(Problem((a, b), f"{decl['at']}: {a} and {b} share no deal: remove the declaration"))
                continue
            what = describe(ca.family, shared, ca.rows)
            if decl is not None and decl["deals"] != len(shared):
                probs.append(Problem((a, b), f"{decl['at']}: declares {decl['deals']} shared deals, and {a} and {b} "
                                             f"share {len(shared)} ({what})"))
            if decl is not None:
                reuse.append(Reuse(a, b, len(shared), "declared", what, decl["why"]))
            elif a in old and b in old:
                reuse.append(Reuse(a, b, len(shared), "legacy", what))
            else:
                reuse.append(Reuse(a, b, len(shared), "UNDECLARED", what))
                new = b if a in old else a
                probs.append(Problem((a, b), (
                    f"UNDECLARED REUSE: {a} and {b} share {len(shared)} deals ({what}). Deals called fresh are not: "
                    f"take others (a free block of unit seeds: python -m main.deals free; a cross: another "
                    f"schedule_seed), or declare the reuse in {Path(new).parent.as_posix()}/{SIDECAR}: "
                    + json.dumps({"claim": Path(new).name, "of": a if new == b else b, "deals": len(shared),
                                  "why": "<the design reason, citing the PREREG>"}))))
    return Survey(claims, tuple(reuse), old, tuple(probs))


def refuse(path: "str | Path") -> Dict[str, Any]:
    """The hook of ``check-spec``, ``main.reads plan`` and the cross's plan: the standing of the claim file ``path``
    in ITS OWN checkout, or :class:`DealError` naming every problem that concerns it. A file under no
    :data:`MEASUREMENTS` tree is not a claim and is not checked (a state's copy, a test's stand-in): only a
    committed spec or manifest registers deals."""
    root = root_of(path)
    if root is None:
        return {"checked": False, "why": f"not under {MEASUREMENTS}: only a committed spec or manifest claims deals"}
    rel = Path(path).resolve().relative_to(root.resolve()).as_posix()
    s = survey(root)
    probs = s.problems_of(rel)
    if probs:
        raise DealError("; ".join(probs))
    if rel not in s.claims:
        return {"checked": False, "why": f"{rel} names no deal this check reads (no {READ_SPEC_SCHEMA} spec, no "
                                         f"registered cross manifest)"}
    return s.standing(rel)


def free_block(s: Survey, width: int, start: int = 0) -> Tuple[int, int]:
    """``(first, last)`` of the lowest block of ``width`` consecutive unit seeds at or above ``start`` that no anchor
    claim names on ANY team set (the rule G3 SIXES, H1 OPP-T and COOL registered by hand)."""
    if width < 1 or start < 0:
        raise DealError(f"a block of {width} seeds from {start}: width >= 1, start >= 0")
    named = {d[1] for c in s.claims.values() if c.family == ANCHOR for d in c.deals}
    first = start
    while True:
        hit = [x for x in range(first, first + width) if x in named]
        if not hit:
            return first, first + width - 1
        first = hit[-1] + 1


# ---------------------------------------------------------------------------------------------------------- the CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.deals", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="every claim of this checkout; exit 1 names each problem")
    sh = sub.add_parser("show", help="one claim: its deals, who shares them, its problems (exit 1 on any)")
    sh.add_argument("--claim", required=True, help="a committed read spec or cross manifest")
    fr = sub.add_parser("free", help="the lowest block of unit seeds no committed read spec names")
    fr.add_argument("--width", type=int, required=True)
    fr.add_argument("--from", dest="start", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "show":
            root = root_of(a.claim)
            rel = _rel(root, Path(a.claim)) if root is not None else None
            s = survey(root) if root is not None else None
            if s is None or rel not in s.claims:
                print(f"{a.claim}: not a claim (a {READ_SPEC_SCHEMA} spec or a registered cross manifest under "
                      f"{MEASUREMENTS})", file=sys.stderr)
                return 2
            out = s.standing(rel)
            print(json.dumps(out, indent=1))
            return 1 if out["problems"] else 0
        s = survey()
        if a.cmd == "free":
            first, last = free_block(s, a.width, a.start)
            named = _ranges(d[1] for c in s.claims.values() if c.family == ANCHOR for d in c.deals)
            print(f"unit seeds named by a committed read spec (any team set): {named}")
            print(f"FREE BLOCK: {first}-{last}" + ("" if first == a.start else f" (not {a.start}-"
                                                                             f"{a.start + a.width - 1}: taken)"))
            return 0
    except DealError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    by = {k: sum(1 for r in s.reuse if r.status == k) for k in ("declared", "legacy", "UNDECLARED")}
    print(f"{len(s.claims)} claims ({sum(1 for c in s.claims.values() if c.family == ANCHOR)} read specs, "
          f"{sum(1 for c in s.claims.values() if c.family == CROSS)} cross manifests; {len(s.legacy)} legacy); pairs "
          f"that share a deal: {by['declared']} declared, {by['legacy']} legacy, {by['UNDECLARED']} UNDECLARED")
    for r in s.reuse:
        if r.status != "legacy":
            print(f"  {r.status}: {r.a} / {r.b}: {r.deals} deals ({r.what})" + (f" -- {r.why}" if r.why else ""))
    for p in s.problems:
        print(f"PROBLEM: {p.text}", file=sys.stderr)
    return 1 if s.problems else 0


if __name__ == "__main__":
    sys.exit(main())
