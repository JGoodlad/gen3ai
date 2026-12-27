"""Protocol-drift gate for LIVE play: parse real gen3ou replays from the public replay archive through the reader
the live client runs.

Why this exists
---------------
Every battle we have ever parsed came from a Showdown pinned in ``deps/pokemon-showdown``. The public server runs
current master, and the live reader REFUSES any keyword it does not know BY DESIGN (``core_events::LineError::
UnknownKeyword``) — a tripwire that is correct for a closed local sim and fatal on an open one: the refusal is a T28
halt (``main.live.halt``), and the game is lost on the timer.

So before a live session, MEASURE the drift instead of arguing about it. The replay archive is a public read-only HTTP
endpoint — no account, no websocket, no rules exposure — and its logs are the same protocol stream a live battle room
carries, minus the ``|request|`` frames.

Since P6 of the poke-env retirement (2026-10-08) every check runs on the RUST stack (the Python battle layer it used
to replay through — ``battle_event.classify``, ``Gen3Battle``, ``gen3_effects`` — is the client nobody runs). Six
checks, all run:

* **read** (keyword + structural) — each replay is read from BOTH seats by the live reader (``main.live.replay_scan``'s
  ``scan_one``: ``live_reader`` → ``pokesim::side_reader``, the live client's own line filter): an unknown keyword or
  an argument SHAPE the chain cannot fold is a refusal, named with the line;
* **encoder (replayed)** — after every turn the seat's reading is ENCODED (``PROBE``): an effect, volatile or status
  the encoder cannot classify surfaces here rather than mid-battle;
* **encoder (source)** — replays only show what a day's games happened to do, so the effect lines are ALSO derived
  from the Showdown source the public server runs (``agents.observation.gen3_effect_sources``' text scan) and each is
  read + encoded by the same reader (``main.live.effect_scan``). ``--showdown DIR`` names a checkout; by default a
  sparse shallow clone of master is kept under ``--cache``. ``--no-effects`` skips it (offline);
* **format spec** — the same master checkout's gen3ou entry, gen-3 ``Standard``, Uber tier and clause bodies against
  ``agents.gen3_data.format_spec`` (``main.format_drift``): a ban or clause the ladder added or dropped since the
  spec was written FAILS (``--no-format-spec`` skips it);
* **source census** — every message kind, tag, text and move caller the gen 3 source can print, and a fingerprint
  of every handler gen 3 executes, against the census of the last master commit that was REVIEWED
  (``main.live.source_census``): a keyword the reader does not know, a caller it refuses in either tag form, or any
  difference from the baseline FAILS, so a changed rule is reported even when every replay still reads
  (``--no-census`` skips it);
* **generated games** — master's own simulator, built from the same clone with the pinned ``esbuild`` (no package is
  installed), plays ``--sim-games`` gen3ou games on random legal teams; the reader reads each from both seats as a
  live client would, every ``|request|`` included, and its reading is compared with the simulator's truth
  (``main.live.sim_scan``; ``--sim-games 0`` skips it).

Run::

    python src/main/ladder_drift_scan.py --n 60
    python src/main/ladder_drift_scan.py --n 200 --format gen3ou --cache /tmp/psreplays
    python src/main/ladder_drift_scan.py --regular          # the regular check (scripts/ops/ladder_drift_regular.sh)

Exit 0 = clean, exit 1 = drift found (with the offending lines named).

**The regular check** (``--regular``; ``designs/ops/ladder_drift_regular.md``; a daily user timer runs
``scripts/ops/ladder_drift_regular.sh run``): the same six checks on 60 replays and 200 generated games, the whole
output and each check's verdict written to ``--report`` (default ``~/.local/state/gen3ai/ladder_drift_regular.json``,
with the readable text beside it as ``.txt``). It can REVOKE the ladder's green and never grants one: a green stays a
deliberate act before a session. ``--gave-up WHY`` writes a report that says the check did not run (the wrapper,
when no heavy slot came free in 20 minutes).

**It is also the ladder's gate (owner ruling 2026-10-09).** The result is recorded in ``~/.local/state/gen3ai/
ladder_drift_green.json`` (``main.ladder_guard``): ``play.py --mode ladder`` refuses unless the LATEST record is a green
from the last ``DRIFT_MAX_AGE_DAYS`` days. Only a FULL scan (a fresh download, a freshly pulled Showdown master, all
six checks, at least ``DRIFT_MIN_REPLAYS`` replays — no ``--offline`` / ``--showdown`` / ``--no-effects`` /
``--no-format-spec`` / ``--no-census`` / ``--sim-games 0`` / ``--regular``) records a green; any scan that finds drift
records it, which revokes an earlier green.

The bulk corpus read (P4 gate (b), 376,410
replays) is ``python -m main.live.replay_scan``; this script is the pre-session check on a fresh download.

(in a linked worktree, first: export PYTHONPATH=$PYTHONPATH:src)
"""

import argparse
import collections
import json
import os
import subprocess
import sys
import time
from typing import List, Optional

SEARCH_URL = "https://replay.pokemonshowdown.com/search.json"
LOG_URL = "https://replay.pokemonshowdown.com/{id}.log"
USER_AGENT = "gen3ai-ladder-drift-scan"
#: How many games master's simulator plays through the reader in a scan (about 15 s; ``--sim-games``).
SIM_GAMES = 200
#: The regular check's exit when it gave up before running (``--gave-up``: no heavy slot in time; ``mem_cap.sh``'s 87).
GAVE_UP = 87
#: The regular check's report (``--regular``); ``--report`` overrides.
REGULAR_REPORT = "~/.local/state/gen3ai/ladder_drift_regular.json"

def _fetch(url: str, timeout: int = 30) -> str:
    """GET via curl. Deliberately not `requests`/`urllib`: the archive 403s a bare
    urllib User-Agent, and curl is the one HTTP client this repo can assume."""
    proc = subprocess.run(
        ["curl", "-sS", "--max-time", str(timeout), "-A", USER_AGENT, url],
        capture_output=True, text=True, check=False,
    )
    return proc.stdout


def fetch_replay_ids(format_id: str, n: int, pause: float = 0.4) -> List[str]:
    ids: List[str] = []
    page = 1
    while len(ids) < n and page <= 20:
        body = _fetch(f"{SEARCH_URL}?format={format_id}&page={page}")
        try:
            rows = json.loads(body)
        except ValueError:
            print(f"[drift] search page {page} was not JSON: {body[:120]!r}", file=sys.stderr)
            break
        if not rows:
            break
        ids.extend(r["id"] for r in rows)
        page += 1
        time.sleep(pause)
    return ids[:n]


def download_logs(ids: List[str], cache_dir: str, pause: float = 0.25) -> List[str]:
    os.makedirs(cache_dir, exist_ok=True)
    paths = []
    for rid in ids:
        path = os.path.join(cache_dir, f"{rid}.log")
        if os.path.exists(path) and os.path.getsize(path) > 500:
            paths.append(path)
            continue
        body = _fetch(LOG_URL.format(id=rid))
        if body and "|player|" in body:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(body)
            paths.append(path)
        time.sleep(pause)
    return paths


SHOWDOWN_GIT = "https://github.com/smogon/pokemon-showdown.git"
SPARSE_DIRS = ("sim", "data", "config", "lib", "server")


def fetch_showdown_master(dest: str) -> str:
    """A sparse, shallow checkout of Showdown master (:data:`SPARSE_DIRS`) at ``dest`` — the
    code the PUBLIC server runs — refreshed if it already exists. Returns the resolved commit.

    Refreshed by FETCH and RESET, never ``pull``: at depth 1 the old and the new head share no commit git can see, so
    a pull has two unrelated histories to reconcile and refuses. The checkout is this tool's own cache."""
    if os.path.isdir(os.path.join(dest, ".git")):
        subprocess.run(["git", "-C", dest, "fetch", "-q", "--depth", "1", "origin", "HEAD"], check=True)
        subprocess.run(["git", "-C", dest, "reset", "-q", "--hard", "FETCH_HEAD"], check=True)
    else:
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                        SHOWDOWN_GIT, dest], check=True)
    # `lib` for the generated-game check's build, `server` for the battle room's own lines (the source census)
    subprocess.run(["git", "-C", dest, "sparse-checkout", "set", *SPARSE_DIRS], check=True)
    return subprocess.run(["git", "-C", dest, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()


def effects_source_check(showdown_root: str) -> int:
    """The ENCODER (source) check, on the Rust reader (``main.live.effect_scan``)."""
    from main.live import effect_scan

    return effect_scan.check(showdown_root)


def census_check(showdown_root: str) -> int:
    """The SOURCE CENSUS check (``main.live.source_census``)."""
    from main.live import source_census

    return source_census.check(showdown_root, label=f"Showdown at {showdown_root}")[0]


def sim_check(showdown_root: str, n_games: int, out_dir: str) -> int:
    """The GENERATED GAMES check (``main.live.sim_scan``): ``n_games`` on ``showdown_root``'s own simulator."""
    from pathlib import Path

    from main.live import sim_scan

    summary = sim_scan.run(Path(showdown_root), Path(out_dir), n=n_games, seed=int(time.time()) % 100000, teams=None,
                           n_teams=60, max_turns=300, label=f"Showdown at {showdown_root}")
    sim_scan.report(summary)
    return 0 if summary["verdict"] == "PASS" else 1


def scan(paths: List[str]) -> int:
    """The READ + ENCODER (replayed) checks: every replay, both seats, through the live reader (refusals and
    per-turn encode failures are findings)."""
    from main.live.reader import LiveReader, ReaderRefusal
    from main.live.replay_scan import norm, scan_one

    kinds: collections.Counter = collections.Counter()
    refusals: collections.Counter = collections.Counter()
    classified: collections.Counter = collections.Counter()
    encoder: collections.Counter = collections.Counter()
    example: dict = {}
    clean = probes = total_lines = 0
    reader = LiveReader()
    try:
        for path in paths:
            try:
                r = scan_one(reader, path, ("p1", "p2"), True)
            except ReaderRefusal as exc:  # the reader process itself died: a finding, and a fresh reader
                r = {"lines": 0, "kw": collections.Counter(), "probes": 0, "probe_failures": [],
                     "refusals": [{"seat": "?", "kind": exc.kind, "message": str(exc)}]}
                reader.close()
                reader = LiveReader()
            total_lines += r["lines"]
            probes += r["probes"]
            kinds.update(r["kw"])
            for x in r["refusals"]:
                if x.get("class"):  # the one spectator-only refusal class (replay_scan.VIEWER_SEAT_RENAMED)
                    classified[x["class"]] += 1
                    continue
                key = f"{x['kind']}: {norm(x['message'])}"
                refusals[key] += 1
                example.setdefault(key, (path, x["seat"], x["message"]))
            for x in r["probe_failures"]:
                key = norm(x["message"])
                encoder[key] += 1
                example.setdefault(key, (path, x["seat"], f"turn {x['turn']}: {x['message']}"))
            if not r["refusals"] and not r["probe_failures"]:
                clean += 1
    finally:
        reader.close()

    print(f"[drift] replays={len(paths)}  protocol_lines={total_lines}  distinct_keywords={len(kinds)}")
    print(f"[drift] keyword census: {dict(kinds.most_common())}")
    print(f"[drift] read clean (both seats): {clean}/{len(paths)}"
          + (f"; spectator-only refusals (classified): {dict(classified)}" if classified else ""))
    print(f"[drift] encoder (replayed): {probes} per-turn encodes checked")
    bad = False
    if refusals:
        bad = True
        print("\n[drift] ✗ the live reader REFUSED (an unknown keyword or an argument shape it cannot fold — the live "
              "client would halt):")
        for key, count in refusals.most_common(10):
            path, seat, msg = example[key]
            print(f"  [{count}x] {key}\n     first: {path} ({seat}): {msg[:200]}")
        print("[drift]   fix: classify the keyword in src/rust_sim/src/core_events/schema.rs (Rust-owned, P1) / fold "
              "the shape, with a revert-failing test.")
    if encoder:
        bad = True
        print("\n[drift] ✗ encoder (replayed) failures — the live encode would RAISE here:")
        for key, count in encoder.most_common(10):
            path, seat, msg = example[key]
            print(f"  [{count}x] {key}\n     first: {path} ({seat}): {msg[:200]}")
    if not bad:
        print("\n[drift] ✓ no drift: every replay read clean from both seats, every turn encoded.")
    return 1 if bad else 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--format", default="gen3ou", help="Showdown format id")
    ap.add_argument("--n", type=int, default=60, help="how many replays to scan")
    ap.add_argument("--cache", default="/tmp/psreplays",
                    help="where downloaded .log files live (re-used across runs)")
    ap.add_argument("--offline", action="store_true",
                    help="scan whatever is already in --cache, download nothing")
    ap.add_argument("--showdown", default=None,
                    help="Showdown checkout for the encoder (source) check (default: a sparse "
                         "shallow clone of master under <--cache>/showdown-master)")
    ap.add_argument("--no-effects", action="store_true",
                    help="skip the encoder (source) check")
    ap.add_argument("--no-format-spec", action="store_true",
                    help="skip the FORMAT-SPEC check (gen3ou's bans / clauses vs agents.gen3_data.format_spec)")
    ap.add_argument("--no-census", action="store_true",
                    help="skip the SOURCE CENSUS check (message kinds, tags, texts and gen 3's code vs the baseline)")
    ap.add_argument("--sim-games", type=int, default=SIM_GAMES,
                    help="how many games master's own simulator plays through the reader (0 skips the check)")
    ap.add_argument("--regular", action="store_true",
                    help="the regular check: every check, 60 replays, a report file; it can revoke the ladder's "
                         "green and never grants one")
    ap.add_argument("--gave-up", default=None, metavar="WHY",
                    help="write a report that says the check did NOT run, and why (the wrapper script, when no heavy "
                         "slot came free in time), and exit 87")
    ap.add_argument("--report", default=None,
                    help="write the whole output and each check's verdict to this JSON file (and a .txt beside it); "
                         f"--regular defaults it to {REGULAR_REPORT}")
    args = ap.parse_args(argv)
    if args.regular:
        args.n = min(args.n, 60)
        args.report = args.report or os.path.expanduser(REGULAR_REPORT)
    if args.gave_up:
        write_report(args.report or os.path.expanduser(REGULAR_REPORT), GAVE_UP, {}, f"[drift] the check did NOT run: {args.gave_up}\n")
        return GAVE_UP
    if not args.report:
        return _run(args, {})
    verdicts: dict = {}
    tee = _Tee(sys.stdout)
    sys.stdout = tee
    rc = 3
    try:
        rc = _run(args, verdicts)
    finally:
        sys.stdout = tee.stream
        write_report(args.report, rc, verdicts, tee.text())
    return rc


class _Tee:
    """``sys.stdout`` that also keeps what was printed (the report's text)."""

    def __init__(self, stream) -> None:
        self.stream = stream
        self._kept: List[str] = []

    def write(self, text: str) -> int:
        self._kept.append(text)
        return self.stream.write(text)

    def flush(self) -> None:
        self.stream.flush()

    def text(self) -> str:
        return "".join(self._kept)


def write_report(path: str, rc: int, verdicts: dict, text: str) -> None:
    """The regular check's report: ``path`` (JSON: when, the master commit, each check's verdict, the overall one,
    the full text) and the text alone beside it as ``.txt``. Written atomically; the previous report is replaced
    (the ladder gate's own record keeps the last drift)."""
    import datetime as _dt

    from utils.git import get_git_hash
    rec = {"schema": "gen3_ladder_drift_report_v1",
           "time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
           "commit": get_git_hash(), "showdown_master": verdicts.pop("showdown_master", None),
           "verdict": {0: "clean", 1: "DRIFT", 2: "no replays", GAVE_UP: "DID NOT RUN"}.get(rc, "the scan did not finish"),
           "exit": rc,
           "checks": verdicts, "text": text}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for target, body in ((path, json.dumps(rec, indent=1, sort_keys=True) + "\n"),
                         (os.path.splitext(path)[0] + ".txt", f"{rec['time']}  {rec['verdict']}\n\n{text}")):
        tmp = f"{target}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(body)
        os.replace(tmp, target)
    print(f"[drift] report: {path}")


def _run(args, verdicts: dict) -> int:
    """The scan itself; fills ``verdicts`` (check → 0 clean / 1 findings / None skipped)."""
    effects_rc = format_rc = census_rc = sim_rc = 0
    verdicts.update({"encoder_source": None, "format_spec": None, "source_census": None, "generated_games": None,
                     "read_and_encoder_replayed": None})
    master_commit = None  # the Showdown master commit this scan refreshed (None: a user-named / cached checkout)
    if not (args.no_effects and args.no_format_spec and args.no_census and args.sim_games <= 0):
        root = args.showdown
        if root is None:
            root = os.path.join(args.cache, "showdown-master")
            if args.offline and not os.path.isdir(root):
                print("[drift] --offline and no cached Showdown master: pass --showdown or "
                      "--no-effects --no-format-spec", file=sys.stderr)
                return 2
            if not args.offline:
                master_commit = fetch_showdown_master(root)
                print(f"[drift] Showdown master @ {master_commit}")
        verdicts["showdown_master"] = master_commit
        if not args.no_effects:
            effects_rc = verdicts["encoder_source"] = effects_source_check(root)
        if not args.no_census:
            census_rc = verdicts["source_census"] = census_check(root)
        if args.sim_games > 0:
            sim_rc = verdicts["generated_games"] = sim_check(root, args.sim_games, os.path.join(args.cache, "sim_games"))
        if not args.no_format_spec:
            # the FORMAT-SPEC check: a new / removed ban or clause on the ladder's gen3ou FAILS
            # (design_format_spec.md §7; offline twin: `python -m main.format_drift check`)
            from pathlib import Path

            from main import format_drift
            format_rc = verdicts["format_spec"] = format_drift.check(Path(root), label=f"Showdown at {root}")
    effects_rc = max(effects_rc, format_rc, census_rc, sim_rc)

    if args.offline:
        paths = sorted(
            os.path.join(args.cache, f)
            for f in os.listdir(args.cache) if f.endswith(".log")
        )[: args.n]
    else:
        ids = fetch_replay_ids(args.format, args.n)
        print(f"[drift] archive returned {len(ids)} replay ids for {args.format}")
        paths = download_logs(ids, args.cache)
    if not paths:
        print("[drift] no replays to scan (network blocked? empty cache?)", file=sys.stderr)
        return 2
    verdicts["read_and_encoder_replayed"] = scan(paths)
    rc = max(verdicts["read_and_encoder_replayed"], effects_rc)
    record_result(rc, args, n_replays=len(paths), master_commit=master_commit)
    return rc


def record_result(rc: int, args, *, n_replays: int, master_commit) -> None:
    """Write the outcome to the ladder drift-gate record (``main.ladder_guard``: ``main.play --mode ladder`` refuses
    without a green from the last ``DRIFT_MAX_AGE_DAYS`` days). Only a FULL scan can record a green — a fresh replay
    download, a freshly pulled Showdown master (not ``--showdown``), every check, enough replays; a drift finding is
    recorded from any scan, so it revokes an earlier green."""
    from main import ladder_guard

    full = bool(master_commit) and not (args.offline or args.no_effects or args.no_format_spec or args.no_census
                                         or args.sim_games <= 0 or args.regular)
    checks = ["read", "encoder_replayed"] + ([] if args.no_effects else ["encoder_source"]) + (
        [] if args.no_format_spec else ["format_spec"]) + ([] if args.no_census else ["source_census"]) + (
        [] if args.sim_games <= 0 else ["generated_games"])
    rec = ladder_guard.record_drift_result(rc, battle_format=args.format, n_replays=n_replays, full=full,
                                           showdown_commit=master_commit, checks=checks)
    path = ladder_guard.drift_path()
    if rec is None:
        why = ("not a verdict" if rc not in (0, 1) else
               "the regular check never grants a green (run the scan without --regular before a session)"
               if args.regular else
               f"a PARTIAL scan is not evidence of a fresh pass (needs: no --offline / --showdown / --no-effects / "
               f"--no-format-spec / --no-census / --sim-games 0, a fresh download and at least "
               f"{ladder_guard.DRIFT_MIN_REPLAYS} replays)")
        print(f"[drift] ladder gate record NOT written: {why}")
    else:
        print(f"[drift] ladder gate record: {rec['status'].upper()} ({rec['time']}) -> {path}")


if __name__ == "__main__":
    sys.exit(main())
