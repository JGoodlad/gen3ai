"""R1's units: plan, play, count, decide (PREREG §4 to §7). A frozen record of this registration, never a tool.

    python r1.py plan                      the unit list, the files' sha256, the budget (plays nothing)
    python r1.py run --lanes 2             play every uncounted unit in order; resumable; `touch <state>/HOLD` stops it
    python r1.py status                    counts, visits a decision and pace. NEVER a result
    python r1.py rehearse                  one unit of an old checkpoint on seed 990001, through the same path
    python r1.py decide --out DIR          the one look: refuses until every unit is counted or --at-stop is given

Run from the playing checkout with PYTHONPATH=src and the env's interpreter.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
MEAS = HERE.parent
HOME = Path.home()
ROOT = HOME / "gen3ai_archive" / "foulplay_r1"
STATE = ROOT / "state"
X74 = HOME / "gen3ai_archive" / "x74_swap_dose" / "finals" / "r4"
MODELS = {
    "nom_s7371": (X74 / "rb_x74_swapdose_s7371/final_model.zip",
                  "8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18"),
    "nom_s7372": (X74 / "rb_x74_swapdose_s7372/final_model.zip",
                  "f9ca2dd0cb37d55b70d23c4c361dff36106e30b813794d76d64a126d13742a9c"),
    "nom_s7373": (X74 / "rb_x74_swapdose_s7373/final_model.zip",
                  "e1f7ba5c61a133ea235966d97266abeb8a6b624ef867f48158a7d3c78e77735c"),
    "pstar": (HOME / "dev/gen3ai/models/rb_x26_s2601/checkpoints/checkpoint_280000170_steps.zip",
              "814823c514fb791e3c6e671ba126f7d0fd90733098b0539bb85babe7c5ab91ed"),
}
REHEARSAL = HOME / "dev/gen3ai/models/rb_x26_s2601/checkpoints/checkpoint_100000037_steps.zip"
CONFIG = {"forum72": MEAS / "x37a_eval_matrix_2026-10-18/configs/anchors_x37a_forum72.json",
          "home72": MEAS / "x35_breakers_stage_2026-10-17/anchors_home72_kakuna.json"}
SEED0 = 5000
FOUL_PLAY_COMMIT = "d7fb5f5"
WORLDS, BATCHES, VISITS, GUARD_MS, GAMES = 10, 2, 1_600_000, 600_000, 2
NOM = ("nom_s7371", "nom_s7372", "nom_s7373")
BAND = (62.7, 76.9)          # the Arena's five rows against Foul Play, points, read 2026-12-24 (PREREG §1)


def units():
    """Registered order: the finals on forum72 and home72 interleaved two to one, then P*'s two cells."""
    out = []
    for k in range(45):
        for j in (2 * k, 2 * k + 1):
            out.append(("forum72", SEED0 + j, NOM[j % 3]))
        out.append(("home72", SEED0 + k, NOM[k % 3]))
    for k in range(15):
        out += [("forum72", SEED0 + 2 * k, "pstar"), ("forum72", SEED0 + 2 * k + 1, "pstar"),
                ("home72", SEED0 + k, "pstar")]
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def name(u):
    return f"{u[2]}_{u[0]}_u{u[1]}"


def play_checks():
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT / "foul-play", capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "-uno"], cwd=ROOT / "foul-play", capture_output=True, text=True).stdout
    ours = subprocess.run(["git", "status", "--porcelain", "-uno"], cwd=REPO, capture_output=True, text=True).stdout
    if head != FOUL_PLAY_COMMIT or dirty or ours:
        raise SystemExit(f"REFUSED: Foul Play at {head} (registered {FOUL_PLAY_COMMIT}); dirty: {(dirty + ours)!r}")
    for lab, (p, s) in MODELS.items():
        if sha(p) != s:
            raise SystemExit(f"REFUSED: {lab} at {p} is not the registered file")


def play(u, out, model, workers, cores, port):
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
           "GEN3AI_ANCHORS_CONFIG": str(CONFIG[u[0]]), "GEN3AI_FOULPLAY_DIR": str(ROOT / "foul-play"),
           "GEN3AI_FOULPLAY_PYTHON": str(ROOT / "venv/bin/fp_python.sh"),
           "PKMN_AI_OFFLINE": "1", "FP_EXECUTOR": "thread", "FP_SEARCH_ALGO": "mcts", "FP_PARALLELISM": str(WORLDS),
           "FP_SEARCH_THREADS": "1", "FP_TIME_MS": str(GUARD_MS), "FP_MAX_ITERS": str(VISITS),
           "FP_BATCHES_HIGH": str(BATCHES), "FP_BATCHES_NORM": str(BATCHES), "FP_BATCHES_FORCE": "1",
           "FP_DYNAMIC_CLOCK": "0", "FP_WORKERS": str(workers), "FP_TEAM_SEED": str(u[1] + 1)}
    argv = ["nice", "-n", "19", "taskset", "-c", cores, str(REPO / "scripts/ops/mem_cap.sh"), "--name", "fpr1",
            "--max-run-s", "21600", "9", sys.executable, "-m", "main.anchors", "--model", str(model),
            "--opponent", "foulplay", "--regime", "greedy", "--teamset", "home", "--games", str(GAMES),
            "--team-seed", str(u[1]), "--seed-base", str(u[1]), "--search-time-ms", str(GUARD_MS),
            "--search-parallelism", str(WORLDS), "--device", "cpu", "--port", str(port),
            "--first-game-timeout", "21000", "--progress-timeout", "21000",
            "--capture-dir", str(out / "capture"), "--out", str(out)]
    out.mkdir(parents=True)
    with open(out / "console.log", "w") as f:            # holds the result: never opened before the look
        return subprocess.run(argv, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT, check=False).returncode


DEC = re.compile(r"R1DEC turn=(\S+) worlds=(\d+) real=(\d+) min=(\d+) mean=(\d+) short=(\d+) wall=([\d.]+) cpu=([\d.]+)")


def verdict(out, commit):
    """(counts, reasons, meters): the tool's rule, the visit floor and the agent's own faults. Prints no result."""
    from main.anchors.results import unit_counts

    s = out / "summary.json"
    if not s.exists():
        return False, ["no summary.json"], {}
    d = json.loads(s.read_text())
    c = unit_counts(d, games=GAMES)
    why = list(c.reasons)
    if d.get("opponent_commit", d.get("cell", {}).get("opponent_commit")) not in (None, commit):
        why.append("another Foul Play commit")
    logs = sorted(out.glob("*/peer*.log"))
    text = "\n".join(p.read_text(errors="replace") for p in logs)
    dec = DEC.findall(text)
    cfg = f"R1CFG worlds={WORLDS}x{BATCHES} visits={VISITS} guard_ms={GUARD_MS} "
    if len(logs) != 2 or text.count(cfg) != 2 or text.count("R1TEAM") != GAMES or not dec:
        why.append("the peer logs do not carry the registered budget")
    short = sum(int(x[5]) for x in dec)
    if short:
        why.append(f"FLOOR: {short} worlds searched below {VISITS} visits")
    for bad in ("Search failed", "falling back", "R1ERR", "Offline mode: missing"):
        if bad in text:
            why.append(f"agent fault: {bad!r} x{text.count(bad)}")
    full = [x for x in dec if int(x[2])]
    return not why, why, {"decisions": len(dec), "visits": sum(int(x[2]) * int(x[4]) for x in full),
                          "searched": len(full), "wall": sum(float(x[6]) for x in dec), "cpu": sum(float(x[7]) for x in dec)}


def cells(u):
    return sorted((STATE / "units" / name(u)).glob("a*"))


def counted(u):
    return next((a for a in cells(u) if verdict(a, FOUL_PLAY_COMMIT)[0]), None)


def run(lanes, workers):
    from utils import core_split

    play_checks()
    todo = [u for u in units() if counted(u) is None and len(cells(u)) < 2]
    lock = threading.Lock()

    def lane(i):
        while True:
            with lock:
                if not todo or (STATE / "HOLD").exists():
                    return
                u = todo.pop(0)
            out = STATE / "units" / name(u) / f"a{len(cells(u))}"
            t = time.time()
            rc = play(u, out, MODELS[u[2]][0], workers, core_split.agent_cpus(), 9560 + i)
            ok, why, m = verdict(out, FOUL_PLAY_COMMIT)
            with lock:
                with open(STATE / "events.jsonl", "a") as f:
                    f.write(json.dumps({"unit": name(u), "attempt": out.name, "rc": rc, "counts": ok, "why": why,
                                        "s": round(time.time() - t), **m, "at": time.strftime("%F %T")}) + "\n")
                if not ok and len(cells(u)) < 2:
                    todo.insert(0, u)

    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "supervisor.pid").write_text(str(os.getpid()))
    ts = [threading.Thread(target=lane, args=(i,)) for i in range(lanes)]
    [t.start() for t in ts]
    [t.join() for t in ts]


def status():
    done, m_all, bad = {}, [], []
    for u in units():
        a = counted(u)
        k = ("nom" if u[2] in NOM else u[2], u[0])
        done.setdefault(k, [0, 0])[1] += 1
        if a:
            done[k][0] += 1
            m_all.append(verdict(a, FOUL_PLAY_COMMIT)[2])
        elif len(cells(u)) >= 2:
            bad.append(name(u))
    print("units counted / planned:", {"/".join(k): f"{v[0]}/{v[1]}" for k, v in done.items()}, "exhausted:", bad)
    if m_all:
        s = {k: sum(m[k] for m in m_all) for k in m_all[0]}
        print(f"visits a searched decision {s['visits'] / s['searched'] / 1e6:.2f} M; decisions a unit "
              f"{s['decisions'] / len(m_all):.1f}; search s a decision {s['wall'] / s['decisions']:.1f}; "
              f"M visits a CPU s {s['visits'] / s['cpu'] / 1e6:.3f}")
    ev = STATE / "events.jsonl"
    if ev.exists():
        rows = [json.loads(x) for x in ev.read_text().splitlines()]
        print(f"events {len(rows)}, not counted {sum(not r['counts'] for r in rows)}, last {rows[-1]['at']}, "
              f"mean unit {sum(r['s'] for r in rows) / len(rows):.0f} s")


# ---------------------------------------------------------------------------------------------------- the one look
def rows_of(u, a):
    """Per game: (our team, their team, win). A tie and our turn-limit forfeit are non-wins, as in every anchor read."""
    their = {}
    for p in a.glob("*/peer*.log"):
        their[p.parent.name] = re.findall(r"R1TEAM game=\d+ file=(\S+)", p.read_text(errors="replace"))
    out = []
    for line in (a / "games.jsonl").read_text().splitlines():
        r = json.loads(line)                                      # one game a half, so the half names Foul Play's draw
        out.append((Path(r["our_team"]).stem, Path(their[r["half"]][0]).stem, r["result"]))
    if len(out) != GAMES or any(r[2] not in ("win", "loss", "tie") for r in out):
        raise SystemExit(f"{a}: unreadable rows")
    return out


def interval(rows, level=0.95):
    """The files-fixed, team-clustered interval (pp), the wider of `main.b1.kakuna_rule`'s two schemes (PREREG §6)."""
    import numpy as np
    from main.b1 import kakuna_rule as kr

    ids = {t: i for i, t in enumerate(sorted({x for r in rows for x in r[:2]}))}
    cell = (np.array([ids[r[0]] for r in rows]), np.array([ids[r[1]] for r in rows]),
            np.ones(len(rows)), np.array([float(r[2] == "win") for r in rows]))
    data, pw = {"x": {"p": cell}}, {"p": 1.0}
    psi = kr.linear_terms(data, {"x": 1.0}, pw)
    half = {}
    for s in kr.SCHEMES:
        tv = kr.team_variance(psi, data, s)
        half[s] = kr.t_quantile(level, tv["df_t"]) * max(tv["v_t"], 0.0) ** 0.5
    wide = max(half, key=half.get)
    p = kr.rate(cell)
    return {"n": len(rows), "wins": int(cell[3].sum()), "ties": sum(r[2] == "tie" for r in rows), "rate_pp": 100 * p,
            "lo_pp": 100 * (p - half[wide]), "hi_pp": 100 * (p + half[wide]), "scheme": wide, "teams_ours": len(set(r[0] for r in rows))}


def label(iv):
    from main.reads.rules_search_headroom import cmp

    eps = 1e-9
    above = lambda x, y: cmp(x, y, eps, above=True)[0]                                              # noqa: E731
    below = lambda x, y: cmp(x, y, eps, above=False)[0]                                             # noqa: E731
    even = "ABOVE-EVEN" if above(iv["lo_pp"], "50") else "BELOW-EVEN" if below(iv["hi_pp"], "50") else "SPANS-EVEN"
    band = ("BELOW-THE-BAND" if below(iv["hi_pp"], str(BAND[0])) else
            "ABOVE-THE-BAND" if above(iv["lo_pp"], str(BAND[1])) else "BAND-NOT-EXCLUDED")
    return {"even": even, "band": band}


def decide(out, at_stop):
    got = {u: counted(u) for u in units()}
    left = [name(u) for u, a in got.items() if a is None and len(cells(u)) < 2]
    if left and not at_stop:
        raise SystemExit(f"REFUSED: {len(left)} units are neither counted nor exhausted; no look")
    doc = {"read": "foulplay_r1_2026-12-24", "band_pp": BAND, "cells": {}}
    for arm, labs in (("nom", NOM), ("pstar", ("pstar",))):
        for ts in ("forum72", "home72"):
            us = [u for u in got if u[2] in labs and u[0] == ts]
            rows = {u: rows_of(u, got[u]) for u in us if got[u]}
            c = {"planned_units": len(us), "counted_units": len(rows)}
            if len(rows) >= 0.9 * len(us):
                c.update(interval([r for v in rows.values() for r in v]))
                c.update(label(c))
                if arm == "nom":
                    c["per_file"] = {m: interval([r for u, v in rows.items() if u[2] == m for r in v]) for m in NOM}
            else:
                c["even"] = c["band"] = "NOT-READ"
            doc["cells"][f"{arm}/{ts}"] = c
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    (Path(out) / "games.json").write_text(json.dumps({name(u): [list(r) for r in rows_of(u, a)] for u, a in got.items() if a}, indent=0) + "\n")
    print(json.dumps(doc, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("verb", choices=("plan", "run", "status", "rehearse", "decide"))
    p.add_argument("--lanes", type=int, default=2)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", default=str(HERE / "record"))
    p.add_argument("--at-stop", action="store_true")
    a = p.parse_args()
    if a.verb == "plan":
        play_checks()
        us = units()
        print(f"{len(us)} units, {GAMES * len(us)} games; seeds {SEED0}-{max(u[1] for u in us)}; files verified")
        for k in sorted({(u[2], u[0]) for u in us}):
            print(" ", *k, GAMES * sum((u[2], u[0]) == k for u in us), "games")
    elif a.verb == "run":
        run(a.lanes, a.workers)
    elif a.verb == "status":
        status()
    elif a.verb == "rehearse":
        from utils import core_split

        out = ROOT / "rehearsal" / time.strftime("%m%d_%H%M%S")
        t = time.time()
        rc = play(("forum72", 990001, "x"), out, REHEARSAL, a.workers, core_split.agent_cpus(), 9570)
        print(out, "rc", rc, "s", round(time.time() - t), verdict(out, FOUL_PLAY_COMMIT))
    else:
        decide(a.out, a.at_stop)


if __name__ == "__main__":
    main()
