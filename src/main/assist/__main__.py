"""Start the add-on's service on this box, or show its address and token.

    python -m main.assist                  # 127.0.0.1:9371 only
    python -m main.assist --lan            # also reachable from the home network
    python -m main.assist token            # print the token the extension needs (--rotate makes a new one)
    python -m main.assist status           # "open battles: N" of the running service: exit 0 none, 3 some, 2 no answer
    python -m main.assist save --port 9372 # ONLY the save routes (the owner's games, and test games apart): no model, no reader (--lan too)
    python -m main.assist game ROOM        # the saved game(s) of a room id (battle-gen3ou-12345); --server HOST:PORT for our own
    python -m main.assist --port 9387 --set-table-for-test-servers   # THE BENCH ONLY: the ladder set table for any game
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
from pathlib import Path
from typing import List, Optional


def lan_address() -> Optional[str]:
    """This box's address on the interface its default route uses (no packet is sent)."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return str(s.getsockname()[0])
        except OSError:
            return None


def keep_off_the_trainer() -> Optional[str]:
    """While a training run is live, stay on the agent cores (rule 5b's split, ``utils.core_split``): this process and all
    it starts from here on. Returns the cores, or ``None`` with no run live."""
    from utils import core_split
    if not core_split.live_trainers():
        return None
    ids = [c for c in core_split.agent_cpu_ids() if c in os.sched_getaffinity(0)]
    if not ids:
        return None
    os.sched_setaffinity(0, ids)
    return core_split.format_cpus(ids)


def status(port: int) -> int:
    """Ask the service running on this machine how many battles are open (a count; the token is read here and never
    shown). Exit 0: none, so a restart interrupts nobody. 3: some. 2: no service answered."""
    import http.client
    import json
    from main.assist.service import load_token, token_path
    try:
        if not token_path().exists():
            raise OSError("this box has no token yet, so no service has run")
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            c.request("POST", "/v1/hello", "{}", {"Authorization": f"Bearer {load_token()}", "Content-Type": "application/json"})
            r = c.getresponse()
            body = r.read()
        finally:
            c.close()
        if r.status != 200:
            raise OSError(f"it answered status {r.status}")
        n = json.loads(body).get("open_battles")
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise OSError("it does not say how many battles are open (an older service: restart it)")
    except (OSError, ValueError, http.client.HTTPException) as exc:
        print(f"no answer from the service on 127.0.0.1:{port}: {exc}", file=sys.stderr)
        return 2
    print(f"open battles: {n}")
    return 3 if n else 0


def parser() -> argparse.ArgumentParser:
    """The command line, apart from :func:`main` so that a test can read its defaults without starting anything."""
    from main.assist.service import DEFAULT_PORT
    ap = argparse.ArgumentParser(prog="python -m main.assist", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("serve", "token", "status", "save", "game"), default="serve")
    ap.add_argument("room", nargs="?", default=None, help="with `game`: the room id of the battle")
    ap.add_argument("--server", default="public", metavar="HOST:PORT", help="with `game`: the Showdown server the battle was "
                    "on when it was one of ours (default: the public one)")
    ap.add_argument("--turn", type=int, default=None, help="with `game`: print that turn in words (-1: every turn)")
    ap.add_argument("--save-cap-gb", type=float, default=None, help="how much the saved games may fill (default 5)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--lan", action="store_true", help="listen on this box's network address too (default: 127.0.0.1 "
                    "only); anyone on the network can then reach the port, and the token is what stops them")
    ap.add_argument("--rotate", action="store_true", help="with `token`: make a new token (the old one stops working "
                    "at the next start)")
    ap.add_argument("--record", type=Path, default=None, metavar="DIR", help="TEST RUNS ONLY (set "
                    "GEN3AI_ASSIST_RECORD_FOR_TEST=1): keep every battle's lines and rows in DIR for the parity check. "
                    "They hold the opponent's name, so it refuses anywhere else")
    ap.add_argument("--set-table-for-test-servers", action="store_true", help="THE BENCH ONLY: answer /v1/sets with the "
                    "ladder set table for games that are NOT on the public server too (off by default; every such answer, "
                    "and the add-on's saved view, says test flag). Never in the owner's service unit or scripts")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    from main.assist.service import ReaderPool, Service, load_token
    ap = parser()
    a = ap.parse_args(argv)
    if a.cmd == "token":
        print(load_token(rotate=a.rotate))
        return 0
    if a.cmd == "status":
        return status(a.port)
    if a.record is not None and os.environ.get("GEN3AI_ASSIST_RECORD_FOR_TEST") != "1":
        ap.error("--record keeps the other player's name on disk: it is for test runs against our own bots only "
                 "(GEN3AI_ASSIST_RECORD_FOR_TEST=1). The owner's games are saved by the add-on, names replaced.")
    from main.assist.saved_games import DEFAULT_CAP_GB, DEFAULT_OTHER_CAP_GB, Saver, find, games_dir
    if a.cmd == "game":
        if not a.room:
            ap.error("game: which room? (battle-gen3ou-12345)")
        found = find(games_dir(), load_token(), a.room, a.server)
        for p in found:
            print(p)
            if a.turn is not None:
                from main.assist.saved_games import describe_turn, read_game, turns
                game = read_game(p)
                for t in (turns(game) if a.turn < 0 else [a.turn]):
                    print(describe_turn(game, t))
        if not found:
            print(f"no saved game of that room in {games_dir()}", file=sys.stderr)
        return 0 if found else 1
    saver = Saver(cap_gb=a.save_cap_gb if a.save_cap_gb is not None else DEFAULT_CAP_GB)
    other = Saver(cap_gb=DEFAULT_OTHER_CAP_GB, other=True)        # test games: a folder of their own, never the owner's
    if a.cmd == "save":
        from main.assist.service import SaveOnly
        return serve(ap, a, SaveOnly(saver, other), [f"[assist] SAVING ONLY: /v1/save into {saver.root}; test games (/v1/save/other) into {other.root}"])
    os.environ["CUDA_VISIBLE_DEVICES"] = ""      # play never touches the GPU
    cores = keep_off_the_trainer()
    if cores:
        print(f"[assist] a training run is live: this stays on cores {cores}", flush=True)
    from main.assist.catalogue import load_catalogue
    print("[assist] checking the model files against the catalogue ...", flush=True)
    best, models = load_catalogue()
    from main.assist.ladder_sets import LadderSets, LadderSetsError
    sets, sets_error = None, None
    try:
        sets = LadderSets()
    except LadderSetsError as exc:          # refused: the panel keeps the network's belief, and says so
        sets_error = str(exc)
    svc = Service(best, models, pool=ReaderPool(record=a.record), saver=saver, other=other, sets=sets, sets_error=sets_error,
                  set_test_flag=a.set_table_for_test_servers)
    svc.engine.readout(best)
    from main.live.reader import live_reader_argv
    live_reader_argv()                            # builds the reader now, or says why it cannot
    said = [f"[assist] ready. Models: {', '.join(m.name + (' (best)' if m.id == best else '') for m in models)}"]
    said.append(f"[assist] the ladder set table: {'sha256 ' + sets.sha256[:12] + ', counted to ' + sets.days[-1] if sets else 'NONE, ' + str(sets_error)}")
    if a.set_table_for_test_servers:
        said.append("[assist] TEST FLAG ON (--set-table-for-test-servers): the ladder set table answers for games that are NOT "
                    "on the public server too. For the bench only; every such answer says test flag")
    h = svc.halt_state()
    if h is not None:
        said.append(f"[assist] LIVE PLAY IS HALTED, so there is no advice until it is fixed: {h['reason']}")
    return serve(ap, a, svc, said)


def serve(ap: argparse.ArgumentParser, a: argparse.Namespace, svc: object, said: List[str]) -> int:
    """Listen on 127.0.0.1, and with ``--lan`` on this box's own network address: exactly those, never every interface."""
    from main.assist.service import EXTENSION_ID, AssistServer, load_token, token_path
    ip = lan_address() if a.lan else None
    if a.lan and ip is None:
        ap.error("--lan: this box has no network address")
    hosts = ["127.0.0.1"] + ([ip] if ip else [])   # exactly these two, never every interface
    token, origin = load_token(), f"chrome-extension://{EXTENSION_ID}"
    servers = [AssistServer(svc, host=h, port=a.port, token=token, origin=origin) for h in hosts]  # type: ignore[arg-type]
    for line in said[:1]:
        print(line)
    print(f"[assist] address on this box: http://127.0.0.1:{a.port}")
    if a.lan:
        print(f"[assist] address on the home network: http://{ip}:{a.port}")
    print(f"[assist] the token is in {token_path()} (scripts/assist.sh token prints it)")
    for line in said[1:]:
        print(line)
    print("[assist] Ctrl-C stops it.", flush=True)

    def stop(signum: int, frame: object) -> None:
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    for srv in servers[1:]:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for srv in servers:
            srv.server_close()
    print("[assist] stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
