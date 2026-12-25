"""Start the add-on's service on this box, or show its address and token.

    python -m main.assist                  # 127.0.0.1:9371 only
    python -m main.assist --lan            # also reachable from the home network
    python -m main.assist token            # print the token the extension needs (--rotate makes a new one)
    python -m main.assist status           # "open battles: N" of the running service: exit 0 none, 3 some, 2 no answer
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


def main(argv: Optional[List[str]] = None) -> int:
    from main.assist.service import DEFAULT_PORT, EXTENSION_ID, AssistServer, ReaderPool, Service, load_token, token_path
    ap = argparse.ArgumentParser(prog="python -m main.assist", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("serve", "token", "status"), default="serve")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--lan", action="store_true", help="listen on this box's network address too (default: 127.0.0.1 "
                    "only); anyone on the network can then reach the port, and the token is what stops them")
    ap.add_argument("--rotate", action="store_true", help="with `token`: make a new token (the old one stops working "
                    "at the next start)")
    ap.add_argument("--record", type=Path, default=None, metavar="DIR", help="keep every battle's lines and rows in DIR "
                    "(the parity check reads them; they hold the opponent's name)")
    a = ap.parse_args(argv)
    if a.cmd == "token":
        print(load_token(rotate=a.rotate))
        return 0
    if a.cmd == "status":
        return status(a.port)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""      # play never touches the GPU
    cores = keep_off_the_trainer()
    if cores:
        print(f"[assist] a training run is live: this stays on cores {cores}", flush=True)
    from main.assist.catalogue import load_catalogue
    print("[assist] checking the model files against the catalogue ...", flush=True)
    best, models = load_catalogue()
    svc = Service(best, models, pool=ReaderPool(record=a.record))
    svc.engine.readout(best)
    from main.live.reader import live_reader_argv
    live_reader_argv()                            # builds the reader now, or says why it cannot
    ip = lan_address() if a.lan else None
    if a.lan and ip is None:
        ap.error("--lan: this box has no network address")
    hosts = ["127.0.0.1"] + ([ip] if ip else [])   # exactly these two, never every interface
    token, origin = load_token(), f"chrome-extension://{EXTENSION_ID}"
    servers = [AssistServer(svc, host=h, port=a.port, token=token, origin=origin) for h in hosts]
    print(f"[assist] ready. Models: {', '.join(m.name + (' (best)' if m.id == best else '') for m in models)}")
    print(f"[assist] address on this box: http://127.0.0.1:{a.port}")
    if a.lan:
        print(f"[assist] address on the home network: http://{ip}:{a.port}")
    print(f"[assist] the token is in {token_path()} (scripts/assist.sh token prints it)")
    h = svc.halt_state()
    if h is not None:
        print(f"[assist] LIVE PLAY IS HALTED, so there is no advice until it is fixed: {h['reason']}")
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
