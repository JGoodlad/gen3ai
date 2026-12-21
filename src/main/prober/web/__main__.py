"""Serve the prober web views.

    python -m main.prober.web models/run_<timestamp>

Binds loopback on 6008 by default (beside tensorboard's 6006 and the arch viewer's 6007). Put a
tunnel in front of it rather than binding a public interface — same posture as
`arch_viewer_serve.py`, which is what fronts model.g5d.io.

`--openapi <path>` writes the contract instead of serving, which is how the committed
`openapi.json` snapshot is regenerated; `--check-openapi` is the staleness gate.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

from main.prober.web.admission import Limits
from main.prober.web.server import MAX_CONNECTIONS

#: The served per-client rate. A person reading sends one or two requests a view and is covered by
#: the burst (`Limits.burst`, 40) for a whole game's decisions; a crawler is sustained. Measured on
#: the deployed service, 2026-12-20: one crawler paced itself at about 120 requests a minute, every
#: one admitted, for 40 % of a core; this holds such a client to a quarter of that.
DEFAULT_RATE_PER_MIN = 30.0


def limits_from_args(a) -> Limits:
    """The admission bounds a served instance runs under (`create_app`'s own default has no rate)."""
    return dataclasses.replace(Limits(), max_inflight=a.max_inflight,
                               rate_per_min=a.rate_per_min or None)

_DEFAULT_SNAPSHOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "openapi.json")


def openapi_document() -> dict:
    """The contract, generated from an app with NO run directory.

    Generating it data-free is the point: the snapshot must describe the API surface, so it cannot
    be allowed to vary with whatever happens to be in someone's `models/`.
    """
    from main.prober.web.app import create_app
    return create_app(None).openapi()


def _canonical(doc: dict) -> str:
    return json.dumps(doc, indent=2, sort_keys=True) + "\n"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m main.prober.web",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("run", nargs="?", default=None, metavar="PATH",
                    help="a models/ directory (the picker enumerates its runs) or a single run "
                         "dir (the picker then offers only that one)")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default loopback)")
    ap.add_argument("--port", type=int, default=6008, help="port (default 6008)")
    ap.add_argument("--job-workers", type=int, default=2,
                    help="concurrent falsify/calibration jobs (default 2 — each spawns the Rust "
                         "search_driver)")
    ap.add_argument("--max-inflight", type=int, default=Limits.max_inflight,
                    help="anonymous page / API requests running at once; one more is answered "
                         f"503 at once, never queued (default {Limits.max_inflight})")
    ap.add_argument("--rate-per-min", type=float, default=DEFAULT_RATE_PER_MIN,
                    help="sustained requests a minute from one client address, keyed on "
                         "CF-Connecting-IP from the loopback tunnel; over it is a 429 "
                         f"(default {DEFAULT_RATE_PER_MIN:g}; 0 = no per-client rate)")
    ap.add_argument("--max-connections", type=int, default=MAX_CONNECTIONS,
                    help="open connections; one more is closed at accept "
                         f"(default {MAX_CONNECTIONS})")
    ap.add_argument("--open", dest="open_access", action="store_true",
                    help="no password: anyone may start the expensive probes. For a laptop, "
                         "NOT for anything reachable off this box.")
    ap.add_argument("--openapi", nargs="?", const=_DEFAULT_SNAPSHOT, default=None,
                    metavar="PATH", help="write the OpenAPI contract and exit "
                                         f"(default {os.path.basename(_DEFAULT_SNAPSHOT)})")
    ap.add_argument("--check-openapi", action="store_true",
                    help="exit 1 if the committed openapi.json is stale (drift gate)")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    from utils.bridge.sim_bridge_bin import refuse_search_impl_flag

    argv = list(sys.argv[1:] if argv is None else argv)
    refuse_search_impl_flag(argv, "python -m main.prober.web")
    a = ap.parse_args(argv)

    if a.check_openapi:
        want = _canonical(openapi_document())
        if not os.path.exists(_DEFAULT_SNAPSHOT):
            print(f"MISSING {_DEFAULT_SNAPSHOT}")
            return 1
        with open(_DEFAULT_SNAPSHOT) as fh:
            cur = fh.read()
        if cur != want:
            print(f"STALE {_DEFAULT_SNAPSHOT} — regenerate with: "
                  "python -m main.prober.web --openapi")
            return 1
        print(f"OK {_DEFAULT_SNAPSHOT} is current")
        return 0

    if a.openapi:
        with open(a.openapi, "w") as fh:
            fh.write(_canonical(openapi_document()))
        print(f"wrote {a.openapi}")
        return 0

    if a.run is None:
        ap.error("a run directory is required to serve (or use --openapi / --check-openapi)")
    # `build_trace_tree` TOLERATES a path with no traces — it returns an empty tree rather than
    # raising. On the CLI that is fine (you see an empty JSON object); on a web page it renders as
    # a confident "0 battles captured", which reads as a finding about the run rather than a typo
    # in the path. So the check lives here, at startup, where it can still be a hard error.
    if not os.path.exists(a.run):
        ap.error(f"no such run path: {a.run}")

    from main.prober.web.app import create_app
    from main.prober.web.auth import ENV_FILE_VAR, ENV_VAR, default_key_path, load_password

    password = load_password()
    app = create_app(os.path.abspath(a.run), max_job_workers=a.job_workers,
                     password=password, open_access=a.open_access, limits=limits_from_args(a),
                     # the signing key outlives a restart (the watchdog restarts this service often)
                     cookie_key_file=default_key_path() if password else None)
    n_runs = len(app.state.runs.list_runs())

    print(f"prober web → http://{a.host}:{a.port}   ({n_runs} run(s) under {a.run})")
    print("  probe engine: rust (search_driver)")
    # Say the access posture out loud at startup. A hosted instance silently running with the
    # probes wide open, or silently unable to run them at all, are both states an operator should
    # learn from the log rather than from a user's confusion.
    if a.open_access:
        print("  probes: OPEN — no password required. Do not expose this beyond loopback.")
    elif password:
        print("  probes: locked behind the shared password (reading stays anonymous)")
    else:
        print(f"  probes: DISABLED — no password set. Set {ENV_VAR} or {ENV_FILE_VAR} "
              f"(reading still works).")
    lim = app.state.load.limits
    print(f"  admission: {lim.max_inflight} anonymous requests in flight (+{lim.unlocked_extra} "
          f"unlocked), {lim.rate_per_min or 'no'} a minute per client, "
          f"{a.max_connections} connections", flush=True)
    from main.prober.web.server import serve
    serve(app, a.host, a.port, max_connections=a.max_connections, load=app.state.load)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
