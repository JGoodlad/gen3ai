"""The add-on's service: who may call it, what a request can reach, and what stops advice. No browser, no model."""
from __future__ import annotations

import base64
import http.client
import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from main.assist import catalogue as C
from main.assist import service as S
from main.assist.autoplay import autoplay_verdict
from main.live import halt as H
from main.live.reader import ReaderRefusal

TOKEN = "t" * 40
ORIGIN = f"chrome-extension://{S.EXTENSION_ID}"


class FakeFrame:
    raw = '{"frame":1}'


class FakeReader:
    """Decides at a request; refuses a line holding ``|zzz|``."""
    made: List["FakeReader"] = []

    def __init__(self) -> None:
        self.fed: List[List[str]] = []
        self.turn = 0
        self.closed = False
        FakeReader.made.append(self)

    def open(self, side: str, name: str, team: Optional[str]) -> None:
        self.opened = (side, name, team)

    def feed(self, lines: List[str]) -> Optional[FakeFrame]:
        if any("|zzz|" in ln for ln in lines):
            raise ReaderRefusal("unknown keyword 'zzz'", "refusal")
        self.fed.append(list(lines))
        return FakeFrame() if any(ln.startswith("|request|") for ln in lines) else None

    def choose(self, token: str) -> None:
        self.fed.append([token])

    def intent_label(self) -> Any:
        return 1, {"kind": 0}

    def close(self) -> None:
        self.closed = True


class FakeEngine:
    def infer(self, model: str, row: np.ndarray, mask: np.ndarray) -> Dict[str, np.ndarray]:
        return {"logp": row[:2].astype(np.float32), "intent_live": np.asarray([1, 0], np.int32)}


@pytest.fixture
def svc(tmp_path, monkeypatch):
    monkeypatch.setenv(H.HALT_ENV, str(tmp_path / "halt.json"))
    monkeypatch.setattr(S, "catalogue_key", lambda: ())
    FakeReader.made = []
    f = tmp_path / "model.onnx"
    f.write_bytes(b"weights")
    m = C.Model("m1", "M", "d", "2026-01-01", 1, tmp_path / "secret_checkpoint.zip", "ab" * 32, 7, {"files": []}, {"model.onnx": f})
    return S.Service("m1", [m], pool=S.ReaderPool(FakeReader), engine=FakeEngine())


@pytest.fixture
def http_svc(svc):
    srv = S.AssistServer(svc, host="127.0.0.1", port=0, token=TOKEN, origin=ORIGIN)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    def call(path: str, body: Any = None, *, method: str = "POST", token: Optional[str] = TOKEN, **headers: str) -> Any:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=20)
        h = {k.replace("_", "-"): v for k, v in headers.items()}
        if token is not None:
            h["Authorization"] = f"Bearer {token}"
        c.request(method, path, json.dumps(body or {}), h)
        r = c.getresponse()
        out = (r.status, dict(r.getheaders()), r.read())
        c.close()
        return out
    yield call
    srv.shutdown()
    srv.server_close()
    t.join(10)


# -- who may call ---------------------------------------------------------------------------------------------------
def test_every_route_needs_the_token(http_svc, svc):
    for path in [*svc.routes, "/v1/model/file", "/nope"]:
        for tok in (None, "", "x" * 40, TOKEN[:-1]):
            status, _, body = http_svc(path, {"model": "m1", "file": "model.onnx"}, token=tok)
            assert status == 401 and b"weights" not in body, (path, tok)
    assert http_svc("/v1/hello")[0] == 200


def test_a_web_page_is_refused_even_with_the_token(http_svc):
    for origin in ("https://evil.example", "https://play.pokemonshowdown.com", "null", "chrome-extension://" + "a" * 32):
        status, headers, _ = http_svc("/v1/hello", Origin=origin)
        assert status == 403 and "Access-Control-Allow-Origin" not in headers
        assert http_svc("/v1/hello", method="OPTIONS", token=None, Origin=origin)[0] == 403
    status, headers, _ = http_svc("/v1/hello", Origin=ORIGIN)
    assert status == 200 and headers["Access-Control-Allow-Origin"] == ORIGIN
    status, headers, _ = http_svc("/v1/hello", method="OPTIONS", token=None, Origin=ORIGIN)
    assert status == 204 and "authorization" in headers["Access-Control-Allow-Headers"]


def test_a_foreign_host_name_is_refused(http_svc):
    assert http_svc("/v1/hello", Host="rebound.example:9371")[0] == 403
    assert http_svc("/v1/hello", Host="192.168.0.80:9371")[0] == 200
    assert http_svc("/v1/hello", Host="localhost:9371")[0] == 200


def test_the_token_is_never_answered_or_printed(http_svc, capfd):
    for path in ("/v1/hello", "/v1/infer", "/nope"):
        assert TOKEN.encode() not in http_svc(path)[2]
    out = capfd.readouterr()
    assert TOKEN not in out.out + out.err


def test_the_token_file_is_private_and_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("GEN3AI_ASSIST_TOKEN_FILE", str(tmp_path / "d" / "token"))
    tok = S.load_token()
    assert len(tok) >= 32 and S.load_token() == tok
    assert (tmp_path / "d" / "token").stat().st_mode & 0o777 == 0o600
    assert S.load_token(rotate=True) != tok


def test_the_reserved_ports_are_refused(svc):
    for port in (8000, 8001):
        with pytest.raises(ValueError, match="reserved"):
            S.AssistServer(svc, host="127.0.0.1", port=port, token=TOKEN, origin=ORIGIN)


def test_it_listens_on_this_machine_only_unless_told(monkeypatch, tmp_path):
    from main.assist import __main__ as M
    bound: List[str] = []

    class Server:
        def __init__(self, svc: Any, *, host: str, **kw: Any) -> None:
            bound.append(host)

        def serve_forever(self) -> None:
            if threading.current_thread() is threading.main_thread():
                raise KeyboardInterrupt

        def server_close(self) -> None:
            pass
    monkeypatch.setenv(H.HALT_ENV, str(tmp_path / "halt.json"))
    monkeypatch.setenv("GEN3AI_ASSIST_TOKEN_FILE", str(tmp_path / "token"))
    monkeypatch.setattr(S, "AssistServer", Server)
    monkeypatch.setattr(C, "load_catalogue", lambda *a, **k: ("m1", [C.Model("m1", "M", "", "", 0, tmp_path, "", 0)]))
    monkeypatch.setattr(S.Engine, "readout", lambda self, m: None)
    monkeypatch.setattr("main.live.reader.live_reader_argv", lambda: [])
    monkeypatch.setattr(M, "lan_address", lambda: "192.0.2.7")
    monkeypatch.setattr("signal.signal", lambda *a: None)
    assert M.main([]) == 0 and bound == ["127.0.0.1"]
    bound.clear()
    assert M.main(["--lan"]) == 0 and bound == ["127.0.0.1", "192.0.2.7"]


# -- what a request can reach -----------------------------------------------------------------------------------------
def test_a_file_is_reached_only_through_the_catalogue(http_svc):
    status, _, body = http_svc("/v1/model/file", {"model": "m1", "file": "model.onnx"})
    assert (status, body) == (200, b"weights")
    for file in ("secret_checkpoint.zip", "../model.onnx", "/etc/passwd", "model.onnx/../model.onnx", ""):
        assert http_svc("/v1/model/file", {"model": "m1", "file": file})[0] == 404
    assert http_svc("/v1/model/file", {"model": "../m1", "file": "model.onnx"})[0] == 404
    assert http_svc("/../../etc/passwd")[0] == 404 and http_svc("/v1/hello", method="GET")[0] == 405


def test_hello_names_no_path_on_the_box(http_svc, tmp_path):
    body = http_svc("/v1/hello")[2]
    assert str(tmp_path).encode() not in body and b"secret_checkpoint" not in body


def test_an_oversized_or_malformed_body_is_refused(http_svc):
    assert http_svc("/v1/hello", Content_Length=str(S.MAX_BODY + 1))[0] == 413
    assert http_svc("/v1/hello", [1])[0] == 400


# -- the reader routes --------------------------------------------------------------------------------------------------
def opened(svc: S.Service, **kw: Any) -> Dict[str, Any]:
    return svc.reader_open({"room": "battle-gen3ou-1", "side": "p1", "name": "A", "team": "T", **kw})


def test_a_repeated_write_is_answered_from_memory_and_a_gap_is_refused(svc):
    sid = opened(svc)["sid"]
    a = svc.reader_feed({"sid": sid, "n": 1, "lines": ["|request|{}"]})
    assert a["frame"] == FakeFrame.raw
    assert svc.reader_feed({"sid": sid, "n": 1, "lines": ["|request|{}"]}) == a
    assert FakeReader.made[-1].fed == [["|request|{}"]]
    with pytest.raises(S.ApiError) as ei:
        svc.reader_feed({"sid": sid, "n": 3, "lines": ["|turn|2"]})
    assert ei.value.code == "order"


def test_a_rebuilt_reader_replays_the_operations_in_order(svc):
    ops = [{"w": ["|a|"]}, {"w": ["|request|{}"]}, {"c": "move 1"}, {"w": ["|b|"]}]
    r = opened(svc, ops=ops)
    assert FakeReader.made[-1].fed == [["|a|"], ["|request|{}"], ["move 1"], ["|b|"]]
    assert (r["frame"], r["at"], r["label"]) == (FakeFrame.raw, 1, {"kind": 0})


def test_a_room_line_never_reaches_the_reader(svc):
    sid = opened(svc)["sid"]
    for ln in ("|c|x|hi", "", "|inactive|x"):
        with pytest.raises(S.ApiError):
            svc.reader_feed({"sid": sid, "n": 1, "lines": [ln]})
    assert FakeReader.made[-1].fed == []


def test_a_refusal_records_the_halt_and_stops_every_battle(svc):
    first, other = opened(svc)["sid"], opened(svc)["sid"]
    svc.reader_feed({"sid": first, "n": 1, "lines": ["|start"]})
    with pytest.raises(S.ApiError) as ei:
        svc.reader_feed({"sid": first, "n": 2, "lines": ["|zzz|p1a: X"]})
    assert ei.value.code == "refused"
    rec = H.read_halt()
    assert rec is not None and rec["battle_id"] == "battle-gen3ou-1" and rec["entry_point"] == "main.assist"
    assert rec["offending_lines"] == ["|zzz|p1a: X"] and rec["stream_tail"] == ["|start", "|zzz|p1a: X"]
    for call in (lambda: opened(svc), lambda: svc.reader_feed({"sid": other, "n": 1, "lines": ["|start"]})):
        with pytest.raises(S.ApiError) as ei:
            call()
        assert ei.value.code == "halted"
    assert svc.hello({})["halt"]["battle"] == "battle-gen3ou-1"


def test_the_browser_readers_refusal_is_the_same_halt(svc):
    svc.halt({"room": "battle-gen3ou-2", "reason": "unknown keyword", "offending": ["|zzz|"], "stream": ["|start", "|zzz|"]})
    rec = H.read_halt()
    assert rec is not None and rec["battle_id"] == "battle-gen3ou-2" and "browser" in rec["entry_point"]


def test_the_oldest_reader_makes_room(svc):
    sids = [opened(svc)["sid"] for _ in range(S.MAX_READERS + 1)]
    assert FakeReader.made[0].closed and not FakeReader.made[1].closed
    with pytest.raises(S.ApiError) as ei:
        svc.reader_feed({"sid": sids[0], "n": 1, "lines": []})
    assert ei.value.code == "gone"


def test_the_open_battles_are_counted_and_only_counted(svc, monkeypatch):
    """What an update waits on: readers held now. Open adds one, close takes it away, and a battle nobody has touched for
    OPEN_IDLE_S (a tab closed mid-game) stops counting without being closed."""
    assert svc.hello({})["open_battles"] == 0 == svc.pool.open_count()
    a = svc.reader_open({"room": "battle-gen3ou-secretroom", "side": "p1", "name": "SecretAccount", "team": "t"})["sid"]
    b = svc.reader_open({"room": "battle-gen3ou-otherroom", "side": "p2", "name": "SecretAccount", "team": "t"})["sid"]
    svc.reader_feed({"sid": a, "n": 1, "lines": ["|secretline|x"]})
    hello = svc.hello({})
    assert hello["open_battles"] == 2 and type(hello["open_battles"]) is int
    said = json.dumps(hello).lower()
    assert not any(x in said for x in ("secretroom", "otherroom", "secretaccount", "secretline", a, b))
    svc.pool.get(b).touched -= S.OPEN_IDLE_S + 1
    assert svc.hello({})["open_battles"] == 1 and not FakeReader.made[1].closed, "idle: not counted, and not closed either"
    svc.reader_feed({"sid": b, "n": 1, "lines": ["|turn|2"]})
    assert svc.hello({})["open_battles"] == 2, "a battle that goes on counts again"
    svc.reader_close({"sid": a})
    assert svc.hello({})["open_battles"] == 1
    svc.reader_close({"sid": b})
    assert svc.hello({})["open_battles"] == 0


def test_status_says_how_many_battles_are_open_and_never_the_token(svc, tmp_path, monkeypatch, capfd):
    from main.assist import __main__ as M
    monkeypatch.setenv("GEN3AI_ASSIST_TOKEN_FILE", str(tmp_path / "token"))
    assert M.main(["status", "--port", "1"]) == 2, "no token file: nothing has run, and none is made"
    assert not (tmp_path / "token").exists()
    (tmp_path / "token").write_text(TOKEN + "\n")
    srv = S.AssistServer(svc, host="127.0.0.1", port=0, token=TOKEN, origin=ORIGIN)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    port = str(srv.server_address[1])
    try:
        assert M.main(["status", "--port", port]) == 0
        sid = svc.reader_open({"room": "battle-gen3ou-secretroom", "side": "p1", "name": "SecretAccount", "team": "t"})["sid"]
        assert M.main(["status", "--port", port]) == 3
        svc.reader_close({"sid": sid})
        assert M.main(["status", "--port", port]) == 0
        (tmp_path / "token").write_text("w" * 40 + "\n")
        assert M.main(["status", "--port", port]) == 2, "the route keeps its token"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(10)
    assert M.main(["status", "--port", port]) == 2, "nothing listens"
    out, err = capfd.readouterr()
    assert out.splitlines() == ["open battles: 0", "open battles: 1", "open battles: 0"]
    assert TOKEN not in out + err and "w" * 40 not in out + err and "secret" not in (out + err).lower()


def test_infer_answers_named_arrays_and_refuses_an_unknown_model(svc):
    row = base64.b64encode(np.asarray([1.5, 2.5, 3], "<f4").tobytes()).decode()
    r = svc.infer({"model": "m1", "row": row, "mask": [1] * 11})
    assert np.frombuffer(base64.b64decode(r["outputs"]["logp"]["b64"]), "<f4").tolist() == [1.5, 2.5]
    assert r["outputs"]["intent_live"]["dtype"] == "i4"
    with pytest.raises(S.ApiError):
        svc.infer({"model": "other", "row": row, "mask": [1] * 11})


# -- autoplay -----------------------------------------------------------------------------------------------------------
@pytest.fixture
def ladder_files(tmp_path, monkeypatch):
    import datetime as dt

    from main import ladder_guard as G
    monkeypatch.setenv(H.HALT_ENV, str(tmp_path / "halt.json"))
    monkeypatch.setenv(G.APPROVAL_ENV, str(tmp_path / "approval.json"))
    monkeypatch.setenv(G.DRIFT_ENV, str(tmp_path / "drift.json"))
    now = dt.datetime.now(dt.timezone.utc)

    def write(*, account: Optional[str] = None, registered: bool = True, drift: bool = False) -> None:
        if account is not None:
            (tmp_path / "approval.json").write_text(json.dumps({"purpose": "a test", "bot_registered": registered, "account": account,
                                                                "expires": (now + dt.timedelta(hours=2)).isoformat()}))
        if drift:
            (tmp_path / "drift.json").write_text(json.dumps({"time": now.isoformat(), "status": "green", "format": "gen3ou"}))
    return write


def verdict(host: str = "sim3.psim.us", account: str = "OurBot") -> Any:
    return autoplay_verdict(host=host, battle_format="gen3ou", account=account)


@pytest.mark.parametrize("human", [True, False])
def test_public_autoplay_needs_a_registered_account_and_a_green_drift_scan(ladder_files, monkeypatch, human):
    from main import ladder_guard as G
    if human:                                       # a person's own session is asked for the registration too
        monkeypatch.setattr(G, "agent_session_reasons", lambda environ=None: [])
    assert not verdict()[0]
    ladder_files(drift=True)
    ok, why = verdict()
    assert not ok and "registered bot" in why
    ladder_files(account="OurBot", registered=False)
    ok, why = verdict()
    assert not ok and "registered bot" in why
    ladder_files(account="SomeoneElse")
    assert not verdict()[0]
    ladder_files(account="OurBot")
    assert verdict()[0]
    assert not verdict(account="")[0]


def test_public_autoplay_without_the_drift_scan_is_refused(ladder_files):
    ladder_files(account="OurBot")
    ok, why = verdict()
    assert not ok and "drift" in why


def test_a_local_server_is_free_and_a_halt_stops_even_that(ladder_files):
    for host in ("localhost", "127.0.0.1", "[::1]"):
        assert verdict(host)[0]
    assert not verdict("localhost.evil.example")[0]
    H.record_halt(reason="x", entry_point="test")
    ok, why = verdict("localhost")
    assert not ok and "HALTED" in why


# -- the catalogue -------------------------------------------------------------------------------------------------------
def write_catalogue(d: Path, best: str = "a", sha: Optional[str] = None) -> Path:
    f = d / "a.zip"
    f.write_bytes(b"A")
    p = d / "cat.json"
    p.write_text(json.dumps({"best": best, "models": [{"id": "a", "name": "A", "description": "", "date": "", "steps": 1,
                                                       "path": str(f), "sha256": sha or C.sha256_file(f)}]}))
    return p


def test_a_file_that_is_not_the_named_one_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(C.BUNDLES_ENV, str(tmp_path / "none"))
    assert C.load_catalogue(write_catalogue(tmp_path))[0] == "a"
    with pytest.raises(C.CatalogueError, match="sha256"):
        C.load_catalogue(write_catalogue(tmp_path, sha="0" * 64))
    with pytest.raises(C.CatalogueError, match="best"):
        C.load_catalogue(write_catalogue(tmp_path, best="b"))


def test_an_edit_is_followed_and_a_bad_edit_keeps_the_last_good_one(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv(H.HALT_ENV, str(tmp_path / "halt.json"))
    monkeypatch.setenv(C.BUNDLES_ENV, str(tmp_path / "none"))
    p = write_catalogue(tmp_path)
    monkeypatch.setenv(C.CATALOGUE_ENV, str(p))
    svc = S.Service(*C.load_catalogue(), pool=S.ReaderPool(FakeReader), engine=FakeEngine())
    p.write_text("{")
    os.utime(p, ns=(1, 1))
    h = svc.hello({})
    assert h["best"] == "a" and "unreadable" in h["catalogue_error"]
    write_catalogue(tmp_path)
    obj = json.loads(p.read_text())
    obj["models"].append({**obj["models"][0], "id": "b"})
    obj["best"] = "b"
    p.write_text(json.dumps(obj))
    os.utime(p, ns=(2, 2))
    h = svc.hello({})
    assert h["best"] == "b" and h["catalogue_error"] is None and len(h["models"]) == 2


def test_the_shipped_catalogue_is_hand_set_and_its_baseline_is_the_registrys():
    from utils.paths import repo_path
    obj = json.loads(C.catalogue_path().read_text())
    by = {m["id"]: m for m in obj["models"]}
    assert obj["best"] in by and "HAND-SET" in obj["note"]
    base = json.loads(repo_path("designs", "baselines.json").read_text())["baselines"]["pstar_plateau"]
    assert by["pstar_plateau"]["sha256"] == base["sha256"]
    src = Path(C.__file__).read_text()
    assert "glob" not in src.replace('bundle_dir().glob("*/manifest.json")', ""), "the catalogue must not look for runs"
