"""The master series' SERVER, with its peers and games stubbed: started the one guarded way every local Showdown server
is (``utils.showdown_server``), and the connections it was refused counted in the series' summary."""
import json
from types import SimpleNamespace

import pytest

from main.live import master_series as MS


def test_the_master_server_is_started_the_one_guarded_way_under_the_series_own_directory(tmp_path, monkeypatch):
    """`start_master` is `utils.showdown_server`: the master checkout, loopback, Showdown's default room lines, its
    state in `<out>/master_server` and its output in `<out>/master_server.log`."""
    from utils import showdown_server as SS
    started = []
    monkeypatch.setattr(SS.LocalShowdown, "start", lambda self, timeout_s=120.0: started.append(self) or self)
    monkeypatch.setattr(MS.time, "sleep", lambda s: None)
    srv = MS.start_master(tmp_path / "master", 9977, tmp_path / "out")
    assert started == [srv] and srv.showdown == tmp_path / "master" and srv.port == 9977
    assert srv.state_dir == tmp_path / "out" / "master_server" and srv.log_path == tmp_path / "out" / "master_server.log"
    assert srv.bind == SS.LOOPBACK and srv.config == SS.BASE_CONFIG
    with pytest.raises(SystemExit):
        MS.start_master(tmp_path / "master", 8000, tmp_path / "out")


def test_the_series_summary_counts_the_connections_its_server_was_refused(tmp_path, monkeypatch):
    """``MS.main`` over stubs: no Node, no peer process, no model."""
    import main.live.policy as policy_mod
    import utils.team_sources as team_sources

    monkeypatch.setenv("GEN3AI_LIVE_HALT_FILE", str(tmp_path / "sealed.json"))   # main() points it at its out dir
    monkeypatch.setattr(team_sources, "packed_teams", lambda name: ["team-a", "team-b"])
    monkeypatch.setattr(MS, "master_valid_teams", lambda showdown, teams: {"valid": list(teams), "rejected": []})
    monkeypatch.setattr(policy_mod, "ModelPolicy", lambda path, temperature=0.0: object())
    server = SimpleNamespace(refusals=lambda: [{"host": "play.pokemonshowdown.com"}], guard_log=tmp_path / "refused.jsonl")
    stopped = []
    monkeypatch.setattr(MS, "start_master", lambda showdown, port, out: server)
    monkeypatch.setattr(MS, "stop", stopped.append)

    async def self_games(uri, n, policy, teams, seed, rec):
        return {"played": n}
    monkeypatch.setattr(MS, "self_games", self_games)

    out = tmp_path / "out"
    rc = MS.main(["--model", "m.zip", "--showdown", str(tmp_path / "sd"), "--port", "9977", "--bots", "",
                  "--self-games", "1", "--out", str(out)])
    summary = json.loads((out / "summary.json").read_text())
    assert rc == 0 and summary["verdict_c"] == "PASS" and summary["cells"]["self:self"]["played"] == 1
    assert summary["server_refused_connections"] == 1 and stopped[-1] is server
