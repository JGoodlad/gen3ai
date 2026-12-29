"""``utils.showdown_server``: the one way a local Showdown server is started.

* the launch (argv, environment, generated config) and every refusal, with no process;
* the state directory: written only under itself, one server at a time, only its own left-over server stopped;
* THE GUARD in a real Node process (``integration``): every outgoing API is refused before a packet or a DNS query and
  written down with its target and stack; loopback, a unix socket and LISTENING on every address are not refused; a
  Node child inherits it; without its log it does not load.

Outside targets here are ``example.invalid`` (RFC 2606: never resolves) and ``192.0.2.1`` (RFC 5737: never routed), so
a guard that let one through would still reach nobody. The whole server, with a battle, is
``main/live/showdown_server_integration_test.py``.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from utils import showdown_server as SS
from utils.contention import scale_timeout
from utils.paths import repo_path
from utils.proc_argv_testing import spawn_sleeper
from utils.showdown_server import LocalShowdown, ShowdownServerError


@pytest.fixture
def checkout(tmp_path) -> Path:
    """A stand-in BUILT checkout: the three things a server needs, as empty files."""
    root = tmp_path / "checkout"
    (root / "dist" / "server").mkdir(parents=True)
    (root / "dist" / "server" / "index.js").write_text("")
    (root / "node_modules").mkdir()
    (root / "pokemon-showdown").write_text("")
    (root / "databases" / "schemas").mkdir(parents=True)
    (root / "config").mkdir()
    (root / "config" / "hosts.csv").write_text("RANGE,127.0.0.1,127.0.0.1,localhost\n")
    (root / "config" / "config.js").write_text("exports.remoteladder = true;  // the checkout's own, never read\n")
    return root


def _tree(root: Path) -> list:
    return sorted((str(p.relative_to(root)), p.is_symlink(), p.stat().st_mtime_ns) for p in root.rglob("*"))


# ---------------------------------------------------------------------------------------------- the launch
def test_the_argv_runs_the_state_directorys_own_entry_without_a_build_and_the_port_positional(checkout, tmp_path):
    srv = LocalShowdown(checkout, 9501, tmp_path / "state", node="/opt/node")
    assert srv.argv() == ["/opt/node", str(tmp_path / "state" / "root" / "pokemon-showdown"), "start", "--skip-build",
                          "--no-security", "9501"]
    assert srv.uri == "ws://127.0.0.1:9501/showdown/websocket"
    assert LocalShowdown(checkout, 9501, tmp_path / "s2", bind=SS.EVERY_ADDRESS).uri == srv.uri
    assert LocalShowdown(checkout, 9501, tmp_path / "s3", bind="192.0.2.7").uri.startswith("ws://192.0.2.7:9501/")


def test_the_environment_preloads_the_guard_into_every_node_below_and_names_the_refusal_file(checkout, tmp_path):
    srv = LocalShowdown(checkout, 9501, tmp_path / "state")
    env = srv.env({"PATH": "/bin", "NODE_OPTIONS": "--max-old-space-size=512"})
    assert env["NODE_OPTIONS"] == (f'--max-old-space-size=512 --require "{SS.GUARD}" --preserve-symlinks '
                                   "--preserve-symlinks-main")
    assert env[SS.GUARD_LOG_ENV] == str(tmp_path / "state" / "refused_connections.jsonl") == str(srv.guard_log)
    assert env["GIT_CEILING_DIRECTORIES"] == str(tmp_path / "state") and env["PATH"] == "/bin"
    assert srv.env({})["NODE_OPTIONS"].startswith("--require ") and SS.GUARD.is_file()
    assert "NODE_OPTIONS" not in os.environ or SS.GUARD.name not in os.environ["NODE_OPTIONS"], "env() copies, never edits"


def test_the_generated_config_binds_loopback_unless_the_caller_names_an_address(checkout, tmp_path):
    text = LocalShowdown(checkout, 9501, tmp_path / "a").config_text()
    assert "exports.port = 9501;" in text and 'exports.bindaddress = "127.0.0.1";' in text
    assert "exports.repl = false;" in text and "report" not in text, "Showdown's defaults but for the bind and the repl"
    lan = LocalShowdown(checkout, 9502, tmp_path / "b", bind=SS.EVERY_ADDRESS,
                        config={**SS.HEADLESS_CONFIG, "subprocesses": {"simulator": 2}}).config_text()
    assert 'exports.bindaddress = "0.0.0.0";' in lan and "exports.reportbattlejoins = false;" in lan
    assert 'exports.subprocesses = {"simulator": 2};' in lan and "exports.debugsimprocesses = false;" in lan
    assert not ({"remoteladder", "autosavereplays"} & set(SS.HEADLESS_CONFIG) | set(SS.BASE_CONFIG) - {"repl"})


def test_no_tracked_file_starts_a_showdown_server_but_through_this_module():
    """THE DEFECT (2026-12-28): ``npm run showdown`` and the add-on's browser bench ran the checkout's entry script
    directly, without the guard. Program files only; ``designs/`` is prose and frozen measurement records."""
    raw = re.compile(r"""pokemon-showdown["']?,?\s+["']?start\b|["']start["'],.*--no-security""")
    assert raw.search("node deps/pokemon-showdown/pokemon-showdown start --no-security"), "the scan is not vacuous"
    files = subprocess.run(["git", "ls-files", "*.sh", "*.py", "*.mjs", "*.js", "*.json"], cwd=repo_path(),
                           capture_output=True, text=True, check=True).stdout.split()
    files = [f for f in files if not f.startswith("designs/") and not f.endswith("_test.py")]
    assert {"package.json", "src/main/assist/e2e/run_all.sh", "scripts/showdown.sh"} <= set(files)
    assert [f for f in files if raw.search(repo_path(f).read_text(errors="replace"))] == ["src/utils/showdown_server.py"]
    for f in ("scripts/showdown.sh", "src/main/assist/e2e/run_all.sh"):
        assert "-m utils.showdown_server" in repo_path(f).read_text(), f
    assert json.loads(repo_path("package.json").read_text())["scripts"]["showdown"] == "./scripts/showdown.sh"


@pytest.mark.parametrize("argv, why", [(["8000"], "refusing port 8000"), (["8001"], "refusing port 8001"),
                                       (["9501", "--state-dir", str(repo_path("deps", "x"))], "under deps/")])
def test_the_command_refuses_what_the_starter_refuses(argv, why, capsys):
    assert SS.main(argv) == 2 and why in capsys.readouterr().err


def test_the_command_needs_a_port_of_the_callers_own(capsys):
    with pytest.raises(SystemExit) as e:
        SS.main([])
    assert e.value.code == 2 and "9XXX" in capsys.readouterr().err


def test_the_command_refuses_a_port_that_already_answers(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(LocalShowdown, "listening", lambda self: True)
    assert SS.main(["9501", "--state-dir", str(tmp_path / "s")]) == 2
    assert "already answering" in capsys.readouterr().err and not (tmp_path / "s").exists()


@pytest.mark.parametrize("port", [8000, 8001, 80, 8080, 10000])
def test_a_port_that_is_reserved_or_not_9XXX_is_refused(checkout, tmp_path, port):
    with pytest.raises(ShowdownServerError, match=f"refusing port {port}"):
        LocalShowdown(checkout, port, tmp_path / "state")


@pytest.mark.parametrize("bind", ["localhost", "::1", "1.2.3", "", "example.invalid"])
def test_a_bind_that_is_not_an_ipv4_address_is_refused(checkout, tmp_path, bind):
    with pytest.raises(ShowdownServerError, match="not an IPv4 address"):
        LocalShowdown(checkout, 9501, tmp_path / "state", bind=bind)


@pytest.mark.parametrize("key", ["port", "bindaddress", "remoteladder", "autosavereplays", "crashguardemail"])
def test_a_config_key_that_is_the_helpers_or_reports_to_another_host_is_refused(checkout, tmp_path, key):
    with pytest.raises(ShowdownServerError, match=f"config key '{key}' is refused"):
        LocalShowdown(checkout, 9501, tmp_path / "state", config={key: True})
    with pytest.raises(ShowdownServerError, match="not a Showdown config key"):
        LocalShowdown(checkout, 9501, tmp_path / "state", config={"x; require('net')": 1})


def test_a_state_directory_inside_a_checkout_deps_or_the_old_demo_directory_is_refused(checkout, tmp_path):
    for inside in (checkout, checkout / "logs", checkout / "config" / "x"):
        with pytest.raises(ShowdownServerError, match="never live in a Showdown checkout or under deps/"):
            LocalShowdown(checkout, 9501, inside)
    with pytest.raises(ShowdownServerError, match="under deps/"):
        LocalShowdown(checkout, 9501, repo_path("deps", "state"))
    # a linked worktree: dist/ is a link to ANOTHER checkout's, and that checkout is no place for the state either
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "dist").symlink_to(checkout / "dist")
    (linked / "node_modules").symlink_to(checkout / "node_modules")
    (linked / "pokemon-showdown").write_text("")
    with pytest.raises(ShowdownServerError, match="never live in a Showdown checkout"):
        LocalShowdown(linked, 9501, checkout / "logs")
    for inside in (SS.LEGACY_DEMO_DIR, SS.LEGACY_DEMO_DIR / "showdown"):
        with pytest.raises(ShowdownServerError, match="started before 2026-12-27"):
            LocalShowdown(checkout, 9501, inside)
    assert SS.LEGACY_DEMO_DIR == Path.home() / ".cache" / "gen3ai" / "chrome_addon"


def test_a_checkout_that_is_not_built_is_refused_naming_the_fix_and_nothing_is_written(tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "pokemon-showdown").write_text("")
    srv = LocalShowdown(bare, 9501, tmp_path / "state")
    with pytest.raises(ShowdownServerError, match=r"dist/server/index.js, node_modules missing.*node build"):
        srv.prepare()
    assert not (tmp_path / "state").exists() and _tree(bare) == _tree(bare)


# ---------------------------------------------------------------------------------------------- the state directory
def test_prepare_writes_the_servers_root_under_the_state_directory_and_never_the_checkout(checkout, tmp_path):
    before = _tree(checkout)
    srv = LocalShowdown(checkout, 9501, tmp_path / "out" / "state", config=SS.HEADLESS_CONFIG)
    srv.prepare()
    srv.prepare()                                                      # idempotent: a restart in the same directory
    root = tmp_path / "out" / "state" / "root"
    links = {str(p.relative_to(root)): os.readlink(p) for p in root.rglob("*") if p.is_symlink()}
    assert links == {"pokemon-showdown": str(checkout / "pokemon-showdown"), "dist": str(checkout / "dist"),
                     "node_modules": str(checkout / "node_modules"),
                     "databases/schemas": str(checkout / "databases" / "schemas")}
    assert (root / "config" / "config.js").read_text() == srv.config_text()
    assert all((root / rel).is_dir() and not (root / rel).is_symlink() for rel in SS.SKELETON)
    assert (root / "config" / "hosts.csv").read_text() == (checkout / "config" / "hosts.csv").read_text()
    assert not (root / "config" / "hosts.csv").is_symlink(), "a copy: the server may rewrite it"
    assert srv.pid_file.parent == srv.guard_log.parent == srv.log_path.parent == tmp_path / "out" / "state"
    assert _tree(checkout) == before, "the checkout is read, never written"
    srv.release()


def test_one_server_holds_a_state_directory_at_a_time(checkout, tmp_path):
    first = LocalShowdown(checkout, 9501, tmp_path / "state")
    second = LocalShowdown(checkout, 9502, tmp_path / "state")
    first.claim()
    first.claim()
    for refused in (second.claim, second.prepare, second.spawn, second.reap_left_over):
        with pytest.raises(ShowdownServerError, match="another process is running"):
            refused()
    assert not (tmp_path / "state" / "root").exists(), "the refused one wrote nothing"
    first.release()
    second.claim()                                                    # the holder is gone: the directory is free
    second.release()


def test_a_claim_ends_with_the_process_that_took_it(checkout, tmp_path):
    code = ("import sys; from utils.showdown_server import LocalShowdown; "
            "s = LocalShowdown(sys.argv[1], 9501, sys.argv[2]); s.claim(); print('held', flush=True); sys.stdin.read()")
    child = subprocess.Popen([sys.executable, "-c", code, str(checkout), str(tmp_path / "state")],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "held"
        with pytest.raises(ShowdownServerError, match="another process is running"):
            LocalShowdown(checkout, 9502, tmp_path / "state").claim()
    finally:
        child.stdin.close()
        child.wait(timeout=scale_timeout(30))
    mine = LocalShowdown(checkout, 9502, tmp_path / "state")
    mine.claim()
    mine.release()


def test_only_the_left_over_server_of_this_state_directory_is_stopped(checkout, tmp_path):
    srv = LocalShowdown(checkout, 9501, tmp_path / "state")
    assert not srv.reap_left_over(), "no pid file"
    other = spawn_sleeper(60, name=str(tmp_path / "elsewhere" / "root" / "pokemon-showdown"))
    mine = spawn_sleeper(60, name=str(srv.entry))
    try:
        srv.pid_file.write_text(str(other.pid))
        assert not srv.reap_left_over() and other.poll() is None, "another directory's server is not ours to stop"
        srv.pid_file.write_text("not a pid")
        assert not srv.reap_left_over()
        srv.pid_file.write_text(str(mine.pid))
        import threading
        threading.Thread(target=mine.wait, daemon=True).start()
        assert srv.reap_left_over()
        assert mine.wait(scale_timeout(10)) != 0 and other.poll() is None
    finally:
        for p in (mine, other):
            p.kill()
            p.wait()
        srv.release()


def test_stop_is_idempotent_and_leaves_a_pid_file_it_did_not_write(checkout, tmp_path):
    srv = LocalShowdown(checkout, 9501, tmp_path / "state")
    srv.claim()
    srv.pid_file.write_text("12345")
    srv.stop()
    srv.stop()
    assert srv.pid_file.read_text() == "12345" and srv.refusals() == []


# ---------------------------------------------------------------------------------------------- the guard, in Node
PROBE = r"""
const net = require('net'), tls = require('tls'), http = require('http'), https = require('https');
const dns = require('dns'), dgram = require('dgram'), util = require('util'), cp = require('child_process');
const out = {}, waits = [];
const once = (k, f) => waits.push(new Promise(res => f(v => { out[k] = v; res(); })));
const code = e => e.code || (e.cause && e.cause.code) || String(e);
const OUT_NAME = 'example.invalid', OUT_IP = '192.0.2.1';
// -- an outside target, by every API ---------------------------------------------------------------
once('net_name', r => net.connect(443, OUT_NAME).on('error', e => r(code(e))).on('connect', () => r('CONNECTED')));
once('net_ip', r => net.connect({host: OUT_IP, port: 80}).on('error', e => r(code(e))).on('connect', () => r('CONNECTED')));
once('net_mapped', r => net.connect({host: '::ffff:' + OUT_IP, port: 80}).on('error', e => r(code(e))));
once('net_any', r => net.connect({host: '0.0.0.0', port: 9}).on('error', e => r(code(e))).on('connect', () => r('CONNECTED')));
once('tls', r => tls.connect({host: OUT_NAME, port: 443}).on('error', e => r(code(e))));
once('http', r => http.get(`http://${OUT_NAME}/x`).on('error', e => r(code(e))));
once('https', r => https.get(`https://${OUT_NAME}/x`).on('error', e => r(code(e))));
once('fetch', r => fetch(`https://${OUT_NAME}/x`).then(() => r('FETCHED'), e => r(code(e))));
once('lookup', r => dns.lookup(OUT_NAME, (e, a) => r(e ? code(e) : a)));
once('lookup_promise', r => dns.promises.lookup(OUT_NAME).then(a => r(a), e => r(code(e))));
once('lookup_promisified', r => util.promisify(dns.lookup)(OUT_NAME).then(a => r(a), e => r(code(e))));
once('resolve4', r => dns.resolve4(OUT_NAME, (e, a) => r(e ? code(e) : a)));
once('reverse_loopback', r => dns.reverse('127.0.0.1', (e, a) => r(e ? code(e) : a)));
once('resolver', r => new dns.Resolver().resolveTxt(OUT_NAME, (e, a) => r(e ? code(e) : a)));
once('resolver_promise', r => new dns.promises.Resolver().resolve(OUT_NAME).then(a => r(a), e => r(code(e))));
once('lookup_service', r => dns.lookupService(OUT_IP, 80, (e, a) => r(e ? code(e) : a)));
once('udp_send', r => { const s = dgram.createSocket('udp4'); s.send(Buffer.from('x'), 53, OUT_IP, e => { r(e ? code(e) : 'SENT'); s.close(); }); });
once('udp_send_name', r => { const s = dgram.createSocket('udp4'); s.on('error', e => { r(code(e)); s.close(); }); s.send('x', 53, OUT_NAME); });
once('udp_connect', r => { const s = dgram.createSocket('udp4'); s.connect(53, OUT_IP, e => { r(e ? code(e) : 'CONNECTED'); s.close(); }); });
// -- loopback, a unix socket, listening on every address: NOT refused -----------------------------
once('loop_tcp', r => { const srv = net.createServer(c => c.end('hi')).listen(0, '127.0.0.1', () => {
	net.connect(srv.address().port, 'localhost').on('data', d => { r(String(d)); srv.close(); }).on('error', e => r(code(e))); }); });
once('loop_http', r => { const srv = http.createServer((q, s) => s.end('ok')).listen(0, '127.0.0.1', () => {
	http.get(`http://127.0.0.1:${srv.address().port}/`, res => { res.resume(); r(res.statusCode); srv.close(); }).on('error', e => r(code(e))); }); });
once('loop_fetch', r => { const srv = http.createServer((q, s) => s.end('ok')).listen(0, '127.0.0.1', () => {
	fetch(`http://localhost:${srv.address().port}/`).then(res => res.text()).then(t => { r(t); srv.close(); }, e => { r(code(e)); srv.close(); }); }); });
once('loop_udp', r => { const a = dgram.createSocket('udp4'); a.on('message', m => { r(String(m)); a.close(); });
	a.bind(0, '127.0.0.1', () => { const b = dgram.createSocket('udp4'); b.send('ping', a.address().port, '127.0.0.1', () => b.close()); }); });
once('listen_every_address', r => { const srv = net.createServer().listen(0, '0.0.0.0', () => { r(srv.address().address); srv.close(); }).on('error', e => r(code(e))); });
once('lookup_localhost', r => dns.lookup('localhost', (e, a) => r(e ? code(e) : net.isIP(a) !== 0)));
once('lookup_ip_literal', r => dns.lookup(OUT_IP, (e, a) => r(e ? code(e) : a)));
once('unix', r => { const path = process.argv[2]; const srv = net.createServer(c => c.end('u')).listen(path, () => {
	net.connect(path).on('data', d => { r(String(d)); srv.close(); }).on('error', e => r(code(e))); }); });
// -- a Node child, forked and spawned by name: it carries the guard too ---------------------------
const child = `require('net').connect(81, '${OUT_NAME}').on('error', e => process.stdout.write(e.code))`;
once('spawned_child', r => cp.execFile('node', ['-e', child], (e, stdout) => r(e ? code(e) : stdout)));
once('forked_child', r => { const c = cp.fork(process.argv[3], [], {silent: true}); let s = ''; c.stdout.on('data', d => { s += d; }); c.on('exit', () => r(s)); });
Promise.all(waits).then(() => console.log(JSON.stringify(out)));
"""
FORKED = "require('net').connect(82, 'example.invalid').on('error', e => process.stdout.write(e.code));"

REFUSED = {  # probe key -> (api, host, port) of the line the guard must have written
    "net_name": ("net.connect", "example.invalid", 443), "net_ip": ("net.connect", "192.0.2.1", 80),
    "net_mapped": ("net.connect", "::ffff:192.0.2.1", 80), "net_any": ("net.connect", "0.0.0.0", 9),
    "tls": ("net.connect", "example.invalid", 443), "http": ("net.connect", "example.invalid", 80),
    "https": ("net.connect", "example.invalid", 443), "fetch": ("net.connect", "example.invalid", 443),
    "lookup": ("dns.lookup", "example.invalid", None), "lookup_promise": ("dns.lookup", "example.invalid", None),
    "lookup_promisified": ("dns.lookup", "example.invalid", None),
    "resolve4": ("dns.resolve4", "example.invalid", None), "reverse_loopback": ("dns.reverse", "127.0.0.1", None),
    "resolver": ("dns.resolveTxt", "example.invalid", None), "resolver_promise": ("dns.resolve", "example.invalid", None),
    "lookup_service": ("dns.lookupService", "192.0.2.1", 80),
    "udp_send": ("dgram.send", "192.0.2.1", 53), "udp_send_name": ("dgram.send", "example.invalid", 53),
    "udp_connect": ("dgram.connect", "192.0.2.1", 53),
    "spawned_child": ("net.connect", "example.invalid", 81), "forked_child": ("net.connect", "example.invalid", 82),
}
ALLOWED = {"loop_tcp": "hi", "loop_http": 200, "loop_fetch": "ok", "loop_udp": "ping", "listen_every_address": "0.0.0.0",
           "lookup_localhost": True, "lookup_ip_literal": "192.0.2.1", "unix": "u"}


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    """ONE Node process under the environment a server gets: what each API returned, and the guard's file."""
    assert shutil.which("node"), "node is not on PATH"
    tmp = tmp_path_factory.mktemp("guard")
    (tmp / "checkout").mkdir()
    srv = LocalShowdown(tmp / "checkout", 9501, tmp / "state")
    (tmp / "probe.js").write_text(PROBE)
    (tmp / "forked.js").write_text(FORKED)
    (tmp / "state").mkdir()
    run = subprocess.run(["node", str(tmp / "probe.js"), str(tmp / "u.sock"), str(tmp / "forked.js")], env=srv.env(),
                         cwd=tmp, capture_output=True, text=True, timeout=scale_timeout(120))
    assert run.returncode == 0, run.stderr[-2000:]
    return json.loads(run.stdout), srv.refusals(), srv


@pytest.mark.integration
def test_every_outgoing_api_is_refused_for_an_outside_target_and_written_down_with_its_stack(probe):
    out, refusals, _srv = probe
    assert {k: out[k] for k in REFUSED} == {
        k: ("ENOTFOUND" if api in ("dns.lookup", "dns.lookupService") else "ECONNREFUSED")
        for k, (api, _h, _p) in REFUSED.items()}
    written = sorted((r["api"], r["host"], r["port"]) for r in refusals)
    assert written == sorted(REFUSED.values()), "one line a refusal: nothing refused unrecorded, nothing recorded twice"
    for r in refusals:
        assert r["pid"] > 0 and r["time"].endswith("Z") and r["stack"], r
        assert not any("showdown_netguard.js" in frame for frame in r["stack"]), "the stack is the CALLER's"
    by_port = {r["port"]: r for r in refusals}
    assert any("probe.js" in f for f in by_port[80]["stack"]) and by_port[80]["program"].endswith("probe.js")
    assert by_port[82]["program"].endswith("forked.js") and by_port[81]["pid"] != by_port[82]["pid"] != by_port[80]["pid"]


@pytest.mark.integration
def test_loopback_a_unix_socket_and_listening_on_every_address_are_not_refused(probe):
    out, refusals, _srv = probe
    assert {k: out[k] for k in ALLOWED} == ALLOWED
    assert set(out) == set(REFUSED) | set(ALLOWED), "every probe is in one of the two lists"
    assert not [r for r in refusals if r["host"] in ("localhost", "127.0.0.1") and r["api"] != "dns.reverse"]


@pytest.mark.integration
def test_the_guard_does_not_load_without_a_file_to_record_in(probe):
    _out, _refusals, srv = probe
    env = srv.env()
    del env[SS.GUARD_LOG_ENV]
    run = subprocess.run(["node", "-e", "console.log('ran')"], env=env, capture_output=True, text=True,
                         timeout=scale_timeout(60))
    assert run.returncode != 0 and "ran" not in run.stdout and "GEN3AI_NETGUARD_LOG is not set" in run.stderr
