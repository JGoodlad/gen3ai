// The page hook on a fake page: the three ways a Showdown client holds its socket, and what leaves the page.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const src = fs.readFileSync(new URL('../extension/hook.js', import.meta.url), 'utf8');

class Target {
	constructor(url) { Object.assign(this, { url, on: {}, sent: [] }); }
	addEventListener(k, f) { (this.on[k] ??= []).push(f); }
	fire(k, data) { for (const f of this.on[k] || []) f({ data }); }
	send(d) { this.sent.push(d); }
	postMessage(m) { this.sent.push(m); }
}
class FakeSocket extends Target {}
FakeSocket.OPEN = 1;

function page() {
	const w = { WebSocket: FakeSocket, Worker: class extends Target {}, location: { href: 'https://play.pokemonshowdown.com/' }, URL, JSON, String, Map, Proxy, Reflect, console };
	const events = [];
	const port = { postMessage: (e) => events.push(e) };
	const listeners = [];
	w.window = w;
	w.addEventListener = (k, f) => listeners.push(f);
	vm.runInNewContext(src, w);
	const self = vm.runInContext('window', w);     // how the page's own code sees itself
	const attach = () => listeners.forEach((f) => f({ source: self, data: 'gen3ai-hook', ports: [port], stopImmediatePropagation() {} }));
	return { w, events, port, attach };
}
const BATTLE = '>battle-gen3ou-1\n|turn|1';
const plain = (x) => JSON.parse(JSON.stringify(x));

test('SockJS: every message of a frame, in order; autoplay\'s send is framed and marked', () => {
	const { w, events, port, attach } = page();
	const ws = new w.WebSocket('wss://sim3.psim.us/showdown/123/abc_def/websocket');
	assert.ok(ws instanceof FakeSocket && w.WebSocket.OPEN === 1);
	ws.fire('message', 'o');
	ws.fire('message', `a${JSON.stringify([BATTLE, '>battle-gen3ou-1\n|request|{}'])}`);
	attach();
	ws.send('["battle-gen3ou-1|/choose move 1|3"]');
	port.onmessage({ data: { t: 'send', c: 1, text: 'battle-gen3ou-1|/choose move 2|3' } });
	assert.deepEqual(plain(events), [
		{ t: 'conn', c: 1, host: 'sim3.psim.us', port: '' }, { t: 'in', c: 1, text: BATTLE }, { t: 'in', c: 1, text: '>battle-gen3ou-1\n|request|{}' },
		{ t: 'out', c: 1, text: 'battle-gen3ou-1|/choose move 1|3', auto: false }, { t: 'out', c: 1, text: 'battle-gen3ou-1|/choose move 2|3', auto: true }]);
	assert.deepEqual(ws.sent, ['["battle-gen3ou-1|/choose move 1|3"]', '["battle-gen3ou-1|/choose move 2|3"]']);
});

test('a plain socket, and the newer client\'s worker', () => {
	const { w, events, port, attach } = page();
	attach();
	const ws = new w.WebSocket('ws://localhost:9001/showdown/websocket');
	ws.fire('message', BATTLE);
	const k = new w.Worker('/js/client-connection-worker.js');
	k.postMessage({ type: 'connect', server: { host: 'sim3.psim.us', port: 443 } });
	k.fire('message', { type: 'message', data: BATTLE });
	k.postMessage({ type: 'send', data: '|/utm Team|x' });
	port.onmessage({ data: { t: 'send', c: 2, text: 'battle-gen3ou-1|/choose move 2|3' } });
	assert.deepEqual(plain(events.filter((e) => e.c === 2)), [{ t: 'conn', c: 2, host: 'sim3.psim.us', port: '443' }, { t: 'in', c: 2, text: BATTLE },
		{ t: 'out', c: 2, text: '|/utm Team|x', auto: false }, { t: 'out', c: 2, text: 'battle-gen3ou-1|/choose move 2|3', auto: true }]);
	assert.deepEqual(plain(k.sent.at(-1)), { type: 'send', data: 'battle-gen3ou-1|/choose move 2|3' });
	const other = new w.Worker('/js/other.js');
	other.postMessage({ type: 'send', data: '|/utm x' });
	assert.equal(events.filter((e) => e.c > 2).length, 0);
});

test('chat, private messages, logins and other sockets stay in the page', () => {
	const { w, events, attach } = page();
	attach();
	const ws = new w.WebSocket('ws://localhost:9001/showdown/websocket');
	for (const m of ['|pm| a| b|hello', '>lobby\n|c|x|hi', '|challstr|4|abc', '|updateuser| Me|1|60|{"secret":1}']) ws.fire('message', m);
	for (const m of ['|/trn Me,0,assertion', 'battle-gen3ou-1|hello there', '|/pm x, hi', 'lobby|/utm x', '|/search gen3ou']) ws.send(m);
	new w.WebSocket('wss://ads.example/live').fire('message', BATTLE);
	assert.deepEqual(plain(events.slice(1)), [{ t: 'in', c: 1, text: '|updateuser| Me|1' }]);
});
