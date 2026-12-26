// The page hook on a fake page: the three ways a Showdown client holds its socket, and what leaves the page.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

// (the manifest loads `choice.js` just before the hook, in the page's own world)
const src = ['choice.js', 'hook.js'].map((f) => fs.readFileSync(new URL(`../extension/${f}`, import.meta.url), 'utf8')).join('\n');

class Target {
	constructor(url) { Object.assign(this, { url, on: {}, sent: [] }); }
	addEventListener(k, f) { (this.on[k] ??= []).push(f); }
	fire(k, data) { for (const f of this.on[k] || []) f({ data }); }
	send(d) { this.sent.push(d); }
	postMessage(m) { this.sent.push(m); }
}
class FakeSocket extends Target {}
FakeSocket.OPEN = 1;

/** A page at `href`; `mode` is what the demo's own page writes on its root element (`data-gen3ai-mode`). */
function page(href = 'https://play.pokemonshowdown.com/', mode = undefined, saved = null) {
	const at = new URL(href);
	const w = { WebSocket: FakeSocket, Worker: class extends Target {}, location: { href, port: at.port, hostname: at.hostname }, URL, JSON, String, Map, Proxy, Reflect, console,
		document: { documentElement: { dataset: mode === undefined ? {} : { gen3aiMode: mode } } },
		sessionStorage: { gd: saved, getItem(k) { return this[k] ?? null; } } };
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
// (a battle message the page received, and a choice it sent, carry the time they did, `at`, for the saved game)
const strip = (e) => {
	if (!e || typeof e !== 'object' || !('at' in e)) return e;
	assert.equal(typeof e.at, 'number');
	const { at, ...rest } = e;
	return rest;
};
const plain = (x) => {
	const y = JSON.parse(JSON.stringify(x));
	return Array.isArray(y) ? y.map(strip) : y;
};

const DEMO = 'http://192.0.2.7:9722/';
const CHOICE = 'battle-gen3ou-1|/choose move earthquake|3';

test('SockJS: every message of a frame, in order; on the demo\'s Watch scene autoplay\'s send is framed and marked', () => {
	const { w, events, port, attach } = page(DEMO, 'simple watch');
	const ws = new w.WebSocket('wss://sim3.psim.us/showdown/123/abc_def/websocket');
	assert.ok(ws instanceof FakeSocket && w.WebSocket.OPEN === 1);
	ws.fire('message', 'o');
	ws.fire('message', `a${JSON.stringify([BATTLE, '>battle-gen3ou-1\n|request|{}'])}`);
	attach();
	ws.send('["battle-gen3ou-1|/choose move 1|3"]');
	port.onmessage({ data: { t: 'send', c: 1, text: CHOICE } });
	assert.deepEqual(plain(events), [
		{ t: 'conn', c: 1, host: 'sim3.psim.us', port: '' }, { t: 'in', c: 1, text: BATTLE }, { t: 'in', c: 1, text: '>battle-gen3ou-1\n|request|{}' },
		{ t: 'out', c: 1, text: 'battle-gen3ou-1|/choose move 1|3', auto: false }, { t: 'out', c: 1, text: CHOICE, auto: true }]);
	assert.deepEqual(ws.sent, ['["battle-gen3ou-1|/choose move 1|3"]', JSON.stringify([CHOICE])]);
	assert.ok(events.filter((e) => e.t === 'in' || e.t === 'out').every((e) => Number.isFinite(e.at)), 'the saved game needs the time of each');
});

test('a plain socket, and the newer client\'s worker', () => {
	const { w, events, port, attach } = page(DEMO, 'simple watch');
	attach();
	const ws = new w.WebSocket('ws://localhost:9001/showdown/websocket');
	ws.fire('message', BATTLE);
	const k = new w.Worker('/js/client-connection-worker.js');
	k.postMessage({ type: 'connect', server: { host: 'sim3.psim.us', port: 443 } });
	k.fire('message', { type: 'message', data: BATTLE });
	k.postMessage({ type: 'send', data: '|/utm Team|x' });
	port.onmessage({ data: { t: 'send', c: 2, text: CHOICE } });
	assert.deepEqual(plain(events.filter((e) => e.c === 2)), [{ t: 'conn', c: 2, host: 'sim3.psim.us', port: '443' }, { t: 'in', c: 2, text: BATTLE },
		{ t: 'out', c: 2, text: '|/utm Team|x', auto: false }, { t: 'out', c: 2, text: CHOICE, auto: true }]);
	assert.deepEqual(plain(k.sent.at(-1)), { type: 'send', data: CHOICE });
	const other = new w.Worker('/js/other.js');
	other.postMessage({ type: 'send', data: '|/utm x' });
	assert.equal(events.filter((e) => e.c > 2).length, 0);
});

test('the real site\'s request id (a number, a dot, hex digits) leaves the page exactly as sent, and the page keeps no handle on the splitter', () => {
	const { w, events, attach } = page();
	attach();
	assert.equal(w.Gen3Choice, undefined, 'the page\'s own world is left as it was');
	const ws = new w.WebSocket('wss://sim3.psim.us/showdown/123/abc_def/websocket');
	const sent = ['battle-gen3ou-1|/choose switch 2|2.fedcba9876543210', 'battle-gen3ou-1|/move 1|4.0123456789abcdef', 'battle-gen3ou-1|/undo |4.0123456789abcdef', 'battle-gen3ou-1|/choose move 1|what-is-this'];
	for (const m of sent) ws.send(JSON.stringify([m]));
	assert.deepEqual(plain(events.filter((e) => e.t === 'out')), sent.map((text) => ({ t: 'out', c: 1, text, auto: false })));
});

test('autoplay\'s own send is never in the real site\'s form: a request id with a suffix is refused on the Watch scene too', () => {
	const { w, port, attach } = page(DEMO, 'simple watch');
	attach();
	const ws = new w.WebSocket('ws://192.0.2.7:9721/showdown/websocket');
	for (const text of ['battle-gen3ou-1|/choose move earthquake|3.fedcba9876543210', 'battle-gen3ou-1|/choose move earthquake|x', 'battle-gen3ou-1|/move earthquake|3', 'battle-gen3ou-1|/choose move earthquake, move surf|3']) {
		port.onmessage({ data: { t: 'send', c: 1, text } });
	}
	assert.deepEqual(ws.sent, []);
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

// THE STANDING RULE: in a battle of the player's own the add-on never writes to the socket, whatever it is told.
test('a normal battle can never send a move: only the demo page in its Watch scene writes to a socket', () => {
	const pages = [
		['https://play.pokemonshowdown.com/', undefined], ['https://play.pokemonshowdown.com/', 'simple watch'],        // the public site, even if it claimed the scene
		['https://sim3.psim.us/', 'simple watch'], ['https://localhost--9731.psim.us/', 'simple watch'], ['http://localhost:8000/', 'simple watch'],
		[DEMO, undefined], [DEMO, 'simple'], [DEMO, 'simple guess'], [DEMO, 'watching'],                                 // the demo's own page outside Watch
		[DEMO, 'simple', '{"me":"Player 1","room":"battle-gen3ou-1","scene":"play"}'], [DEMO, 'simple guess', '{"scene":"guess"}'], [DEMO, 'simple', 'not json'],
		['http://192.0.2.7:19722/', 'simple watch'], ['https://play.pokemonshowdown.com/', 'simple', '{"scene":"watch"}'],
	];
	for (const [href, mode, saved] of pages) {
		const { w, events, port, attach } = page(href, mode, saved);
		attach();
		const ws = new w.WebSocket('wss://sim3.psim.us/showdown/123/abc_def/websocket');
		const k = new w.Worker('/js/client-connection-worker.js');
		k.postMessage({ type: 'connect', server: { host: 'sim3.psim.us', port: 443 } });
		const sentByWorker = k.sent.length;
		for (const c of [1, 2]) port.onmessage({ data: { t: 'send', c, text: CHOICE } });
		assert.deepEqual(ws.sent, [], `${href} (${mode}) wrote to its socket`);
		assert.equal(k.sent.length, sentByWorker, `${href} (${mode}) wrote to its worker`);
		assert.equal(events.filter((e) => e.t === 'out').length, 0);
	}
});

test('on the Watch scene only a choice in a battle room is ever written: no chat, no search, no forfeit', () => {
	const { w, port, attach } = page(DEMO, 'simple watch');
	attach();
	const ws = new w.WebSocket('ws://192.0.2.7:9721/showdown/websocket');
	for (const text of ['|/search gen3ou', '|/challenge someone, gen3ou', 'battle-gen3ou-1|/forfeit', 'battle-gen3ou-1|hello', 'lobby|/choose move tackle', 'battle-gen3ou-1|/timer on',
		'battle-gen3ou-1|/choose move tackle\n|/pm x, hi', 'battle-gen3ou-1|/choose default', '|/trn Name,0,']) port.onmessage({ data: { t: 'send', c: 1, text } });
	assert.deepEqual(ws.sent, []);
	for (const text of [CHOICE, 'battle-gen3ou-1|/choose switch Mr. Mime|12', 'battle-gen3ou-1|/choose move hiddenpowerice']) port.onmessage({ data: { t: 'send', c: 1, text } });
	assert.equal(ws.sent.length, 3);
	// and the scene ending ends it at once
	w.document.documentElement.dataset.gen3aiMode = 'simple';
	port.onmessage({ data: { t: 'send', c: 1, text: CHOICE } });
	assert.equal(ws.sent.length, 3);
});

test('the demo page from before the add-on was told the scene: its saved game says Watch, and only that plays', () => {
	const { w, port, attach } = page(DEMO, 'simple', '{"me":"Our Network 3","room":"battle-gen3ou-1","scene":"watch"}');
	attach();
	const ws = new w.WebSocket('ws://192.0.2.7:9721/showdown/websocket');
	port.onmessage({ data: { t: 'send', c: 1, text: CHOICE } });
	assert.deepEqual(ws.sent, [CHOICE]);
	w.sessionStorage.gd = 'null';                      // "End this game"
	port.onmessage({ data: { t: 'send', c: 1, text: CHOICE } });
	assert.equal(ws.sent.length, 1);
});

// The marks under Showdown's buttons (`press.js`) read at the click which request is open: the hook writes it on the page
// before the client itself has the message, so that a click as the turn changes can never play for the new turn.
test('the number of each battle\'s open request is on the page the moment the message is here, and an unreadable one is no number', () => {
	const { w } = page();
	const root = w.document.documentElement;
	const written = [];
	root.setAttribute = (k, v) => { assert.equal(k, 'data-gen3ai-rq'); root[k] = v; written.push(v); };
	const ws = new w.WebSocket('wss://sim3.psim.us/showdown/websocket');
	const at = [];
	ws.addEventListener('message', () => at.push(root['data-gen3ai-rq']));            // (the client's own listener comes after the hook's)
	ws.fire('message', '>battle-gen3ou-1\n|request|{"rqid":4,"active":[]}');
	ws.fire('message', '>battle-gen3ou-2\n|request|{"rqid":2}');
	ws.fire('message', '>battle-gen3ou-1\n|\n|turn|3');                                // no request in it: nothing changes
	ws.fire('message', '>battle-gen3ou-1\n|request|{"rqid":6}');
	assert.deepEqual(at, ['battle-gen3ou-1=4', 'battle-gen3ou-1=4 battle-gen3ou-2=2', 'battle-gen3ou-1=4 battle-gen3ou-2=2', 'battle-gen3ou-2=2 battle-gen3ou-1=6']);
	for (const bad of ['', '{"wait":true}', '{"rqid":"7"}', '{broken']) {
		ws.fire('message', `>battle-gen3ou-1\n|request|${bad}`);
		assert.match(root['data-gen3ai-rq'], /battle-gen3ou-1=x$/, bad);
	}
	for (let i = 10; i < 20; i++) ws.fire('message', `>battle-gen3ou-${i}\n|request|{"rqid":1}`);
	assert.equal(root['data-gen3ai-rq'].split(' ').length, 6, 'only the latest few battles are kept');
});
