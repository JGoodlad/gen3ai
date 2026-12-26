// The two scripts that talk to the add-on's core from a page (`content.js` beside a battle, `options.js` on the settings
// page), each run on a stand-in for its page and for `chrome`: what they hand over, and what they do when the core is
// not listening yet.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import '../extension/rules.js';

const read = (f) => fs.readFileSync(new URL(`../extension/${f}`, import.meta.url), 'utf8');
const VERSION = JSON.parse(read('manifest.json')).version;
const NOBODY = 'Could not establish connection. Receiving end does not exist.';
const event = () => {
	const fs_ = [];
	return { fs: fs_, addListener: (f) => fs_.push(f) };
};

/**
 * `chrome.runtime` as a page sees it. The first `dead` connections find nobody listening: as in Chrome, the port
 * disconnects at once and `lastError` is set while its listeners run; a listener that does not read it leaves it
 * "unchecked", which is what Chrome reports on the add-on's Errors button. Every later connection is answered `up`.
 */
function fakeChrome({ dead = 0 } = {}) {
	const c = { ports: [], unchecked: [], due: [] };
	let error = null;
	let looked = false;
	c.runtime = {
		id: 'the-add-on', getManifest: () => ({ version: VERSION }), sendMessage: async () => ({ ok: true }),
		get lastError() {
			looked = true;
			return error ?? undefined;
		},
		connect({ name }) {
			const port = { name, said: [], onMessage: event(), onDisconnect: event(), postMessage: (m) => port.said.push(m), disconnect() {} };
			port.hear = (m) => port.onMessage.fs.forEach((f) => f(m));
			const n = c.ports.push(port);
			c.due.push(n > dead ? () => port.hear({ t: 'up' }) : () => {
				error = { message: NOBODY };
				looked = false;
				port.onDisconnect.fs.forEach((f) => f(port));
				if (!looked) c.unchecked.push(error.message);
				error = null;
			});
			return port;
		},
	};
	return c;
}

/** The page's clock, by hand: `run(ms)` fires what is due within `ms` (a retry), never the long waits (a watchdog). */
function clock() {
	const waiting = [];
	return { setTimeout: (f, ms) => waiting.push({ f, ms }), run(ms) {
		for (const x of waiting.splice(0)) {
			if (x.ms <= ms) x.f();
			else waiting.push(x);
		}
	} };
}
const breath = () => new Promise((r) => setImmediate(r));
/** Let the script get as far as it can: its promises, what Chrome owes its ports, its short timers. */
async function settle(c, t, rounds = 6) {
	for (let i = 0; i < rounds; i++) {
		await breath();
		for (const f of c.due.splice(0)) f();
		t.run(1000);
	}
}

/** `content.js` on a Showdown page: -> {c: the fake chrome, panel: the panel it made, every: its repeating jobs}. */
function contentPage(opts = {}) {
	const c = fakeChrome(opts);
	const t = clock();
	const page = { c, t, every: [], panel: null, view: null, drawn: 0, document: { visibilityState: 'visible', addEventListener() {}, documentElement: { dataset: {} } } };
	const hook = { postMessage() {} };
	class Gen3Panel {
		constructor(on, version) {
			Object.assign(this, { on, version, min: false, host: { style: {} }, drawn: [], views: new Map() });
			page.panel = this;
		}
		current() { return page.view; }
		view(v) { this.drawn.push(v); }
		auto() {}
		fatal() {}
	}
	// (`press.js` is loaded just before it: here a stand-in that keeps what it was given, `js_tests/press.test.mjs` has the real one)
	const Gen3Press = { ForfeitOption: class {
		constructor(o) { page.forfeit = o; }
		start() { page.forfeitStarted = true; }
	} };
	vm.runInNewContext(read('content.js'), { chrome: c, Gen3Panel, Gen3Press, document: page.document, location: { origin: 'https://play.pokemonshowdown.com', port: '' },
		MessageChannel: class { constructor() { Object.assign(this, { port1: hook, port2: {} }); } }, postMessage() {}, crypto: { getRandomValues: (a) => a.fill(++page.drawn) },
		setTimeout: t.setTimeout, setInterval: (f) => page.every.push(f), console });
	page.hook = hook;
	return page;
}

/** A stand-in for an element of the settings page: what was put in it, and what listens to it. */
class El {
	constructor(tag) { Object.assign(this, { tag, kids: [], on: {} }); }
	append(...kids) { this.kids.push(...kids); }
	replaceChildren(...kids) { this.kids = kids; }
	addEventListener(type, f) { this.on[type] = f; }
	set textContent(t) { this.kids = [t]; }
	get textContent() { return this.kids.map((k) => (typeof k === 'string' ? k : k.textContent)).join(''); }
}

/** `options.js` on the settings page: -> {c, t, $: its elements by id}. */
function optionsPage(opts = {}) {
	const c = fakeChrome(opts);
	const t = clock();
	const els = new Map();
	const $ = (id) => els.get(id) ?? els.set(id, new El('div')).get(id);
	const ctx = { chrome: c, document: { getElementById: $, createElement: (tag) => new El(tag) }, setTimeout: t.setTimeout, confirm: () => true, console };
	ctx.globalThis = ctx;
	for (const f of ['rules.js', 'options.js']) vm.runInNewContext(read(f), ctx);
	return { c, t, $ };
}
const STATE = { t: 'state', cfg: { url: '', token: '', autoDelay: 1 }, box: { hello: null, error: 'Not connected yet', at: 0 }, catalogue: null, tally: { turns: 0 }, backend: 'box',
	browser: false, kept: {}, fetching: null, halt: null, saving: null };

test('the settings page shows the notice about Showdown\'s rules again, the same text, with when it was accepted', async () => {
	const { c, t, $ } = optionsPage();
	const R = globalThis.Gen3Rules;
	const words = (parts) => parts.map((x) => (typeof x === 'string' ? x : x.q ? `\u201c${x.q}\u201d` : x.a)).join('');
	assert.equal($('rules').textContent, [R.text.title, ...R.text.paragraphs.map(words)].join(''), 'there from the first moment: it does not wait for the core');
	assert.ok(!$('rules').textContent.includes(R.button), 'read-only: nothing to press');
	await settle(c, t);
	const says = (cfg) => {
		c.ports.at(-1).hear({ ...STATE, cfg: { ...STATE.cfg, ...cfg } });
		return $('rulesWhen').textContent;
	};
	assert.match(says({}), /^Not read yet/);
	assert.match(says(R.accept(new Date('2026-12-25T10:00:00Z'))), /^You pressed "I have read this" on .*2026.*\.$/);
	assert.match(says({ rulesSeen: true }), /^You pressed "I have read this" in an earlier version of the add-on, which did not keep the date\.$/);
	assert.match(says({ rulesAccepted: R.number + 1, rulesAcceptedAt: '2026-12-25T10:00:00Z' }), /^This text has changed since you read it/);
	const html = read('options.html');
	assert.ok(html.indexOf('<script src="rules.js">') > 0 && html.indexOf('<script src="rules.js">') < html.indexOf('src="options.js"'), 'the text is loaded before the page\'s script');
});

// Chrome's Errors button on the settings page: "Unchecked runtime.lastError: Could not establish connection. Receiving end does not exist."
test('a page that connects before the core listens reads the error, says nothing, and tries again until it is answered', async () => {
	for (const dead of [1, 3]) {
		const options = optionsPage({ dead });
		options.$('check').on.click();                 // pressed before the core is up: it waits
		await settle(options.c, options.t, 16);
		assert.deepEqual(options.c.unchecked, [], 'options.js left runtime.lastError unread');
		assert.equal(options.c.ports.length, dead + 1, 'one more try after each port that found nobody');
		assert.deepEqual(options.c.ports.map((p) => [p.name, p.said.map((m) => m.t)]), [...Array(dead).fill(['options', []]), ['options', ['check']]]);

		const page = contentPage({ dead });
		page.hook.onmessage({ data: { t: 'conn', c: 1, host: 'sim3.psim.us' } });
		await settle(page.c, page.t, 16);
		assert.deepEqual(page.c.unchecked, [], 'content.js left runtime.lastError unread');
		assert.equal(page.c.ports.length, dead + 1);
		assert.deepEqual(page.c.ports.map((p) => p.said.map((m) => m.t)), [...Array(dead).fill([]), ['ev']], 'what the page said meanwhile reaches the core that answered');
	}
	// (the stand-in itself: a listener that does not read the error is what Chrome reports)
	const c = fakeChrome({ dead: 1 });
	c.runtime.connect({ name: 'x' }).onDisconnect.addListener(() => {});
	c.due.splice(0).forEach((f) => f());
	assert.deepEqual(c.unchecked, [NOBODY]);
});

test('the page says whether its tab is in front each time it says whether our pick can be seen', async () => {
	const page = contentPage();
	await settle(page.c, page.t);
	page.view = { room: 'battle-gen3ou-1', id: 'battle-gen3ou-1#3', status: 'ready', simple: false, hidden: false, guessFirst: false, pick: [{ token: 'move surf' }] };
	const [tellSeen] = page.every;
	const seen = () => page.c.ports[0].said.filter((m) => m.t === 'seen').map((m) => [m.pick, m.panel, m.tab]);
	tellSeen();
	page.document.visibilityState = 'hidden';
	tellSeen();
	tellSeen();
	page.panel.min = true;
	tellSeen();
	assert.deepEqual(seen(), [[true, 'full', 'visible'], [false, 'full', 'hidden'], [false, 'minimised', 'hidden']]);
});

test('the panel is handed the add-on\'s version from the manifest, never a typed one', async () => {
	const page = contentPage();
	assert.equal(page.panel.version, VERSION);
	for (const f of ['content.js', 'panel.js', 'core.js']) assert.ok(!read(f).includes(VERSION), `${f} spells the version out`);
});

// "Forfeit, mark inconclusive" (`press.js` presses; this is what it is given): the battles the person is playing on this
// page, and a store that answers true only when the core says the mark is stored.
test('the forfeit option is told the battles being played here, and that a mark is stored only when the core says so', async () => {
	const page = contentPage();
	await settle(page.c, page.t);
	assert.equal(page.forfeitStarted, true);
	page.panel.views.set('battle-gen3ou-1', { room: 'battle-gen3ou-1', mine: true });
	page.panel.views.set('battle-gen3ou-2', { room: 'battle-gen3ou-2', mine: false });      // watched, or over
	assert.deepEqual([...page.forfeit.rooms()], ['battle-gen3ou-1']);
	const port = page.c.ports[0];
	const asked = () => port.said.filter((m) => m.t === 'leave');
	// stored: the core answers with the same nonce
	let answer = page.forfeit.store('battle-gen3ou-1');
	assert.deepEqual([asked().length, asked()[0].room], [1, 'battle-gen3ou-1']);
	port.hear({ t: 'left', room: 'battle-gen3ou-1', nonce: asked()[0].nonce, ok: true });
	assert.equal(await answer, true);
	// the core says it could not be stored
	answer = page.forfeit.store('battle-gen3ou-1');
	port.hear({ t: 'left', room: 'battle-gen3ou-1', nonce: asked()[1].nonce, ok: false });
	assert.equal(await answer, false);
	// an answer for another question is nobody's; no answer in time is "not stored"
	answer = page.forfeit.store('battle-gen3ou-1');
	port.hear({ t: 'left', room: 'battle-gen3ou-1', nonce: 'someone-else', ok: true });
	page.t.run(2000);
	assert.equal(await answer, false);
});
