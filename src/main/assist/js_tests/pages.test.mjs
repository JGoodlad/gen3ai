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
function fakeChrome({ dead = 0, id = 'the-add-on' } = {}) {
	const c = { ports: [], unchecked: [], due: [] };
	let error = null;
	let looked = false;
	c.runtime = {
		id, getManifest: () => ({ version: VERSION }), sendMessage: async () => ({ ok: true }),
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
function contentPage(opts = {}, where = { origin: 'https://play.pokemonshowdown.com', port: '' }, mode = undefined) {
	const c = fakeChrome(opts);
	const t = clock();
	const page = { c, t, every: [], panel: null, view: null, drawn: 0, now: 1_000_000, heardOn: {},
		document: { visibilityState: 'visible', addEventListener: (type, f) => (page.heardOn[type] ??= []).push(f), documentElement: { dataset: mode === undefined ? {} : { gen3aiMode: mode } } } };
	/** The tab goes to the back or comes to the front, as the page hears it. */
	page.visible = (on) => {
		page.document.visibilityState = on ? 'visible' : 'hidden';
		for (const f of page.heardOn.visibilitychange || []) f();
	};
	const hook = { said: [], postMessage(m) { hook.said.push(m); } };
	// (the page's own world: `hook.js` takes the first channel by its tag, `picture.js` the second by its own)
	const picture = { said: [], postMessage(m) { picture.said.push(m); } };
	const channels = [hook, picture];
	const posted = [];
	class Gen3Panel {
		constructor(on, version, opts) {
			Object.assign(this, { on, version, opts, min: false, host: { style: {} }, drawn: [], views: new Map(), isHome: false, checks: [], asked: null, gone: null, lasts: [] });
			page.panel = this;
		}
		current() { return page.view; }
		view(v) { this.drawn.push(v); }
		auto() {}
		fatal(text) { this.gone = text; }
		// (the home panel, `js_tests/panel.test.mjs` has the real one: here, what it is told, and that it says when it becomes the home panel)
		start() { this.started = true; }
		becomeHome(on = true) {
			const first = on && !this.isHome;
			this.isHome = on;
			if (first) this.on.home();
		}
		asking(at) { this.asked = at; }
		health(d) { this.checks.push(d); }
		lastGame(last, note) { this.lasts.push([last, note]); }
		// (the look-back, `js_tests/lookback.test.mjs` has the real one: here, what it is told)
		look(m) { (this.looks ??= []).push(m); }
		noted(m) { (this.notes ??= []).push(m); }
		pictureAt(m) { (this.pictures ??= []).push(['at', m]); }
		pictureMoved(m) { (this.pictures ??= []).push(['moved', m]); }
	}
	// (`press.js` is loaded just before it: here a stand-in that keeps what it was given, `js_tests/press.test.mjs` has the real one)
	const Gen3Press = { ForfeitOption: class {
		constructor(o) { page.forfeit = o; }
		start() { page.forfeitStarted = true; }
	}, ChoiceMarks: class {
		constructor(o) { page.marks = o; }
		click(ev, m) { (page.markClicks ??= []).push([ev, m]); return 'pressed'; }
	} };
	// (`buttons.js` likewise: `js_tests/buttons.test.mjs` and `e2e/buttons.mjs` have the real one)
	Object.assign(page, { heard: [], onButtons: null, outline: false });
	class Gen3Buttons {
		constructor(o) { page.buttonsGiven = o; }
		setRing(on) { (page.ringSet ??= []).push(on); }
		setMarks(on) { (page.marksSet ??= []).push(on); }
		current(...a) { return ['the button for', ...a]; }
		say(...a) { (page.saidBeside ??= []).push(a); }
		start() { page.buttonsStarted = true; }
		sawIn(text) { page.heard.push(text); }
		show(views) { page.onButtons = [...views]; }
		shown(room) { return page.outline && { ...page.outline, room }; }
		lay() { page.laid = (page.laid || 0) + 1; }
	}
	// (`split.js` likewise: `js_tests/split.test.mjs` and the bench's split scene have the real one)
	class Gen3Split {
		constructor(o) { page.splitGiven = o; page.split = this; this.scale = 1.3; }
		start() { page.splitStarted = !page.buttonsStarted; }        // (before the buttons: its stylesheet is in place first)
		setOn(on) { (page.splitSet ??= []).push(on); }
	}
	vm.runInNewContext(read('content.js'), { chrome: c, Gen3Panel, Gen3Press, Gen3Buttons, Gen3Split, document: page.document, location: where, sessionStorage: { getItem: () => null }, MutationObserver: class { observe() {} },
		MessageChannel: class { constructor() { Object.assign(this, { port1: channels.shift(), port2: { of: posted.length } }); } }, postMessage: (tag, origin, ports) => posted.push([tag, origin, ports.length]),
		crypto: { getRandomValues: (a) => a.fill(++page.drawn) },
		setTimeout: t.setTimeout, setInterval: (f) => page.every.push(f), Date: { now: () => page.now }, console });
	Object.assign(page, { hook, picture, posted });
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

// Our pick on Showdown's own buttons (`buttons.js` draws; this is what it is given and what is said of it): every
// message the page passes on from the server (it reads the open request's number from them), the very views the panel
// holds, and, with what the panel shows, what is on the buttons right now: nothing when the tab is not in front.
test('the buttons are given each message from the server and the panel\'s views, and what is on them is said with the screen', async () => {
	const page = contentPage();
	await settle(page.c, page.t);
	assert.equal(page.buttonsStarted, true);
	page.hook.onmessage({ data: { t: 'in', c: 1, text: '>battle-gen3ou-1\n|request|{"rqid":4}' } });
	page.hook.onmessage({ data: { t: 'out', c: 1, text: 'battle-gen3ou-1|/choose move 1|4' } });
	assert.deepEqual(page.heard, ['>battle-gen3ou-1\n|request|{"rqid":4}']);
	const v = { room: 'battle-gen3ou-1', id: 'battle-gen3ou-1#3', status: 'ready', simple: false, hidden: false, guessFirst: false, pick: [{ token: 'move surf' }] };
	page.panel.views.set(v.room, v);
	page.view = v;
	page.c.ports[0].hear({ t: 'view', view: { ...v, onButtons: false } });
	page.c.ports[0].hear({ t: 'view', view: v });
	assert.deepEqual(page.onButtons, [v]);
	// the setting comes with every view (the room between Showdown's buttons follows it, between turns), and the page's own
	// storage is handed over so that it is known at the next load
	assert.deepEqual(page.ringSet, [false, undefined]);
	assert.ok('store' in page.buttonsGiven);
	const [tellSeen] = page.every;
	const outlines = () => page.c.ports[0].said.filter((m) => m.t === 'seen').map((m) => m.outline);
	page.outline = { pick: 'move surf', dashed: false, ranks: [['move surf', 1, false]] };
	tellSeen();
	page.document.visibilityState = 'hidden';
	tellSeen();
	assert.deepEqual(outlines(), [false, { pick: 'move surf', dashed: false, ranks: [['move surf', 1, false]], room: v.room }, false]);
});

// Your own ratio between the battle and its log (`split.js`): started from the page's load, before the buttons; the
// setting comes from the core on every connection and whenever it is changed; the buttons are judged at its scale;
// when the scale changes, the panel and the marks on the buttons are laid anew.
test('the split is started first, told the setting by the core, and the buttons and the panel follow its scale', async () => {
	const page = contentPage();
	await settle(page.c, page.t);
	assert.equal(page.splitStarted, true);
	assert.ok('store' in page.splitGiven);
	assert.equal(page.buttonsGiven.scale(), 1.3);
	page.c.ports[0].hear({ t: 'split', on: false });
	page.c.ports[0].hear({ t: 'split', on: true });
	assert.deepEqual(page.splitSet, [false, true]);
	let drawn = 0;
	page.panel.draw = () => drawn++;
	page.splitGiven.onChange();
	assert.equal(drawn, 0, 'no battle: the panel is not drawn anew');
	page.panel.views.set('battle-gen3ou-1', { room: 'battle-gen3ou-1' });
	page.splitGiven.onChange();
	assert.equal(drawn, 1);
	assert.equal(page.laid, 2);
});

// The marks under Showdown's buttons: the page only connects the parts. `buttons.js` draws and hands a click on;
// `press.js` decides and presses (given the buttons' own answer to "which button is that, now"); the core is told the
// mark to save. The setting comes with every view.
test('a click on a mark goes to the one file that presses, which asks the buttons for the button and tells the core the mark', async () => {
	const page = contentPage();
	await settle(page.c, page.t);
	const ev = { isTrusted: true };
	const m = { room: 'battle-gen3ou-1', id: 'battle-gen3ou-1#3', rqid: 4, kind: 'move', slot: 2, token: 'move surf', mark: 'sure', under: { left: 1, top: 2 } };
	assert.equal(page.buttonsGiven.onMark(ev, m), 'pressed');
	assert.deepEqual(page.markClicks, [[ev, m]]);
	assert.deepEqual(page.marks.current('battle-gen3ou-1', 4, 'move', 2, m.under), ['the button for', 'battle-gen3ou-1', 4, 'move', 2, m.under]);
	page.marks.save({ room: m.room, id: m.id, rqid: 4, token: 'move surf', mark: 'sure' });
	const said = page.c.ports[0].said.filter((x) => x.t === 'mark');
	assert.deepEqual(said.map(({ at, ...x }) => x), [{ t: 'mark', room: m.room, id: m.id, rqid: 4, token: 'move surf', mark: 'sure' }]);
	page.marks.say('battle-gen3ou-1', 'words');
	assert.deepEqual(page.saidBeside, [['battle-gen3ou-1', 'words']]);
	page.c.ports[0].hear({ t: 'view', view: { room: m.room, status: 'reading', marks: false } });
	assert.deepEqual(page.marksSet, [false]);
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

// The demo's Watch scene is the add-on's own game, never the owner's: it must not be saved. The page says which scene it
// is in WITH each event it passes on, so a battle's very first message already carries it (1.2.3 left a saved file of a
// Watch game: it was only dropped once Autoplay sent a move).
test('every event the page passes on says whether the demo page is in its Watch scene at that moment', async () => {
	const DEMO = { origin: 'http://192.0.2.7:9722', port: '9722' };
	for (const [where, mode, want] of [[DEMO, 'simple watch', true], [DEMO, 'simple', false], [DEMO, 'simple guess', false], [undefined, 'simple watch', false]]) {
		const page = where ? contentPage({}, where, mode) : contentPage({}, undefined, mode);
		await settle(page.c, page.t);
		page.hook.onmessage({ data: { t: 'in', c: 1, text: '>battle-gen3ou-1\n|init|battle' } });
		const ev = page.c.ports[0].said.filter((m) => m.t === 'ev');
		assert.deepEqual(ev.map((m) => m.watch), [want], `${where?.origin} ${mode}`);
	}
});

// THE HOME PANEL (`panel.js` draws it, `checks.js` in the core checks): what the page asks, and when.
test('the home panel\'s checks are asked when it opens, when the tab comes back to the front and about once a minute: never while hidden, never beside a battle', async () => {
	const page = contentPage();
	await settle(page.c, page.t);
	assert.equal(page.panel.started, true);
	assert.deepEqual({ ...page.panel.opts }, { home: true });
	const port = page.c.ports[0];
	const asks = () => port.said.filter((m) => m.t === 'health');
	const [, everySecond] = page.every;
	assert.equal(asks().length, 0, 'a battle panel, or nothing yet: nothing is asked');
	// 1. the panel becomes the home panel
	page.panel.becomeHome();
	assert.deepEqual(asks().map((m) => ({ ...m })), [{ t: 'health', n: 1 }], 'one word, and nothing about the page');
	assert.equal(page.panel.asked, page.now);
	// 3. about once a minute while it is in front
	for (page.now += 1000; page.now < 1_000_000 + 60_000; page.now += 1000) everySecond();
	assert.equal(asks().length, 1);
	everySecond();
	assert.equal(asks().length, 2);
	// never while the tab is hidden, however long
	page.visible(false);
	for (let i = 0; i < 600; i++) {
		page.now += 1000;
		everySecond();
	}
	assert.equal(asks().length, 2);
	// 2. the tab comes back to the front: at once
	page.visible(true);
	assert.equal(asks().length, 3);
	assert.equal(page.panel.asked, page.now);
	// a battle takes the panel: nothing is asked beside it; back on the home screen it asks at once
	page.panel.becomeHome(false);
	for (let i = 0; i < 200; i++) {
		page.now += 1000;
		everySecond();
	}
	page.visible(true);
	assert.equal(asks().length, 3);
	page.panel.becomeHome();
	assert.equal(asks().length, 4);
	// the settings were saved (a corrected token): the core says so, and the page asks again without a reload
	port.hear({ t: 'recheck' });
	assert.equal(asks().length, 5);
});

test('the same page shows a failure and then "Ready": each answer of the core reaches the panel, and the last game\'s mark goes by the game\'s id', async () => {
	await import('../extension/health.js');
	const H = globalThis.Gen3Health;
	const page = contentPage();
	await settle(page.c, page.t);
	const port = page.c.ports[0];
	page.panel.becomeHome();
	const answer = (box) => ({ v: 1, at: page.now, version: VERSION, mode: 'box', box: { url: 'http://192.168.1.50:9371', why: null, at: page.now, ...box }, model: { name: 'M', best: true, stored: null, fetching: null },
		save: { state: 'off', base: null, tried: [], why: null, at: page.now, pieces: 0, bytes: 0, paused: false, failed: null, stuck: 0, waits: null }, halt: null, last: null });
	const line = () => H.line(page.panel.checks.at(-1), page.now, { version: page.panel.version, asked: page.panel.asked });
	port.hear({ t: 'health', n: 1, health: answer({ state: 'token' }) });
	assert.deepEqual([line().tone, line().line], ['bad', 'The box at http://192.168.1.50:9371 refused the token: copy the token again into the add-on\'s settings.']);
	page.now += 5000;
	port.hear({ t: 'recheck' });
	port.hear({ t: 'health', n: 2, health: answer({ state: 'ok' }) });
	assert.deepEqual([line().tone, line().line, page.c.ports.length], ['ok', 'Ready', 1], 'the same page, the same port: nothing was reloaded');
	// the last game's mark
	page.panel.on.lastMark('0123456789abcdef0123', true);
	assert.deepEqual({ ...port.said.at(-1) }, { t: 'lastmark', game: '0123456789abcdef0123', set: true });
	port.hear({ t: 'last', last: { game: '0123456789abcdef0123', mark: true }, note: null });
	assert.deepEqual(page.panel.lasts, [[{ game: '0123456789abcdef0123', mark: true }, null]]);
});

test('a page whose add-on was updated under it says so without the core, and asks nothing; the demo\'s page has the home panel too', async () => {
	const page = contentPage({ id: null });        // (`chrome.runtime.id` is gone once the add-on was reloaded or removed)
	await settle(page.c, page.t);
	assert.equal(page.panel.gone, 'The add-on was updated. Reload this page to use it.');
	page.panel.becomeHome();
	assert.equal(page.c.ports.length, 0, 'nothing is connected, so nothing is asked');
	// (until 1.3.2 the demo's page had none, and a finished game stayed on screen there after its battle was closed)
	const demo = contentPage({}, { origin: 'http://192.0.2.7:9722', port: '9722' }, 'simple');
	assert.deepEqual({ ...demo.panel.opts }, { home: true });
});

// THE LOOK-BACK (`panel.js` draws it, `lookback.js` words it): what the page's script passes on for it, and to whom.
test('the look-back: the core is asked for the game and told a note; Showdown\'s picture is told four things and nothing else; nothing goes to the buttons', async () => {
	const page = contentPage();
	await settle(page.c, page.t);
	const port = page.c.ports[0];
	// two channels into the page's own world, each handed over by its own tag: the hook's, and the picture's
	assert.deepEqual(page.posted, [['gen3ai-hook', 'https://play.pokemonshowdown.com', 1], ['gen3ai-picture', 'https://play.pokemonshowdown.com', 1]]);
	const { on } = page.panel;
	// opening: one question to the core, by the game's id or the battle's room
	on.look({ n: 3, game: '0123456789abcdef0123', room: undefined, more: 'not passed on' });
	on.note({ n: 4, game: '0123456789abcdef0123', rqid: 4, turn: 2, text: 'as typed ', why: 'reason', asked: undefined, more: 'not passed on' });
	assert.deepEqual(port.said.filter((m) => ['look', 'note'].includes(m.t)).map((m) => JSON.parse(JSON.stringify(m))),
		[{ t: 'look', n: 3, game: '0123456789abcdef0123' }, { t: 'note', n: 4, game: '0123456789abcdef0123', rqid: 4, turn: 2, text: 'as typed ', why: 'reason' }]);
	// the core's answers reach the panel
	port.hear({ t: 'look', n: 3, game: '0123456789abcdef0123', copy: { v: 1 }, room: 'battle-gen3ou-1' });
	port.hear({ t: 'noted', n: 4, ok: true, why: null });
	assert.deepEqual([page.panel.looks.length, page.panel.looks[0].room, page.panel.notes[0].ok], [1, 'battle-gen3ou-1', true]);
	// Showdown's picture: where, go to the start of a turn, watch, stop watching; anything else is not said at all
	for (const m of [{ t: 'where', n: 5, room: 'battle-gen3ou-1' }, { t: 'goto', n: 6, room: 'battle-gen3ou-1', turn: 9, more: 'not passed on' }, { t: 'watch', room: 'battle-gen3ou-1' }, { t: 'unwatch', room: 'battle-gen3ou-1' },
		{ t: 'send', room: 'battle-gen3ou-1', text: 'battle-gen3ou-1|/choose move 1' }, { t: 'play', room: 'battle-gen3ou-1' }, { t: 'click', room: 'battle-gen3ou-1' }]) on.picture(m);
	assert.deepEqual(page.picture.said.map((m) => JSON.parse(JSON.stringify(m))), [{ t: 'where', n: 5, room: 'battle-gen3ou-1' }, { t: 'goto', n: 6, room: 'battle-gen3ou-1', turn: 9 }, { t: 'watch', room: 'battle-gen3ou-1' },
		{ t: 'unwatch', room: 'battle-gen3ou-1' }]);
	// what the picture answers goes to the panel, which says it in words
	page.picture.onmessage({ data: { t: 'at', n: 6, room: 'battle-gen3ou-1', ok: true, turn: 9, paused: true } });
	page.picture.onmessage({ data: { t: 'moved', room: 'battle-gen3ou-1', ok: true, turn: 7, atStart: true } });
	page.picture.onmessage({ data: { t: 'something else' } });
	assert.deepEqual(page.panel.pictures.map(([what, m]) => [what, m.turn]), [['at', 9], ['moved', 7]]);
	// NOTHING OF THE LOOK-BACK REACHES THE BUTTONS LAYER: it is drawn only from a battle's own view, when the core sends one
	assert.equal(page.onButtons, null);
	assert.equal(page.ringSet, undefined);
	// and nothing was written to the hook (the one way to a socket), nor any event made up for the core
	assert.deepEqual([page.hook.said.length, port.said.filter((m) => m.t === 'ev').length], [0, 0]);
});
