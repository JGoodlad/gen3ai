// The home panel's checks (`extension/checks.js`: what the core asks, as plain data) and their words
// (`extension/health.js`: data and the clock in, one line and its items out), on a stand-in for the box.
import assert from 'node:assert/strict';
import test from 'node:test';
import '../extension/health.js';
import { probeSave, runChecks, SAVE_PROBE, SAVE_PROBE_SAYS } from '../extension/checks.js';

const H = globalThis.Gen3Health;
const BOX = 'http://192.168.1.50:9371';
const SAVE = 'http://192.168.1.50:9372';
const MODEL = { name: 'X74 round 4', sha256: 'a'.repeat(64), best: true };

/**
 * A box and an add-on to check, all of it changeable between two checks: `w.hello` what `/v1/hello` answers, `w.routes`
 * what each address answers a POST to `/v1/save` with (a code of the box's; absent: nobody listens), and what the core
 * holds. `w.check()` runs every check as the core does; `w.posts` is everything that was sent.
 */
function world(over = {}) {
	const w = { now: 1_000_000, cfg: { url: BOX, token: 't'.repeat(40), saveGames: true }, mode: 'box', hello: { ok: true, code: null, message: null }, hellos: 0,
		routes: { [SAVE]: 'shape', [BOX]: 'shape' }, bases: [SAVE, BOX], model: MODEL, kept: {}, fetching: null, saving: { pieces: 0, pending: 0, cap: 64 << 20, box: null, failed: null, stuck: 0 },
		halt: null, last: null, posts: [], flushed: 0, ...over };
	w.check = () => runChecks({ version: '1.3.1', cfg: w.cfg, mode: w.mode, now: () => w.now, bases: () => w.bases, model: async () => w.model, kept: () => w.kept, fetching: () => w.fetching,
		saving: async () => w.saving, halt: () => w.halt, last: async () => w.last,
		hello: async () => {
			w.hellos++;
			return w.hello;
		},
		flush: async () => {
			w.flushed++;
			w.onFlush?.();
		},
		post: async (base, path, body) => {
			w.posts.push([base, path, body]);
			const code = w.routes[base];
			return code === 'yes' ? { ok: true } : code ? { ok: false, code, message: `the box said ${code}` } : { ok: false, code: 'network', message: `the box at ${base} did not answer (Failed to fetch)` };
		} });
	/** The one line a page loaded with this add-on shows right after a check. */
	w.say = async (page = {}) => H.line(await w.check(), w.now, { version: '1.3.1', asked: w.now, ...page });
	return w;
}
const tones = (m) => Object.fromEntries(m.items.map((it) => [it.key, it.tone]));
const text = (m, key) => m.items.find((it) => it.key === key).text;

test('everything good is "Ready": every item a tick with its age, and the save route was asked with a body that is no piece', async () => {
	const w = world();
	const m = await w.say();
	assert.deepEqual([m.tone, m.line, m.short, m.age], ['ok', 'Ready', 'Ready', 'just now']);
	assert.deepEqual(tones(m), { page: 'ok', box: 'ok', model: 'ok', save: 'ok', halt: 'ok' });
	assert.ok(m.items.every((it) => it.age === 'just now'), 'every green says how old it is');
	assert.deepEqual(m.items.map((it) => it.text), ['Add-on 1.3.1, and this page was loaded with it', `The box at ${BOX} answers and accepts the token`,
		'Advice comes from X74 round 4 (best available), on the box', `Saving: the box accepts games (${SAVE}), and nothing waits in this browser`, 'Advice is not stopped']);
	// one hello; one POST to the first place a piece is sent to, and it answered: nothing else was sent anywhere
	assert.equal(w.hellos, 1);
	assert.deepEqual(w.posts, [[SAVE, '/v1/save', SAVE_PROBE]]);
	assert.ok(!('game' in SAVE_PROBE) && !('body' in SAVE_PROBE) && !('sha256' in SAVE_PROBE), 'the probe cannot be a piece');
	assert.deepEqual(SAVE_PROBE_SAYS, ['shape', 'version']);
	assert.equal(w.flushed, 0, 'nothing waits, so nothing is offered');
});

test('the box does not answer: its own line, with the address', async () => {
	const m = await world({ hello: { ok: false, code: 'network', message: `the box at ${BOX} did not answer (timeout)` }, routes: {} }).say();
	assert.deepEqual([m.tone, m.line], ['bad', `The box at ${BOX} does not answer: check that it is on and its service is running.`]);
	assert.deepEqual([tones(m).box, tones(m).model, tones(m).save], ['bad', 'off', 'warn'], 'the model is named, but not as checked');
});

test('the box refused the token: its own line', async () => {
	const m = await world({ hello: { ok: false, code: 'token', message: 'wrong or missing token' }, routes: { [SAVE]: 'token', [BOX]: 'token' } }).say();
	assert.deepEqual([m.tone, m.line], ['bad', `The box at ${BOX} refused the token: copy the token again into the add-on's settings.`]);
	assert.equal(text(m, 'save'), `The box refused the token for saving (${SAVE}): games will wait in this browser`);
});

test('no box address yet, and a box that answers with an error of its own', async () => {
	let m = await world({ cfg: { url: '', token: '', saveGames: true } }).say();
	assert.deepEqual([m.tone, m.line, tones(m).save], ['bad', 'No box address or token yet: open the add-on\'s settings.', 'off']);
	m = await world({ hello: { ok: false, code: 'host', message: 'address this box by its IP address or its own name' } }).say();
	assert.deepEqual([m.tone, m.line], ['bad', `The box at ${BOX} answered with an error: address this box by its IP address or its own name.`]);
});

test('saving alone is amber: advice works, and the line says how many turns wait in this browser', async () => {
	// nobody listens on the save port, and the main service has no save route (an older build's answer)
	const w = world({ routes: { [BOX]: 'route' }, saving: { pieces: 3, pending: 9000, cap: 64 << 20, box: 'the box did not answer', failed: null, stuck: 0 } });
	let m = await w.say();
	assert.deepEqual([m.tone, m.line, m.short], ['warn', 'Advice works; saving does not answer: 3 saved turns wait in this browser.', 'Advice works']);
	assert.deepEqual(tones(m), { page: 'ok', box: 'ok', model: 'ok', save: 'warn', halt: 'ok' });
	assert.equal(text(m, 'save'), `Saving does not answer (${SAVE}, ${BOX}): 3 saved turns wait in this browser`);
	assert.deepEqual(w.posts.map((p) => p[0]), [SAVE, BOX], 'each place a piece is sent to was asked, in the order a piece is sent');
	w.saving = { ...w.saving, pieces: 0, pending: 0 };
	assert.equal((await w.say()).line, 'Advice works; saving does not answer: games will wait in this browser.');
	w.saving = { ...w.saving, pieces: 1 };
	assert.equal((await w.say()).line, 'Advice works; saving does not answer: 1 saved turn waits in this browser.');
	// the save port is down and the box's own address takes games: that is where they go, and it is green
	w.routes = { [BOX]: 'shape' };
	w.saving = { ...w.saving, pieces: 0, box: null };
	m = await w.say();
	assert.deepEqual([m.tone, m.line, text(m, 'save')], ['ok', 'Ready', `Saving: the box accepts games (${BOX}), and nothing waits in this browser`]);
});

test('the save route answers, and turns still wait: they are offered once more, and what then waits is said with its reason', async () => {
	const w = world({ saving: { pieces: 2, pending: 500, cap: 64 << 20, box: null, failed: null, stuck: 0 } });
	// the box takes them when they are offered: green
	w.onFlush = () => (w.saving = { ...w.saving, pieces: 0, pending: 0 });
	assert.deepEqual([(await w.say()).line, w.flushed], ['Ready', 1]);
	// the box will not take one game's turns (it holds a different copy)
	w.onFlush = null;
	w.saving = { pieces: 2, pending: 500, cap: 64 << 20, box: null, failed: null, stuck: 1 };
	const m = await w.say();
	assert.deepEqual([m.tone, m.line], ['warn', 'Advice works; games wait in this browser (2 saved turns): the box will not take 1 game (it holds a different copy): delete them in the add-on\'s settings.']);
	// the store is full, or failed
	w.saving = { pieces: 40, pending: 64 << 20, cap: 64 << 20, box: null, failed: null, stuck: 0 };
	assert.equal((await w.say()).line, 'Advice works; saving is paused: 40 saved turns wait in this browser, which is the most it holds.');
	w.saving = { pieces: 0, pending: 0, cap: 64 << 20, box: null, failed: 'QuotaExceededError', stuck: 0 };
	assert.equal((await w.say()).line, 'Advice works; games are not being saved: this browser\'s store failed (QuotaExceededError).');
});

test('saving switched off in the settings is said plainly and is no fault: nothing is asked of the save route', async () => {
	const w = world({ cfg: { url: BOX, token: 't', saveGames: false } });
	const m = await w.say();
	assert.deepEqual([m.tone, m.line, tones(m).save, text(m, 'save')], ['ok', 'Ready', 'off', 'Saving your games is switched off in the add-on\'s settings']);
	assert.deepEqual(w.posts, []);
});

test('advice is stopped: the line says why, on the box and in the browser', async () => {
	const halt = { reason: 'unknown line |-newthing|', battle: 'battle-gen3ou-9', time: '2026-12-25T10:00:00Z', evidence: { lines: ['x'] } };
	let m = await world({ halt }).say();
	assert.deepEqual([m.tone, m.line], ['bad', 'Advice is stopped: unknown line |-newthing|. It comes back when that is fixed on the box.']);
	assert.equal(text(m, 'halt'), 'Advice is stopped: unknown line |-newthing| (battle-gen3ou-9, 2026-12-25T10:00:00Z). It comes back when that is fixed on the box');
	m = await world({ halt, mode: 'browser', kept: { [MODEL.sha256]: { size: 1 } } }).say();
	assert.equal(m.line, 'Advice is stopped: unknown line |-newthing|. It comes back when that is fixed and the add-on updated.');
	assert.ok(!JSON.stringify(await world({ halt }).check()).includes('evidence'), 'only the reason, the battle and the time are handed to a page');
});

test('a page loaded with another add-on than the one installed says "reload this page", with and without the core', async () => {
	const w = world();
	let m = await w.say({ version: '1.3.0' });
	assert.deepEqual([m.tone, m.line, tones(m).page], ['bad', 'The add-on was updated: reload this page.', 'bad']);
	assert.equal(text(m, 'page'), 'Add-on 1.3.1 is installed, but this page was loaded with 1.3.0: reload this page');
	// the add-on was updated under the page (`chrome.runtime.id` is gone): the page cannot reach the core, and says so by itself
	m = H.line(null, w.now, { version: '1.3.0', gone: true, asked: null });
	assert.deepEqual([m.tone, m.line, m.items.length], ['bad', 'The add-on was updated: reload this page.', 1]);
	assert.equal(H.line(await w.check(), w.now, { version: '1.3.1', gone: true }).tone, 'bad', 'whatever an old answer said');
});

test('in the browser: the chosen model must be stored here; the box is not needed for advice', async () => {
	const w = world({ mode: 'browser', hello: { ok: false, code: 'network', message: 'down' }, routes: {}, cfg: { url: BOX, token: 't', saveGames: false } });
	let m = await w.say();
	assert.deepEqual([m.tone, m.line], ['bad', 'X74 round 4 is not stored in this browser: download it in the add-on\'s settings.']);
	w.fetching = { name: 'X74 round 4', got: 5, total: 17, error: null };
	assert.equal((await w.say()).line, 'X74 round 4 is being downloaded into this browser.');
	w.fetching = null;
	w.kept = { [MODEL.sha256]: { size: 17e6 } };
	m = await w.say();
	assert.deepEqual([m.tone, m.line, text(m, 'box'), text(m, 'model')], ['ok', 'Ready', 'The network runs in this browser, and X74 round 4 is stored here', 'Advice comes from X74 round 4 (best available), in this browser']);
	w.model = null;
	assert.equal((await w.say()).line, 'No model is known yet: connect to the box once in the add-on\'s settings.');
	// on the box: a chosen model the catalogue does not hold
	assert.equal((await world({ model: null }).say()).line, 'The chosen model is not in the box\'s catalogue: choose one in the add-on\'s settings.');
});

test('an old check is never green, and every green says its age', async () => {
	const w = world();
	const data = await w.check();
	const at = (ms, asked = null) => H.line(data, w.now + ms, { version: '1.3.1', asked });
	assert.deepEqual([at(0).age, at(9_000).age, at(25_000).age, at(59_000).age, at(61_000).age, at(149_000).age], ['just now', 'just now', '20 s ago', '50 s ago', '1 min ago', '2 min ago']);
	assert.deepEqual([at(149_000).tone, at(150_000).tone], ['ok', 'ok']);
	const old = at(151_000);
	assert.deepEqual([old.tone, old.line, old.short], ['wait', 'Checking…', 'Checking…']);
	assert.ok(old.items.every((it) => it.tone === 'old'), 'no item of an old check is a tick');
	// a failure is never green either, and stays what it was when it is old
	w.hello = { ok: false, code: 'token', message: 'wrong or missing token' };
	const failed = await w.check();
	assert.deepEqual(H.line(failed, w.now + 151_000, { version: '1.3.1' }).items.map((it) => it.tone), ['old', 'bad', 'off', 'old', 'old']);
	// asked again, and the core has not answered for ten seconds: not "Checking…" for ever
	assert.equal(at(160_000, w.now + 155_000).line, 'Checking…');
	assert.deepEqual([at(166_000, w.now + 155_000).tone, at(166_000, w.now + 155_000).line], ['bad', 'The add-on does not answer: reload this page.']);
	// before the first answer
	assert.deepEqual([H.line(null, 5, { version: '1.3.1', asked: null }).line, H.line(null, 5_000, { asked: 0 }).line, H.line(null, 10_001, { asked: 0 }).line],
		['Checking…', 'Checking…', 'The add-on does not answer: reload this page.']);
});

test('recovery: the same page and the same core, a second answer, and it is green again', async () => {
	const w = world({ hello: { ok: false, code: 'token', message: 'wrong or missing token' }, routes: { [SAVE]: 'token', [BOX]: 'token' } });
	const page = { version: '1.3.1', asked: w.now, data: null };           // (what a page keeps between two answers)
	page.data = await w.check();
	assert.equal(H.line(page.data, w.now, page).line, `The box at ${BOX} refused the token: copy the token again into the add-on's settings.`);
	// the right token is typed into the settings: nothing is reloaded, the page asks again and is answered
	w.hello = { ok: true, code: null, message: null };
	w.routes = { [SAVE]: 'shape', [BOX]: 'shape' };
	w.now += 20_000;
	page.asked = w.now;
	page.data = await w.check();
	assert.deepEqual([H.line(page.data, w.now, page).tone, H.line(page.data, w.now, page).line], ['ok', 'Ready']);
	// and the other way: the box goes away under a green panel
	w.hello = { ok: false, code: 'network', message: 'down' };
	w.routes = {};
	w.now += 60_000;
	page.data = await w.check();
	assert.equal(H.line(page.data, w.now, page).tone, 'bad');
});

test('the save probe: the first place that answers decides, and only "not a piece" counts as yes', async () => {
	const ask = (routes) => probeSave([SAVE, BOX], async (base) => (routes[base] === 'yes' ? { ok: true } : routes[base] ? { ok: false, code: routes[base], message: routes[base] } : { ok: false, code: 'network', message: 'nobody' }));
	assert.deepEqual(await ask({ [SAVE]: 'shape' }), { state: 'ok', base: SAVE, tried: [SAVE], why: null });
	assert.deepEqual(await ask({ [SAVE]: 'version' }), { state: 'ok', base: SAVE, tried: [SAVE], why: null });
	assert.deepEqual(await ask({ [BOX]: 'shape' }), { state: 'ok', base: BOX, tried: [SAVE, BOX], why: null });
	assert.deepEqual(await ask({ [SAVE]: 'route', [BOX]: 'shape' }), { state: 'ok', base: BOX, tried: [SAVE, BOX], why: null });
	assert.deepEqual(await ask({ [SAVE]: 'token', [BOX]: 'shape' }), { state: 'token', base: SAVE, tried: [SAVE], why: 'token' }, 'a wrong token is an answer, as it is for a piece');
	assert.deepEqual(await ask({}), { state: 'down', base: null, tried: [SAVE, BOX], why: 'nobody' });
	assert.equal((await ask({ [SAVE]: 'origin' })).state, 'error');
	assert.equal((await ask({ [SAVE]: 'yes' })).state, 'error', 'a service that takes a body that is no piece is not the box\'s saver');
	assert.deepEqual(await probeSave([], async () => ({ ok: true })), { state: 'down', base: null, tried: [], why: 'the box address is not an address' });
});

// THE LAST GAME, as the home panel words it (`save.js` `Saver.last` is where it comes from).
const last = (end, more = {}) => ({ game: '0123456789abcdef0123', endedAt: 1_000_000 - 120_000, end, turn: 14, win: 0.4, mark: null, waiting: 0, stuck: null, canMark: true, ...more });
test('the last game: its result and how it ended, whether it is on the box, and its age', async () => {
	const say = async (l) => (await world({ last: l }).say()).last;
	assert.equal(await say(null), null);
	const m = await say(last({ result: 'loss', how: 'forfeit', by: 'us' }));
	assert.deepEqual([m.text, m.age, m.recent, m.saved, m.game], ['Last game: lost, you forfeited', '2 min ago', true, { tone: 'ok', text: 'Saved on the box' }, '0123456789abcdef0123']);
	assert.deepEqual([['win', 'normal', null], ['win', 'forfeit', 'them'], ['win', 'inactivity', 'them'], ['loss', 'normal', null], ['tie', 'normal', null], ['loss', 'inactivity', 'us'], ['loss', 'forfeit', null]]
		.map(([result, how, by]) => H.ended({ result, how, by })),
	['won, played to the end', 'won, they forfeited', 'won, on their timer or a disconnect', 'lost, played to the end', 'tie, played to the end', 'lost, on your timer or a disconnect', 'lost, by a forfeit']);
	assert.deepEqual((await say(last({ result: 'win', how: 'normal', by: null }, { waiting: 2 }))).saved, { tone: 'warn', text: 'Not all of it is on the box yet: 2 pieces wait in this browser' });
	assert.deepEqual((await say(last({ result: 'win', how: 'normal', by: null }, { waiting: 1 }))).saved.text, 'Not all of it is on the box yet: 1 piece waits in this browser');
	assert.equal((await say(last({ result: 'win', how: 'normal', by: null }, { stuck: 'the box answered with another hash' }))).saved.text, 'Saved in this browser, not on the box: the box answered with another hash');
	const older = await say(last({ result: 'win', how: 'normal', by: null }, { endedAt: 1_000_000 - 3 * 3600_000 }));
	assert.deepEqual([older.age, older.recent], ['3 h ago', false], 'after ten minutes it is among the details, no longer under the one line');
});
