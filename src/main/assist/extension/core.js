// The add-on's engine room: one page of its own that outlives every Showdown tab. It keeps each battle's reading, asks
// the backend (the box, or the network in this browser) at each decision, and tells the tabs what to draw.
import { Box, BoxError } from './box.js';
import * as browser from './browser.js';
import { Calc } from './calc.js';
import { Decoder } from './decode.js';
import { liveCount, Saver } from './save.js';
import { BattleSession, FORMAT, keyword, ReaderRefused, splitRoom, Unreachable } from './session.js';
import * as models from './models.js';
import { holdPorts } from './ports.js';
import * as store from './store.js';
import { toID } from './team.js';
import { actualKey, guessOptions, modelOnOptions, ourSide, tally, topKey } from './versus.js';

const CATALOGUE_EVERY_MS = 10 * 60 * 1000;
const RETRY_EVERY_MS = 3000;
const KEEP_BATTLE_MS = 24 * 3600 * 1000;
const LOCAL = new Set(['localhost', '127.0.0.1', '[::1]']);
const SAVE_PORT = 9372;                               // `python -m main.assist save`: the box's save-only service
const SAVE_EVERY_MS = 60 * 1000;

const ready = holdPorts(chrome.runtime.onConnect);      // first of all: everything below takes a moment

const tables = await (await fetch('tables.json')).json();
const ADDON = (await (await fetch('manifest.json')).json()).version;     // (this page has no chrome.runtime.getManifest)
const decoder = new Decoder(tables);
const skip = new Set(tables.room_skip);
const pages = new Set();
const battles = new Map();
let teams = (await store.get('kv', 'teams')) || [];
let records = await store.all('guesses');
let cfg = await store.settings();
const own = await browser.about;                      // null: this add-on was packed without the in-browser backend
let kept = await models.stored();
let halted = (await store.get('kv', 'halt')) || null;  // a refusal of the in-browser reader
let fetching = null;                                  // {name, got, total, error}
const box = { client: null, hello: null, error: 'Not connected yet', at: 0 };
// the damage numbers: always this add-on's own WebAssembly reader and calculation, whichever backend gives the advice
const calc = new Calc(tables, own ? (q, ops) => browser.openReader(tables, q, ops) : null, browser.sets);

// ---------------------------------------------------------------------------------------------- saving the owner's games
// (`save.js`; nothing here is awaited by a battle, and none of it can throw into one)
let saveBase = null;
async function sendPiece(piece) {
	if (!cfg.url || !cfg.token) throw new BoxError('network', 'no box address is set', 0);
	const at = new URL(cfg.url);
	const bases = [...new Set([saveBase, `${at.protocol}//${at.hostname}:${SAVE_PORT}`, cfg.url.replace(/\/+$/, '')].filter(Boolean))];
	let last = null;
	for (const base of bases) {
		try {
			const r = await new Box({ url: base, token: cfg.token, timeoutMs: 15000 }).call('/v1/save', piece);
			saveBase = base;
			return r;
		} catch (e) {
			last = e;
			if (e.code !== 'network' && e.code !== 'route') throw e;      // it answered, and said no
			if (saveBase === base) saveBase = null;
		}
	}
	throw last;
}
const saver = new Saver({
	rules: tables.save, send: sendPiece,
	store: { get: (k) => store.get('saves', k), put: (k, v) => store.put('saves', k, v), del: (k) => store.del('saves', k), keys: () => store.keys('saves') },
	onChange: (key) => {
		try {
			for (const b of key ? [battles.get(key)] : battles.values()) {
				const text = b && saver.status(b.key)?.text;
				if (b && b.saveText !== text) {
					b.saveText = text;
					push(b);
				}
			}
			if (!key) tellOptions();
		} catch { /* nothing to tell yet */ }
	},
});
const setSaving = () => saver.configure({ on: cfg.saveGames !== false && !!cfg.url, token: cfg.token });
setSaving();
/** Whose battle this is and where, asked by the saver when it writes. Never the room's id beyond the saver's keyed hash. */
const factsOf = (b) => () => {
	const s = b.session;
	// (`settled`: the session has got as far as its first request, where it learns which team is ours, or has given up)
	return { side: s?.side || null, name: s?.name || null, playing: s?.playing ?? null, ended: !!s?.ended, settled: !!(s?.team || s?.dead || s?.ended), watch: !!b.page.mode?.watch || !!b.page.auto,
		server: isOurs(b) ? `${b.host}:${b.port}` : 'public', where: b.page.mode ? 'demo' : isOurs(b) ? 'local' : 'public', room: b.room, rated: s?.rated ?? null, format: FORMAT,
		team: s?.team || null, backend: b.backend || kind(),
		model: b.answer?.model ? { id: b.answer.model.id, name: b.answer.model.name, sha256: b.answer.model.sha256 } : lastModel,
		// (the calculation is part of this add-on's WebAssembly reader, so it is that build; `sets`: the Smogon sets it assumes from)
		versions: { addon: ADDON, format: 1, reader_build: own?.reader_build || null, calc_build: own?.reader_build || null, sets: own?.sets || null,
			commit: own?.commit || null, box_reader_build: box.hello?.reader_build || null },
		settings: { simple: b.page.mode?.simple ?? cfg.simple, guess_first: guessFirst(b) } };
};

// ---------------------------------------------------------------------------------------------- the backend
function connectBox() {
	box.client = cfg.url && cfg.token ? new Box({ url: cfg.url, token: cfg.token }) : null;
	box.hello = null;
	box.error = box.client ? 'Not connected yet' : 'No box address or token yet: open the add-on\'s settings.';
}

async function refreshCatalogue() {
	if (!box.client) return;
	const client = box.client;
	try {
		const hello = await client.hello();
		if (client !== box.client) return;
		box.hello = hello;
		box.error = null;
		box.at = Date.now();
		ownServers = hello.private || [];
		await store.put('kv', 'catalogue', { best: hello.best, models: hello.models, private: ownServers, at: box.at });
		// the box recorded our refusal and its halt has since been cleared: the fix is in
		if (halted?.reported && !hello.halt) await setHalt(null);
		if (kind() === 'browser') await fetchModel(await chosenModel());
	} catch (e) {
		if (client !== box.client) return;
		box.error = e.message;
	}
	for (const b of battles.values()) push(b);
	for (const p of pages) tellStatus(p);
}

/** The model the player chose: "best" follows the box's hand-set entry. */
async function chosenModel() {
	const cat = box.hello || (await store.get('kv', 'catalogue'));
	if (!cat) return null;
	const id = cfg.model === 'best' ? cat.best : cfg.model;
	const m = cat.models.find((x) => x.id === id);
	lastModel = m ? { id: m.id, name: m.name, sha256: m.sha256 } : null;
	return m ? { ...m, best: m.id === cat.best } : null;
}
let lastModel = null;        // the model in use when last asked, for a saved game's head

const kind = () => (cfg.backend === 'browser' && own ? 'browser' : 'box');

async function setHalt(h) {
	halted = h;
	if (h) await store.put('kv', 'halt', h);
	else await store.del('kv', 'halt');
}

/** What stops all advice: the box's halt, or this browser's own until the reader that refused is replaced. */
function halt() {
	if (box.hello?.halt) return box.hello.halt;
	return halted && halted.reader_build === own?.reader_build ? halted : null;
}

/** Keep the chosen model in this browser, downloading it when it is not here yet. */
async function fetchModel(m) {
	if (!m || kept[m.sha256] || !box.client || (fetching && !fetching.error)) return;
	fetching = { name: m.name, got: 0, total: m.browser?.files?.[0]?.size || 0, error: null };
	tellOptions();
	let told = 0;
	try {
		await models.download(box.client, m, (got, total) => {
			fetching = { ...fetching, got, total };
			if (Date.now() - told > 250) {
				told = Date.now();
				tellOptions();
			}
		});
		kept = await models.stored();
		fetching = null;
	} catch (e) {
		fetching = { ...fetching, error: e.message };
	}
	tellOptions();
}

async function browserBackend(model) {
	if (!kept[model.sha256]) {
		throw new BoxError('not_stored', fetching && !fetching.error ? `Downloading ${model.name}…`
			: `${model.name} is not in this browser yet${fetching?.error ? ` (${fetching.error})` : ''}: open the add-on's settings.`, 0);
	}
	return {
		kind: 'browser', model,
		open: async (q, ops) => {
			const h = halt();
			if (h) throw new ReaderRefused(`live play is halted: ${h.reason}`, true);
			return browser.openReader(tables, q, ops);
		},
		infer: async (frame) => {
			const t = performance.now();
			let run;
			try {
				run = await browser.network(tables, model.sha256);
				return { out: await run(frame), ms: performance.now() - t, sha256: model.sha256 };
			} catch (e) {
				throw new BoxError('network_failed', `The network did not run in this browser: ${e.message}`, 0);
			}
		},
	};
}

/** Load the in-browser network when a Showdown tab opens, so that the first turn does not wait for it. */
async function warm() {
	if (kind() !== 'browser') return;
	const m = await chosenModel();
	if (m && kept[m.sha256]) await browser.network(tables, m.sha256).catch((e) => console.warn('the network did not load early', e));
}

async function backend() {
	const model = await chosenModel();
	if (!model) throw new BoxError('no_model', box.error || 'the chosen model is not in the catalogue', 0);
	if (kind() === 'browser') return browserBackend(model);
	if (!box.client) throw new BoxError('no_box', box.error, 0);
	return { kind: 'box', model, open: (q, ops) => box.client.openReader(q, ops), infer: (f) => box.client.infer(model.id, f) };
}

// ---------------------------------------------------------------------------------------------- battles
const keyOf = (host, room) => `${host}/${room}`;
/** A server on this computer, or one the box says it runs itself: ours, so no public-server rule applies. */
let ownServers = ((await store.get('kv', 'catalogue'))?.private) || [];
const isOurs = (b) => LOCAL.has(b.host) || ownServers.includes(`${b.host}:${b.port}`);

function battleOf(page, c, room) {
	const conn = page.conns.get(c);
	const key = keyOf(conn.host, room);
	let b = battles.get(key);
	if (!b) {
		b = { key, room, host: conn.host, port: conn.port, page, c, chain: Promise.resolve(), busy: 0, session: null, answer: null, note: null,
			pred: null, guess: null, last: null, sentFor: null, at: Date.now(), edits: {} };
		battles.set(key, b);
	}
	return b;
}

/** Everything about one battle happens in order. */
function queue(b, fn) {
	b.busy++;
	b.chain = b.chain.then(fn).catch((e) => {
		console.error(e);
		b.note = `The add-on failed on this battle: ${e.message}`;
		b.answer = null;
	}).finally(() => {
		b.busy--;
		push(b);
	});
}

async function openReader(b, q, ops) {
	const be = await backend().catch((e) => {
		throw new Unreachable(e.message);
	});
	b.backend = be.kind;
	return be.open(q, ops);
}

async function sessionOf(b, account) {
	if (b.session) return b.session;
	const saved = await store.get('battles', b.key);
	b.session = new BattleSession({ room: b.room, tables, account, teams: () => teams, open: (q, ops) => openReader(b, q, ops),
		saved: saved ? saved.session : null });
	if (saved) {
		b.resumed = { page: saved.page, seq: saved.seq };
		b.guess = saved.guess || null;
		b.pred = saved.pred || null;
		b.mine = saved.mine || null;
		b.last = saved.last || null;
	}
	return b.session;
}

function onBattleMessage(page, c, room, lines, seq, at) {
	const conn = page.conns.get(c);
	const init = lines.find((ln) => ln !== '') === '|init|battle';
	const known = battles.get(keyOf(conn.host, room));
	if (!known && !init) return;                 // a message for a room this page has left
	const b = battleOf(page, c, room);
	if (init) {
		b.page = page;                             // the tab that opened the room last is the one that owns it
		b.c = c;
	}
	if (b.page !== page || b.c !== c) return;
	if (lines.some((ln) => ln !== '' && !skip.has(keyword(ln)))) push(b, true);
	queue(b, async () => {
		const s = await sessionOf(b, conn.account);
		saver.in(b.key, factsOf(b), { page: page.id, pseq: seq, at, c, lines });
		// this page restarted under a live tab, which now says everything again: what was saved is not read twice
		if (b.resumed && b.resumed.page === page.id && seq <= b.resumed.seq) {
			saver.poke(b.key, factsOf(b));
			return;
		}
		b.seq = seq;
		try {
			await s.onMessage(lines, conn.account);
			await settle(b);
		} finally {
			saver.poke(b.key, factsOf(b));       // by now it is known whose battle this is
		}
	});
}

/** After any step: score the last prediction, ask the network about the open decision, save. */
async function settle(b) {
	const s = b.session;
	b.at = Date.now();
	if (s.refused && !s.refused.recorded) {
		s.refused.recorded = true;
		const reported = box.client ? await box.client.halt(s.refused).then(() => true, () => false) : false;
		if (kind() === 'browser') {
			await setHalt({ reason: s.refused.reason, battle: b.room, time: new Date().toISOString(), entry_point: 'the add-on', reader_build: own.reader_build,
				reported, evidence: s.refused });
		}
		if (reported) await refreshCatalogue();
	}
	if (s.dead) saver.advice(b.key, factsOf(b), { at: Date.now(), rqid: s.rqid, status: s.refused ? 'refused' : 'dead', why: s.dead });
	if (s.dead || s.ended) {
		s.closeReader();
		calc.close(b.key);
		b.answer = null;
		await store.del('battles', b.key);
		return;
	}
	const d = s.decision;
	if (d && (!b.answer || b.answer.id !== d.id)) {
		b.answer = null;
		if (b.scored !== d.id) {          // once a decision: a second try at the network must not wipe the turn before
			b.scored = d.id;
			await score(b, d);
		}
		if (d.frame.turn >= tables.turn_limit) {
			b.note = `Turn ${tables.turn_limit}: the network never trained past this point, so there is no advice.`;
			stopAutoplay(b.page, b.note);
		} else await ask(b, d);
	}
	if (s.team) await store.put('battles', b.key, { at: b.at, page: b.page.id, seq: b.seq, session: s.save(), guess: b.guess, pred: b.pred, mine: b.mine, last: b.last });
	await autoplay(b);
}

async function ask(b, d) {
	try {
		const be = await backend();
		const t = performance.now();
		const { out, sha256 } = await be.infer(d.frame);
		if (b.session.decision?.id !== d.id) return;
		const asked = Date.now();
		const slots = decoder.oppSlots(d.frame.row);
		const forced = !!b.session.request?.forceSwitch;
		const intent = forced ? null : decoder.intent(out);
		const options = forced ? [] : guessOptions(decoder, slots);
		const mons = decoder.mons(out, slots);
		const ms = Math.round(performance.now() - t);
		const numbers = await calc.position(b.key, b.session, mons, b.edits, (intent || []).filter((r) => r.kind === 'move').map((r) => r.id));
		if (b.session.decision?.id !== d.id) return;
		b.note = null;
		b.answer = { id: d.id, backend: be.kind, model: { name: be.model.name, id: be.model.id, best: be.model.best, sha256 },
			ms, forced, intent, options, win: out.win_prob[0],
			team: decoder.expectedTeam(out, slots), mons, pick: decoder.pick(out, d.frame, b.session.request), calc: numbers };
		// what we picked here, kept to set beside what the player then chooses (the "last turn" line)
		const top = b.answer.pick[0];
		b.mine = { id: d.id, turn: d.frame.turn, top: top ? { token: top.token, label: top.label.replace(/^Switch to /, 'switch to '), p: top.p } : null,
			labels: Object.fromEntries(b.answer.pick.map((r) => [r.token, r.label.replace(/^Switch to /, 'switch to ')])) };
		if (options.length) {
			const probs = modelOnOptions(options, intent);
			b.pred = { id: d.id, turn: d.frame.turn, options, probs };
		} else b.pred = null;
		b.guess = b.guess?.id === d.id ? b.guess : null;
		const f = d.frame;
		saver.advice(b.key, factsOf(b), { at: asked, rqid: f.rqid, status: 'ok', model: { id: be.model.id, name: be.model.name, sha256 },
			frame: { b64: f.b64, mask: f.mask, tokens: f.tokens, turn: f.turn, rqid: f.rqid, n: f.n }, out,
			probs: Object.fromEntries(b.answer.pick.map((r) => [r.token, r.p])), win: out.win_prob[0], pick: top ? top.token : null, ms });
	} catch (e) {
		if (!(e instanceof BoxError)) throw e;
		b.note = e.message;
		saver.advice(b.key, factsOf(b), { at: Date.now(), rqid: d.frame.rqid, status: e.code === 'halted' ? 'halted' : ['no_model', 'not_stored'].includes(e.code) ? 'no_model' : 'unreachable',
			why: e.message });
	}
}

/** The reader's label names what they chose in the window the previous decision opened. */
async function score(b, d) {
	const p = b.pred;
	// the turn before, for the panel: our side (our pick, the player's choice) whenever a pick was shown, and theirs below
	// (what we did comes from the session at the moment the decision closed: the choice the page sent, or what the battle shows)
	const ours = ourSide(b.mine, b.session.lastChoice());
	b.last = ours ? { turn: b.mine.turn, theirs: null, ours } : null;
	b.pred = null;
	b.mine = null;
	if (!p) return;
	const actual = actualKey(p.options, d.label);
	const text = d.label?.kind === 0 ? `used ${decoder.moveName(toID(d.label.move_id))}`
		: d.label?.kind === 1 ? `switched to ${decoder.speciesName(toID(d.label.switch_species))}` : null;
	if (!actual) return;
	const guess = b.guess && b.guess.id === p.id ? b.guess.key : null;
	const rec = { at: new Date().toISOString(), battle: b.key, turn: p.turn, guess, model_top: topKey(p.probs),
		model_p_actual: p.probs[actual], actual, actual_text: text, options: p.options.map((o) => o.key) };
	const label = (k) => p.options.find((o) => o.key === k)?.label ?? k;
	b.last = { turn: p.turn, ours, theirs: { text, guess: guess && label(guess), guessHit: guess === actual, model: label(rec.model_top),
		modelHit: rec.model_top === actual, modelP: rec.model_p_actual } };
	records.push(rec);
	await store.add('guesses', rec);
}

// ---------------------------------------------------------------------------------------------- autoplay
function stopAutoplay(page, why) {
	if (!page.auto) return;
	page.auto = false;
	page.autoNote = why;
	page.port.postMessage({ t: 'auto', on: false, why });
}

/** Autoplay exists on the demo page's Watch scene and nowhere else: that page said so (`mode`), and the battle is on a
 *  server of this box. In any other battle the add-on never sends a choice; `hook.js` refuses again at the socket. */
const mayAutoplay = (b) => !!b.page.mode?.watch && isOurs(b);

/** `now`: the wait is over (`cfg.autoDelay` seconds, counted in the tab, whose clock Chrome does not slow down). */
async function autoplay(b, now = false) {
	const { session: s, page } = b;
	if (!page.auto || !s.playing) return;
	if (!mayAutoplay(b)) {
		stopAutoplay(page, null);
		return;
	}
	if (s.dead || b.note) {
		// a battle it never played (one already under way when the page opened) does not stop the one it plays
		if (b.sentFor) stopAutoplay(page, `Autoplay stopped in ${b.room}: ${s.dead || b.note}`);
		return;
	}
	const d = s.decision;
	if (!d || !b.answer || b.answer.id !== d.id || s.choice || b.sentFor === d.id) return;
	const best = b.answer.pick[0];
	if (!best || !page.auto) return;
	if (!now && cfg.autoDelay > 0) {
		if (b.waiting === d.id) return;
		b.waiting = d.id;
		page.port.postMessage({ t: 'wait', room: b.room, id: d.id, ms: cfg.autoDelay * 1000 });
		return;
	}
	b.sentFor = d.id;
	page.port.postMessage({ t: 'send', c: b.c, room: b.room, text: `${b.room}|/choose ${best.token}${d.frame.rqid === null ? '' : `|${d.frame.rqid}`}` });
}

// ---------------------------------------------------------------------------------------------- the panel's view
const guessFirst = (b) => b.page.mode?.guess ?? cfg.guessFirst;

function view(b, reading = false) {
	const s = b.session;
	const a = b.answer;
	const v = { room: b.room, saving: saver.status(b.key), account: s?.name || null, opponent: s?.opponent || null, turn: s?.turn || 0, public: !isOurs(b), simple: b.page.mode?.simple ?? cfg.simple, ours: !!b.page.mode,
		autoplay: mayAutoplay(b),
		rules: !isOurs(b) && !cfg.rulesSeen, halt: halt(), tally: tally(b.page.mode ? records.filter((r) => r.battle === b.key) : records), last: b.last, guessFirst: guessFirst(b), box: box.error, ended: !!s?.ended };
	if (s?.dead) return { ...v, status: s.refused ? 'refused' : 'dead', reason: s.dead };
	if (!s) return { ...v, status: 'reading' };
	if (s.ended) return { ...v, status: 'ended', reason: s.winner === null ? 'The battle ended in a tie.' : `${s.winner} won.` };
	if (s.playing === false) return { ...v, status: 'watching', reason: 'You are watching this battle, not playing it: no advice.' };
	if (s.lost) return { ...v, status: 'offline', reason: s.lostWhy || 'Waiting for the box to answer again.' };
	if (reading || b.busy > 0) return { ...v, status: 'reading' };
	if (!s.decision) return { ...v, status: 'waiting', reason: s.started ? 'Waiting for the next turn.' : 'Waiting for the battle to start.' };
	if (!a || a.id !== s.decision.id) return { ...v, status: b.note ? 'note' : 'reading', reason: b.note };
	const hide = guessFirst(b) && a.options.length > 0 && b.guess?.id !== a.id;
	return { ...v, status: 'ready', id: a.id, model: a.model, backend: a.backend, ms: a.ms, forced: a.forced, win: a.win, team: a.team,
		mons: a.mons, calc: a.calc, chosen: s.choice ? s.choice.text : null, options: a.options, hidden: hide, guess: b.guess?.id === a.id ? b.guess.key : null,
		intent: hide ? null : a.intent, pick: hide ? null : a.pick };
}

/** What a page of ours may say about the add-on: nothing, or that it cannot give advice and why. */
function tellStatus(page) {
	const error = halt() ? 'advice is halted on the box' : kind() === 'browser' && Object.keys(kept).length ? null : box.error;
	try {
		page.port.postMessage({ t: 'status', error });
	} catch { /* the tab has closed */ }
}

function push(b, reading = false) {
	const v = view(b, reading);
	if (v.status === 'ready' && b.session?.decision) {
		// what the panel is drawn from, without who is playing: the saved game keeps what the owner was shown
		// (`id` names the decision by its room: the request id says which decision it is)
		const { room, id: _i, account, opponent, tally: _t, box: _b, halt: _h, rules: _r, saving: _s, autoplay: _a, public: _p, ours: _o, ...drawn } = v;
		saver.shown(b.key, factsOf(b), { at: Date.now(), rqid: b.session.decision.frame.rqid, view: drawn });
	}
	try {
		b.page.port.postMessage({ t: 'view', view: v });
	} catch { /* the tab has closed */ }
}

// ---------------------------------------------------------------------------------------------- the tabs
function onEvent(page, ev, seq) {
	if (ev.t === 'conn') {
		page.conns.set(ev.c, { host: ev.host.toLowerCase(), port: ev.port || '', account: null });
		tellStatus(page);
		warm();
		return;
	}
	const conn = page.conns.get(ev.c);
	if (!conn) return;
	if (ev.t === 'close') return;
	if (ev.t === 'in') {
		const [room, lines] = splitRoom(ev.text);
		if (room) onBattleMessage(page, ev.c, room, lines, seq, ev.at ?? Date.now());
		else if (lines[0].startsWith('|updateuser|')) conn.account = lines[0].split('|')[2].replace(/^[^A-Za-z0-9]/, '').trim();
		return;
	}
	const bar = ev.text.indexOf('|');
	const room = ev.text.slice(0, bar);
	const body = ev.text.slice(bar + 1);
	if (body.startsWith('/utm ')) {
		const t = body.slice(5).trim();
		if (t && t !== 'null') {
			teams = [t, ...teams.filter((x) => x !== t)].slice(0, 30);
			store.put('kv', 'teams', teams);
		}
		return;
	}
	// (a choice counts from whichever tab or socket of this browser sent it: it is the player's, and the server takes it)
	const b = battles.get(keyOf(conn.host, room));
	if (b) {
		queue(b, async () => {
			const s = b.session;
			const before = s?.choice;
			s?.onSent(body, ev.auto);
			saver.out(b.key, factsOf(b), { page: page.id, pseq: seq, at: ev.at ?? Date.now(), c: ev.c, text: body, auto: !!ev.auto,
				token: s?.choice && s.choice !== before ? s.choice.token : null });
		});
	}
}

const actions = {
	guess(page, m) {
		const b = [...battles.values()].find((x) => x.page === page && x.room === m.room);
		if (!b?.answer || b.answer.id !== m.id || b.guess?.id === m.id) return;
		b.guess = { id: m.id, key: m.key };
		push(b);
	},
	/** A switch in the panel. On the demo's page it holds for that page only; elsewhere it is the saved setting. */
	async set(page, m) {
		const key = m.key === 'simple' ? 'simple' : 'guess';
		if (page.mode) page.mode = { ...page.mode, [key]: !!m.on };
		else {
			const patch = { [key === 'simple' ? 'simple' : 'guessFirst']: !!m.on };
			cfg = { ...cfg, ...patch };
			await store.saveSettings(patch);
		}
		for (const b of battles.values()) push(b);
	},
	mode(page, m) {
		page.mode = { simple: !!m.simple, guess: !!m.guess, watch: !!m.watch };
		if (!page.mode.watch) stopAutoplay(page, null);
		for (const b of battles.values()) if (b.page === page) push(b);
	},
	/** The panel says whether our pick can be seen right now (it is open, the tab is in front, guess-first is not hiding it). */
	seen(page, m) {
		const b = [...battles.values()].find((x) => x.page === page && x.room === m.room);
		if (!b?.answer || b.answer.id !== m.id || b.session?.decision?.id !== m.id) return;
		saver.screen(b.key, factsOf(b), { at: Number(m.at) || Date.now(), rqid: b.session.decision.frame.rqid, pick_visible: !!m.pick,
			panel: ['full', 'simple', 'minimised'].includes(m.panel) ? m.panel : 'full', guess_first: ['off', 'hidden', 'revealed'].includes(m.guess) ? m.guess : 'off' });
	},
	waited(page, m) {
		const b = [...battles.values()].find((x) => x.page === page && x.room === m.room);
		if (b?.session?.decision?.id === m.id) queue(b, () => autoplay(b, true));
	},
	async rulesSeen() {
		cfg = { ...cfg, rulesSeen: true };
		await store.saveSettings({ rulesSeen: true });
		for (const b of battles.values()) push(b);
	},
	auto(page, m) {
		page.auto = !!m.on && !!page.mode?.watch;
		page.port.postMessage({ t: 'auto', on: page.auto, why: null });
		if (page.auto) for (const b of battles.values()) if (b.page === page && b.session) queue(b, () => autoplay(b));
	},
};

function onPage(port, said = []) {
	const page = { port, conns: new Map(), auto: false, seen: 0, mode: null };
	pages.add(page);
	const hear = (m) => {
		if (m.t === 'ev') {
			if (m.seq <= page.seen) return;
			page.seen = m.seq;
			page.id = m.page;
			onEvent(page, m.ev, m.seq);
		} else if (m.t in actions) actions[m.t](page, m);
	};
	port.onMessage.addListener(hear);
	said.forEach(hear);
	port.onDisconnect.addListener(() => {
		page.auto = false;
		pages.delete(page);
	});
}

// ---------------------------------------------------------------------------------------------- the settings page
async function optionsState() {
	return { t: 'state', cfg, box: { hello: box.hello, error: box.error, at: box.at }, catalogue: (await store.get('kv', 'catalogue')) || null,
		tally: tally(records), backend: kind(), browser: !!own, kept, fetching, halt: halt(), saving: await saver.state() };
}

const settingsTabs = new Set();
async function tellOptions() {
	const st = await optionsState();
	for (const p of settingsTabs) {
		try {
			p.postMessage(st);
		} catch {
			settingsTabs.delete(p);      // a settings page that was closed or reloaded
		}
	}
}

function onOptions(port, said = []) {
	const reply = tellOptions;
	settingsTabs.add(port);
	port.onDisconnect.addListener(() => settingsTabs.delete(port));
	const hear = async (m) => {
		try {
			if (m.t === 'save') {
				await store.saveSettings(m.patch);
				cfg = await store.settings();
				setSaving();
				if ('url' in m.patch || 'token' in m.patch) connectBox();
				await refreshCatalogue();
				if (kind() === 'browser') await fetchModel(await chosenModel());
			} else if (m.t === 'check') await refreshCatalogue();
			else if (m.t === 'download') {
				fetching = null;
				const cat = box.hello || (await store.get('kv', 'catalogue'));
				await fetchModel(cat?.models.find((x) => x.id === m.id));
			} else if (m.t === 'remove') {
				await models.remove(m.sha256);
				kept = await models.stored();
			}
			else if (m.t === 'forget') await saver.forget();
			else if (m.t === 'export') port.postMessage({ t: 'export', records });
			else if (m.t === 'clear') {
				records = [];
				await store.clear('guesses');
			}
			await reply();
		} catch (e) {
			port.postMessage({ t: 'error', message: e.message });
		}
	};
	port.onMessage.addListener(hear);
	reply();
	said.forEach(hear);
}

// ---------------------------------------------------------------------------------------------- timers
setInterval(() => saver.tidy(), SAVE_EVERY_MS);
saver.ready.then(() => saver.tidy());
// the service worker passes on the update helper's one question (`background.js`): two values, nothing else
chrome.runtime.onMessage.addListener((m, sender, reply) => {
	if (m?.t !== 'battles?' || sender.id !== chrome.runtime.id) return false;
	reply({ live: liveCount(battles.values(), pages), saved: saver.settled() });
	return false;
});
setInterval(refreshCatalogue, CATALOGUE_EVERY_MS);
setInterval(() => {
	for (const b of battles.values()) {
		const s = b.session;
		if (!s || b.busy || s.dead || s.ended) continue;
		if (s.lost) queue(b, async () => (await s.retry()) && settle(b));
		else if (s.decision && !b.answer && s.decision.frame.turn < tables.turn_limit) queue(b, () => settle(b));
	}
}, RETRY_EVERY_MS);

for (const key of await store.keys('battles')) {
	const v = await store.get('battles', key);
	if (Date.now() - v.at > KEEP_BATTLE_MS) await store.del('battles', key);
}
connectBox();
refreshCatalogue();
ready((port, said) => (port.name === 'options' ? onOptions(port, said) : onPage(port, said)));
