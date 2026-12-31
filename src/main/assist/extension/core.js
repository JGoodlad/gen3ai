// The add-on's engine room: one page of its own that outlives every Showdown tab. It keeps each battle's reading, asks
// the backend (the box, or the network in this browser) at each decision, and tells the tabs what to draw.
import { Box, BoxError } from './box.js';
import * as browser from './browser.js';
import { Calc } from './calc.js';
import { runChecks } from './checks.js';
import { Decoder } from './decode.js';
import { adviceRecord, present as presentFor } from './present.js';
import { cleanHost, hostOf, liveCount, placeOf as placeFor, Saver, sender } from './save.js';
import { BattleSession, endedText, FORMAT, keyword, ReaderRefused, splitRoom, Unreachable } from './session.js';
import { SETS_WAIT_MS, SetSource } from './setsource.js';
import './health.js';
import * as models from './models.js';
import { holdPorts } from './ports.js';
import './rules.js';
import * as store from './store.js';
import { toID } from './team.js';
import { actualKey, guessOptions, modelOnOptions, ourSide, publicOnly, tally, topKey } from './versus.js';

const CATALOGUE_EVERY_MS = 10 * 60 * 1000;
const RETRY_EVERY_MS = 3000;
const KEEP_BATTLE_MS = 24 * 3600 * 1000;
const LOCAL = new Set(['localhost', '127.0.0.1', '[::1]']);
const SAVE_PORT = 9372;                               // `python -m main.assist save`: the box's save-only service
const SAVE_EVERY_MS = 60 * 1000;
const FORFEIT_WAIT_MS = 3000;                         // how long the server's result is waited for after our own forfeit went out
const HEALTH_WAIT_MS = 5000;                          // how long one check of the home panel waits for the box
const LOOK_WAIT_MS = 8000;                            // how long the look-back waits for the box's copy of a game
const GAME_ID = /^[0-9a-f]{20}$/;

const ready = holdPorts(chrome.runtime.onConnect);      // first of all: everything below takes a moment
const RULES = globalThis.Gen3Rules;                     // the notice about Showdown's rules: its text's number, and whether it was accepted
const HEALTH = globalThis.Gen3Health;                   // the home panel's words, and when a finished game may be offered the mark "inconclusive"
const LOOKBACK = globalThis.Gen3Lookback;               // the look-back after a game: its copy's shape and a note's (`lookback.js`, loaded by `save.js`)

const tables = await (await fetch('tables.json')).json();
const ADDON = (await (await fetch('manifest.json')).json()).version;     // (this page has no chrome.runtime.getManifest)
const decoder = new Decoder(tables);
const skip = new Set(tables.room_skip);
const pages = new Set();
const battles = new Map();
let teams = (await store.get('kv', 'teams')) || [];
// The all-time record of scored turns is of the public server only. What an older add-on stored of a demo or of a
// server of ours can be told apart (`versus.js`), so it is removed here, once, not merely left out of the count.
const scored = publicOnly(await store.keys('guesses'), await store.all('guesses'));
for (const key of scored.drop) await store.del('guesses', key);
let records = scored.keep;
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
/** Where a piece is sent, in order (after the place that worked last for its route, `save.js` `sender`): the save-only
 *  service on the box's host, the box's own address. */
function saveBases() {
	const at = new URL(cfg.url);
	return [`${at.protocol}//${at.hostname}:${SAVE_PORT}`, cfg.url.replace(/\/+$/, '')];
}
const toBox = { bases: saveBases, unset: () => !cfg.url || !cfg.token, call: (base, path, piece) => new Box({ url: base, token: cfg.token, timeoutMs: 15000 }).call(path, piece) };
// the owner's games (on Showdown) and test games (anything else, only with "save other games too"): two routes, each
// with its own memory of where it worked; a test game's piece is never handed to the owner's route
const sendPiece = sender('/v1/save', toBox);
const sendOther = sender('/v1/save/other', toBox);
const saver = new Saver({
	rules: tables.save, send: sendPiece, sendOther,
	store: { get: (k) => store.get('saves', k), put: (k, v) => store.put('saves', k, v), del: (k) => store.del('saves', k), keys: () => store.keys('saves') },
	onChange: (key) => {
		try {
			for (const b of key ? [battles.get(key)] : battles.values()) {
				const text = b && saver.status(b.key)?.text;
				// (and which saved game the battle is, once that is known: the panel offers the look-back by it)
				const game = b && saver.gameOf(b.key);
				if (b && (b.saveText !== text || (b.gameSaid ?? null) !== game)) {
					b.saveText = text;
					b.gameSaid = game;
					push(b);
				}
			}
			if (!key) tellOptions();
		} catch { /* nothing to tell yet */ }
	},
});
const setSaving = () => saver.configure({ on: cfg.saveGames !== false && !!cfg.url, token: cfg.token, others: cfg.saveOthers === true });
setSaving();
/** Whose battle this is and where, asked by the saver when it writes. Never the room's id beyond the saver's keyed hash. */
const factsOf = (b) => () => {
	const s = b.session;
	// (`settled`: the session has got as far as its first request, where it learns which team is ours, or has given up)
	return { side: s?.side || null, name: s?.name || null, playing: s?.playing ?? null, ended: !!s?.ended, settled: !!(s?.team || s?.dead || s?.ended), watch: !!b.watch || !!b.page.mode?.watch || !!b.page.auto,
		server: isOurs(b) ? `${b.host}:${b.port}` : 'public', where: placeOf(b), room: b.room, rated: s?.rated ?? null, format: FORMAT,
		// the page's host and the game connection's host: host names only, never a port, a path or the room
		hosts: { page: b.page.host ?? null, server: cleanHost(b.host) },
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

/**
 * A fresh `/v1/hello`, and everything that follows from its answer. -> {ok, code, message}: whether the box answered
 * and took the token (the home panel's check asks with `quick`: a short wait, and no download started on its account).
 */
async function refreshCatalogue({ quick = false } = {}) {
	if (!box.client) return { ok: false, code: 'unset', message: box.error };
	const client = box.client;
	let said;
	try {
		const hello = await client.hello(quick ? HEALTH_WAIT_MS : undefined);
		if (client !== box.client) return { ok: false, code: 'changed', message: 'the box address or token was changed meanwhile' };
		box.hello = hello;
		box.error = null;
		box.at = Date.now();
		ownServers = hello.private || [];
		await store.put('kv', 'catalogue', { best: hello.best, models: hello.models, private: ownServers, at: box.at });
		// the box recorded our refusal and its halt has since been cleared: the fix is in
		if (halted?.reported && !hello.halt) await setHalt(null);
		if (kind() === 'browser') {
			const fetched = fetchModel(await chosenModel()).catch((e) => console.warn('the model was not fetched', e));
			if (!quick) await fetched;
		}
		said = { ok: true, code: null, message: null };
	} catch (e) {
		if (client !== box.client) return { ok: false, code: 'changed', message: 'the box address or token was changed meanwhile' };
		box.error = e.message;
		said = { ok: false, code: e.code || 'error', message: e.message };
	}
	for (const b of battles.values()) push(b);
	for (const p of pages) tellStatus(p);
	return said;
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
/** Where a battle is played (`save.js` `placeOf`): the demo's page, another server of ours, Showdown (its page and its game
 *  connection both on Showdown's own hosts), or another server. */
const placeOf = (b) => placeFor({ demo: !!b.page.mode, ours: isOurs(b), page: b.page.host, server: b.host }, tables.save.hosts);
/** The same for a page with no battle on screen (its home screen), by the servers it is connected to; '?' while it is
 *  connected to none: the home panel's last game is the last one played on THAT place, never one from another. */
const placeOfPage = (page) => (page.mode ? 'demo' : !page.conns.size ? '?' : [...page.conns.values()].some((c) => isOurs(c)) ? 'local'
	: [...page.conns.values()].some((c) => placeFor({ page: page.host, server: c.host }, tables.save.hosts) === 'public') ? 'public' : 'other');
/** A page that has just loaded is connected to no server for a moment: its place is waited for briefly, so that the
 *  home panel's FIRST answer already holds the right last game (the next check is a minute away). */
const PLACE_WAIT_MS = 4000;
async function placeWhenKnown(page) {
	for (let waited = 0; placeOfPage(page) === '?' && waited < PLACE_WAIT_MS; waited += 100) await new Promise((r) => setTimeout(r, 100));
	return placeOfPage(page);
}

function battleOf(page, c, room) {
	const conn = page.conns.get(c);
	const key = keyOf(conn.host, room);
	let b = battles.get(key);
	if (!b) {
		b = { key, room, host: conn.host, port: conn.port, page, c, chain: Promise.resolve(), busy: 0, session: null, answer: null, note: null,
			pred: null, guess: null, last: null, turns: null, sentFor: null, at: Date.now(), edits: {} };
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
		b.turns = saved.turns || null;
	}
	return b.session;
}

function onBattleMessage(page, c, room, lines, seq, at, watch = false) {
	const conn = page.conns.get(c);
	const init = lines.find((ln) => ln !== '') === '|init|battle';
	const known = battles.get(keyOf(conn.host, room));
	if (!known && !init) return;                 // a message for a room this page has left
	const b = battleOf(page, c, room);
	if (init) {
		b.page = page;                             // the tab that opened the room last is the one that owns it
		b.watch = watch;                           // the demo's Watch scene, as the page declared it with this very message: never the owner's game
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
	// A game that ended by the owner's forfeit after "Forfeit, mark inconclusive" (the intent is stored: `actions.leave`)
	// is marked inconclusive, once, after its end. An intent that was followed by another turn is void.
	if (s.ended && !b.endSeen) {
		b.endSeen = true;
		const l = b.leaving;
		b.leaving = null;
		if (l && s.endHow?.how === 'forfeit' && s.endHow.by === 'us') {
			saver.mark(b.key, factsOf(b), { at: Date.now(), on: 'game', mark: 'inconclusive', set: true, by: 'leave', offered: 'forfeit', turn: l.turn, win: l.win }).then((ok) => {
				b.inconclusive = ok;
				b.markNote = ok ? null : 'The mark "inconclusive" could not be saved.';
				push(b);
			});
		}
	}
	if (s.dead || s.ended) {
		s.closeReader();
		calc.close(b.key);
		b.answer = null;
		await store.del('battles', b.key);
		return;
	}
	const d = s.decision;
	if (d && b.leaving && d.frame.turn > b.leaving.turn) {
		b.leaving = null;
		saver.mark(b.key, factsOf(b), { at: Date.now(), on: 'leave', state: 'void' });
	}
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
	if (s.team) await store.put('battles', b.key, { at: b.at, page: b.page.id, seq: b.seq, session: s.save(), guess: b.guess, pred: b.pred, mine: b.mine, last: b.last, turns: b.turns });
	await autoplay(b);
}

// ---------------------------------------------------------------------------------------------- their sets
// THE LADDER SET TABLE (`setsource.js`): asked of the box when an opposing Pokemon's shown moves change, never waited for.
const setSource = new SetSource();
/** Put on each card what "Their sets" shows (`setSource`), and ask the box for what is not known yet; once its answer
 *  is in, the open decision is drawn again from the same network answer. -> the table's figures, for the rare mark. */
function attachSets(b, mons) {
	return setSource.attach(mons, { hello: box.client ? box.hello : null, place: placeOf(b), name: (id) => decoder.moveName(id),
		call: (body) => box.client.call('/v1/sets', body, SETS_WAIT_MS),
		then: () => queue(b, async () => {
			if (b.basis && b.answer?.id === b.basis.d.id && b.session?.decision?.id === b.basis.d.id) await present(b, b.basis);
		}) });
}

/**
 * The open decision as it is shown, from the network's answer `x` (`present.js`; kept in `b.basis`, so that it can be
 * drawn again from the same answer when the table's answer comes): the panel, the saved game and the marks all read the
 * one object it makes. -> the annotated rows, or null when the decision changed meanwhile.
 */
async function present(b, x) {
	const r = await presentFor({ decoder, x, attach: (mons) => attachSets(b, mons), people: !isOurs(b),
		position: (mons, expected) => calc.position(b.key, b.session, mons, b.edits, expected), stale: () => b.session.decision?.id !== x.d.id });
	if (!r) return null;
	b.basis = x;
	b.answer = r.answer;
	return r.adv;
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
		const ms = Math.round(performance.now() - t);
		// The network's own rows; `net` keeps every row as the network gave it.
		const net = decoder.pick(out, d.frame, b.session.request);
		const x = { d, be, sha256, out, slots, intent, options, forced, ms, net };
		const adv = await present(b, x);
		if (!adv) return;
		b.note = null;
		b.lastWin = out.win_prob[0];           // (kept past the game's end: the estimate a game was left at)
		// what we picked here, kept to set beside what the player then chooses (the "last turn" line): the first row shown,
		// which is the network's first choice among the ones that can happen
		const top = b.answer.pick[0];
		b.mine = { id: d.id, turn: d.frame.turn, top: top ? { token: top.token, label: top.label.replace(/^Switch to /, 'switch to '), p: top.p } : null,
			labels: Object.fromEntries(net.map((r) => [r.token, r.label.replace(/^Switch to /, 'switch to ')])) };
		if (options.length) {
			const probs = modelOnOptions(options, intent);
			b.pred = { id: d.id, turn: d.frame.turn, options, probs };
		} else b.pred = null;
		b.guess = b.guess?.id === d.id ? b.guess : null;
		saver.advice(b.key, factsOf(b), adviceRecord(x, b.answer, asked));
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
	const where = placeOf(b);
	const rec = { at: new Date().toISOString(), battle: b.key, where, turn: p.turn, guess, model_top: topKey(p.probs),
		model_p_actual: p.probs[actual], actual, actual_text: text, options: p.options.map((o) => o.key) };
	const label = (k) => p.options.find((o) => o.key === k)?.label ?? k;
	b.last = { turn: p.turn, ours, theirs: { text, guess: guess && label(guess), guessHit: guess === actual, model: label(rec.model_top),
		modelHit: rec.model_top === actual, modelP: rec.model_p_actual, modelTopP: p.probs[rec.model_top] ?? null } };
	// a demo's or a local game's turns are that game's own count: kept with the battle while it runs, never in the all-time store
	if (where === 'public') {
		records.push(rec);
		await store.add('guesses', rec);
	} else (b.turns ??= []).push(rec);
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

/**
 * The open request's own buttons, as the client draws them (`buttons.js` matches each of Showdown's buttons against
 * this, and draws nothing when one differs): the request's number, its moves by slot, its Pokemon by place.
 */
function controlsOf(s) {
	const r = s.request;
	// ONE request: the one the advice was made for must still be the one that is open. Between a new request and the
	// advice for it the old advice is still the panel's, and it must not be drawn on the new request's buttons.
	if (!r || r.wait || r.teamPreview || s.rqid === null || s.rqid === undefined || s.decision?.frame.rqid !== s.rqid) return null;
	// (`token`: the reader's own name of the action a button plays, when it is one of this decision's legal actions)
	const f = s.decision.frame;
	const legal = new Set(Object.entries(f.tokens).filter(([i]) => f.mask[i] === 1).map(([, t]) => t));
	const moves = r.forceSwitch ? [] : (r.active?.[0]?.moves || []);
	const tokenOf = (t) => (t && legal.has(t) ? t : null);
	return { rqid: s.rqid,
		moves: moves.map((m, k) => ({ n: k + 1, name: String(m.move ?? ''), id: String(m.id ?? ''), disabled: !!m.disabled,
			token: tokenOf(moves.length === 1 && m.id === 'struggle' ? f.tokens[10] : f.tokens[6 + k]) })),
		switches: (r.side?.pokemon || []).map((m, i) => {
			const name = String(m.ident ?? '').replace(/^p[12][a-c]?: /, '');
			return { i, name, species: String(m.details ?? '').split(',')[0], active: !!m.active, token: tokenOf(`switch ${name}`) };
		}) };
}

function view(b, reading = false) {
	const s = b.session;
	const a = b.answer;
	const v = { room: b.room, mine: s?.playing === true && !s.ended && !s.dead, saving: saver.status(b.key), account: s?.name || null, opponent: s?.opponent || null, turn: s?.turn || 0, public: !isOurs(b), simple: b.page.mode?.simple ?? cfg.simple, ours: placeOf(b) !== 'public',
		autoplay: mayAutoplay(b),
		rules: !isOurs(b) && !RULES.accepted(cfg), halt: halt(), tally: tally(placeOf(b) === 'public' ? records : b.turns || []), last: b.last, guessFirst: guessFirst(b), box: box.error, ended: !!s?.ended,
		onButtons: cfg.onButtons !== false, marks: cfg.marks !== false && cfg.saveGames !== false };
	if (s?.dead) return { ...v, status: s.refused ? 'refused' : 'dead', reason: s.dead, detail: s.deadDetail || null };
	if (!s) return { ...v, status: 'reading' };
	// (after the game: how it ended, and whether it is, or can be, marked inconclusive)
	if (s.ended) {
		// (a game marked inconclusive was left, not lost: the winner's line comes back when the mark is taken off)
		// (`game`: the saved game this battle is, for the look-back the panel then offers; null when it was not saved)
		return { ...v, status: 'ended', reason: b.inconclusive ? 'You left this battle.' : endedText(s), end: s.endHow || null, inconclusive: !!b.inconclusive, canMark: s.playing === true && saver.marksAfterEnd(b.key),
			markNote: b.markNote || null, game: s.playing === true ? saver.gameOf(b.key) : null };
	}
	if (s.playing === false) return { ...v, status: 'watching', reason: 'You are watching this battle, not playing it: no advice.' };
	if (s.lost) return { ...v, status: 'offline', reason: s.lostWhy || 'Waiting for the box to answer again.' };
	if (reading || b.busy > 0) return { ...v, status: 'reading' };
	if (!s.decision) return { ...v, status: 'waiting', reason: s.started ? 'Waiting for the next turn.' : 'Waiting for the battle to start.' };
	if (!a || a.id !== s.decision.id) return { ...v, status: b.note ? 'note' : 'reading', reason: b.note };
	const hide = guessFirst(b) && a.options.length > 0 && b.guess?.id !== a.id;
	return { ...v, status: 'ready', id: a.id, model: a.model, backend: a.backend, ms: a.ms, forced: a.forced, win: a.win, team: a.team,
		mons: a.mons, calc: a.calc, chosen: s.choice ? s.choice.text : null, options: a.options, hidden: hide, guess: b.guess?.id === a.id ? b.guess.key : null,
		intent: hide ? null : a.intent, pick: hide ? null : a.pick, held: hide ? null : a.held, usual: hide ? null : a.usual,
		turnedDown: !!s.turnedDown && s.turnedDown.at === a.id, controls: controlsOf(s) };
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
function onEvent(page, ev, seq, watch = false) {
	if (ev.t === 'conn') {
		const first = !page.conns.size;
		page.conns.set(ev.c, { host: ev.host.toLowerCase(), port: ev.port || '', account: null });
		tellStatus(page);
		warm();
		// (a home panel checked before the page had a connection was told no place, so no last game: it checks again now,
		// rather than a minute later. The page asks only if it shows the home panel and is in front.)
		if (first) {
			try {
				page.port.postMessage({ t: 'recheck' });
			} catch { /* the tab has closed */ }
		}
		return;
	}
	const conn = page.conns.get(ev.c);
	if (!conn) return;
	if (ev.t === 'close') return;
	if (ev.t === 'in') {
		const [room, lines] = splitRoom(ev.text);
		if (room) onBattleMessage(page, ev.c, room, lines, seq, ev.at ?? Date.now(), watch);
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
			// The owner's own forfeit. The client closes the room with it ("Close after forfeiting"), and a room that was left is
			// sent nothing more, the result included: when none has come after a moment, the battle is over all the same.
			if (globalThis.Gen3Choice.splitChoice(body)?.cmd === 'forfeit' && s?.playing === true && !s.ended && !s.dead) setTimeout(() => queue(b, () => leftByForfeit(b)), FORFEIT_WAIT_MS);
		});
	}
}

async function leftByForfeit(b) {
	const s = b.session;
	if (!s || !s.forfeited()) return;             // (the server's own result came in the meantime)
	saver.forfeited(b.key, factsOf(b), { at: Date.now() });
	await settle(b);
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
			panel: ['full', 'simple', 'minimised'].includes(m.panel) ? m.panel : 'full', tab: ['visible', 'hidden'].includes(m.tab) ? m.tab : null, guess_first: ['off', 'hidden', 'revealed'].includes(m.guess) ? m.guess : 'off',
			outline: m.outline ?? null });
	},
	/** "Forfeit, mark inconclusive" in Showdown's own forfeit popup (`press.js`): the intent is stored, with the turn and the
	 *  win estimate, and the page is told whether it was. The page presses nothing unless it was. */
	async leave(page, m) {
		const b = [...battles.values()].find((x) => x.page === page && x.room === m.room);
		const s = b?.session;
		let ok = false;
		if (s && s.playing === true && !s.ended && !s.dead) {
			const win = b.answer?.win ?? b.lastWin ?? null;
			ok = await saver.mark(b.key, factsOf(b), { at: Date.now(), on: 'leave', state: 'intent', rqid: s.rqid ?? null, win });
			if (ok) b.leaving = { turn: s.turn, win };
		}
		try {
			page.port.postMessage({ t: 'left', room: m.room, nonce: m.nonce, ok });
		} catch { /* the tab has closed */ }
	},
	/** A mark under one of Showdown's own buttons (`press.js` pressed that button; this saves what the person said of the
	 *  choice): only for the decision that is open, one of its legal actions, and one of the three words. */
	mark(page, m) {
		const b = [...battles.values()].find((x) => x.page === page && x.room === m.room);
		const d = b?.session?.decision;
		if (!d || d.id !== m.id || d.frame.rqid !== m.rqid || !['sure', 'unsure', 'testing'].includes(m.mark)) return;
		if (!Object.entries(d.frame.tokens).some(([i, t]) => d.frame.mask[i] === 1 && t === m.token)) return;
		saver.mark(b.key, factsOf(b), { at: Number(m.at) || Date.now(), on: 'decision', rqid: d.frame.rqid, mark: m.mark, token: m.token });
	},
	/** The after-game panel: the owner sets or removes the mark "inconclusive" on a game that is over. It is set only
	 *  on a game that ended by the owner's own forfeit, timer or disconnect (`health.js` `offers`); any mark can be removed. */
	async gamemark(page, m) {
		const b = [...battles.values()].find((x) => x.page === page && x.room === m.room);
		const s = b?.session;
		if (!s?.ended || s.playing !== true) return;
		const offered = HEALTH.offers(s.endHow);
		if (m.set && !offered) return;
		const ok = await saver.mark(b.key, factsOf(b), { at: Date.now(), on: 'game', mark: 'inconclusive', set: !!m.set, by: 'panel', offered, turn: s.turn, win: b.lastWin ?? null });
		if (ok) b.inconclusive = !!m.set;
		b.markNote = ok ? null : 'The mark could not be saved: this game is no longer held in the add-on.';
		push(b);
	},
	/**
	 * The home panel asks whether everything is good (`checks.js`): a fresh hello, a probe of the save route that writes
	 * nothing, the model, the halt, and the last game saved. Asked by a page that is in front, about once a minute.
	 */
	async health(page, m) {
		let health = null;
		try {
			health = await runChecks({
				version: ADDON, cfg, mode: kind(), now: () => Date.now(),
				hello: () => refreshCatalogue({ quick: true }),
				bases: () => {
					try {
						return sendPiece.bases();
					} catch {
						return [];
					}
				},
				otherBases: () => {
					try {
						return sendOther.bases();
					} catch {
						return [];
					}
				},
				// the page asking: its host (never more of its address), and whether it is one of Showdown's own
				page: { host: page.host ?? null, demo: !!page.mode, showdown: !!page.host && tables.save.hosts.page.includes(page.host) },
				post: (base, path, body) => new Box({ url: base, token: cfg.token, timeoutMs: HEALTH_WAIT_MS }).call(path, body)
					.then(() => ({ ok: true }), (e) => ({ ok: false, code: e.code || 'error', message: e.message })),
				model: async () => {
					const x = await chosenModel();
					return x ? { name: x.name, sha256: x.sha256, best: cfg.model === 'best' } : null;
				},
				kept: () => kept, fetching: () => fetching, saving: () => saver.state(),
				flush: () => Promise.race([saver.flush(), new Promise((r) => setTimeout(r, HEALTH_WAIT_MS))]),
				halt, last: async () => saver.last(await placeWhenKnown(page)),
			});
		} catch (e) {
			console.error(e);
		}
		try {
			if (health) page.port.postMessage({ t: 'health', n: m.n, health });
		} catch { /* the tab has closed */ }
	},
	/** The home panel's last game: the owner sets or removes the mark "inconclusive", by the game's id. The game need not
	 *  be held in memory (`save.js` `markEnded`): this works after the page was reloaded and after the add-on restarted. */
	async lastmark(page, m) {
		const l = await saver.last(await placeWhenKnown(page));
		const offered = HEALTH.offers(l?.end);
		let ok = false;
		if (l && l.game === m.game && (!m.set || offered)) {
			ok = await saver.markEnded(l.game, { at: Date.now(), on: 'game', mark: 'inconclusive', set: !!m.set, by: 'panel', offered, turn: l.turn, win: l.win });
			// (the same game in a battle room that is still open says the same)
			for (const b of battles.values()) {
				if (!ok || saver.gameOf(b.key) !== l.game) continue;
				b.inconclusive = !!m.set;
				b.markNote = null;
				push(b);
			}
		}
		const tell = async () => {
			try {
				page.port.postMessage({ t: 'last', last: await saver.last(placeOfPage(page)), note: ok ? null : 'The mark could not be saved.' });
			} catch { /* the tab has closed */ }
		};
		await tell();
		// (the mark is in this browser's store; once the box has taken it, or has not within a moment, the panel says which)
		if (ok) Promise.race([saver.flush(), new Promise((r) => setTimeout(r, 3 * HEALTH_WAIT_MS))]).then(tell);
	},
	/**
	 * THE LOOK-BACK after a game asks for the game's compact copy (`lookback.js`): by the game's id (the home panel's
	 * last game) or by the room of a battle of this page that is over (the after-game panel). This browser's own copy
	 * is answered at once (it keeps one for its last five games). The box is then asked, once, for what only it has: its
	 * copy when this browser has none (a game saved by an older add-on, or one no longer kept here), and its one question
	 * about the game and its reports, when it has any. A box whose service does not know the route yet is said as that.
	 * Nothing is sent to Showdown, and the box is asked nothing more while the look-back is open.
	 */
	async look(page, m) {
		const tell = (x) => {
			try {
				page.port.postMessage({ t: 'look', n: m.n, ...x });
			} catch { /* the tab has closed */ }
		};
		const from = typeof m.room === 'string' ? [...battles.values()].find((x) => x.page === page && x.room === m.room && x.session?.ended) : null;
		const game = typeof m.game === 'string' && GAME_ID.test(m.game) ? m.game : from ? saver.gameOf(from.key) : null;
		if (!game) {
			tell({ game: null, copy: null, why: 'none' });
			return;
		}
		// (a game that has just ended: its last turn may still be on its way into this browser's store)
		for (let i = 0; i < 20 && !saver.settled(); i++) await new Promise((r) => setTimeout(r, 100));
		// the battle room of THIS game on this page, when it is still open there: Showdown's own picture of it can follow
		const held = [...battles.values()].find((x) => x.page === page && x.session?.ended && saver.gameOf(x.key) === game);
		const last = await saver.last(await placeWhenKnown(page));         // (of this page's own place)
		const about = { game, room: held ? held.room : null, last: last?.game === game, canMark: last?.game === game && !!last.canMark, canNote: await saver.takesAfterEnd(game) };
		const local = await saver.look(game);
		if (local) tell({ ...about, copy: local });
		let r = null;
		let code = cfg.url && cfg.token ? null : 'unset';
		if (!code) {
			try {
				r = await new Box({ url: cfg.url, token: cfg.token, timeoutMs: LOOK_WAIT_MS }).call('/v1/game', { game });
			} catch (e) {
				code = e.code || 'error';
			}
		}
		if (r && r.game === game) {
			const more = Object.fromEntries(['ask', 'luck', 'turns', 'review'].filter((k) => Object.hasOwn(r, k) && r[k] !== null).map((k) => [k, r[k]]));
			if (local) tell({ game, more });
			else if (LOOKBACK.sound(r.lookback)) {
				await saver.keepLook(game, r.lookback);
				tell({ ...about, copy: r.lookback, more });
			} else tell({ ...about, copy: null, why: 'damaged' });
		} else if (!local) tell({ ...about, copy: null, why: { unset: 'no-box', route: 'old-box', no_game: 'no-game', damaged: 'damaged' }[code] || 'box-away' });
	},
	/**
	 * The look-back saves a NOTE of the owner's with the game (README "Saved games", the `note` event): their reason for
	 * a choice, or their answer to the box's question, as typed, in a piece of its own after the game's end. The page is
	 * told whether it is in this browser's store; it then goes to the box as every piece does.
	 */
	async note(page, m) {
		const ev = LOOKBACK.noteEvent({ rqid: m.rqid, turn: m.turn, text: m.text, why: m.why, asked: m.asked });
		let ok = false;
		let why = 'It could not be saved: this is not a note on a choice.';
		if (ev && typeof m.game === 'string' && GAME_ID.test(m.game)) {
			// (nothing shaped like a battle's address is ever stored: said, so that the words are not lost without a word)
			if (/battle-[a-z0-9]+-[0-9]+/.test(JSON.stringify(ev))) why = 'A note cannot hold a battle\'s address (battle-…-123): take that out and save again.';
			else {
				ok = await saver.noteEnded(m.game, { at: Date.now(), ...ev });
				why = ok ? null : 'It could not be saved: this browser no longer holds what it needs of this game, or saving is off.';
			}
		}
		try {
			page.port.postMessage({ t: 'noted', n: m.n, ok, why });
		} catch { /* the tab has closed */ }
	},
	waited(page, m) {
		const b = [...battles.values()].find((x) => x.page === page && x.room === m.room);
		if (b?.session?.decision?.id === m.id) queue(b, () => autoplay(b, true));
	},
	/** "I have read this": the text on screen is accepted by its number, so only a change of the text brings it back. */
	async rulesSeen() {
		const patch = RULES.accept(new Date());
		cfg = { ...cfg, ...patch };
		await store.saveSettings(patch);
		for (const b of battles.values()) push(b);
		tellOptions();
	},
	auto(page, m) {
		page.auto = !!m.on && !!page.mode?.watch;
		page.port.postMessage({ t: 'auto', on: page.auto, why: null });
		if (page.auto) for (const b of battles.values()) if (b.page === page && b.session) queue(b, () => autoplay(b));
	},
};

function onPage(port, said = []) {
	// (`host`: the host of the page itself, from the address Chrome gives for the tab that connected: never more of it)
	const page = { port, conns: new Map(), auto: false, seen: 0, mode: null, host: hostOf(port.sender?.url) };
	pages.add(page);
	port.postMessage({ t: 'split', on: cfg.split !== false });          // (your own ratio between the battle and its log: the setting)
	const hear = (m) => {
		if (m.t === 'ev') {
			if (m.seq <= page.seen) return;
			page.seen = m.seq;
			page.id = m.page;
			onEvent(page, m.ev, m.seq, m.watch === true);
		} else if (m.t in actions) actions[m.t](page, m);
	};
	port.onMessage.addListener(hear);
	said.forEach(hear);
	port.onDisconnect.addListener(() => {
		void chrome.runtime.lastError;       // (a tab that went into the back/forward cache closes its port with an error: read, so not "unchecked")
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
	port.onDisconnect.addListener(() => {
		void chrome.runtime.lastError;
		settingsTabs.delete(port);
	});
	const hear = async (m) => {
		try {
			if (m.t === 'save') {
				await store.saveSettings(m.patch);
				cfg = await store.settings();
				setSaving();
				if ('url' in m.patch || 'token' in m.patch) connectBox();
				if (['onButtons', 'marks', 'saveGames', 'saveOthers'].some((k) => k in m.patch)) for (const b of battles.values()) push(b);
				if ('split' in m.patch) {
					for (const p of pages) {
						try {
							p.port.postMessage({ t: 'split', on: cfg.split !== false });
						} catch { /* the tab has closed */ }
					}
				}
				await refreshCatalogue();
				// (a home panel on screen checks again at once: a corrected address or token turns it green without a reload)
				for (const p of pages) {
					try {
						p.port.postMessage({ t: 'recheck' });
					} catch { /* the tab has closed */ }
				}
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
