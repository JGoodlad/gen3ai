// ONE SMALL GAME for the look-back, recorded by the add-on's own saver (`extension/save.js`), so its events are exactly
// what a saved game holds. It has every kind of choice the look-back words:
//   request 2  (turn 1)  seen, and our pick
//   request 4  (turn 2)  seen, and not our pick; our Pokemon then faints
//   request 5  (turn 2)  the replacement, inside turn 2: not seen (the timer), read from the battle
//   request 7  (turn 3)  seen, with no advice (the box did not answer)
//   request 9  (turn 4)  not seen at all (the battle does not show a choice either); the page was reloaded meanwhile
//   request 11 (turn 5)  the owner forfeits
// and after the end: the game's mark, a reason typed and replaced, an answer to the box's question given and withdrawn.
//
//   node lookback_game.mjs            prints {game, events, lookback}
//   node lookback_game.mjs --write    writes it to ../testdata/lookback_fixture.json
// `lookback.test.mjs` holds the file equal to what this prints and to `Gen3Lookback.copy` of its events; `saved_games_test.py`
// holds the box's `saved_games.lookback` equal to the same file.
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Saver } from '../extension/save.js';

const rules = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url))).save;
export const FIXTURE = new URL('../testdata/lookback_fixture.json', import.meta.url);
export const TOKEN = 'k'.repeat(40);
export const ASK = { id: 'q-turn-4', rqid: 9, text: 'Why did you stay in on turn 4?' };

const INIT = ['|init|battle', '|title|Me vs. Them', '|j|☆Them', '|t:|1798000000', '|player|p1|Me|1|', '|player|p2|Them|2|1500', '|',
	'|switch|p1a: Pert|Swampert, M|100/100', '|switch|p2a: Nick|Skarmory, F|100/100', '|turn|1'];
const request = (rqid, more = {}) => [`|request|${JSON.stringify({ rqid, side: { name: 'Me', pokemon: [{ ident: 'p1: Pert', details: 'Swampert, M', condition: more.forceSwitch ? '0 fnt' : '404/404', active: !more.forceSwitch },
	{ ident: 'p1: Zap', details: 'Zapdos', condition: '321/321' }] },
	...(more.forceSwitch ? { forceSwitch: [true] } : { active: [{ moves: [{ id: 'surf', move: 'Surf' }, { id: 'icebeam', move: 'Ice Beam' }] }] }) })}`];
const MODEL = { id: 'm', name: 'M', sha256: 'f'.repeat(64) };
const row = (token, label, p) => ({ token, label, p, kind: token.split(' ')[0], id: token.startsWith('move ') ? token.slice(5) : null, nick: token.startsWith('switch ') ? token.slice(7) : null });
/** What the panel was drawn from at a decision: the fields the look-back's words read, and a few it only passes on. */
const view = (turn, win, pick, intent, more = {}) => ({ mine: true, turn, simple: false, last: null, guessFirst: false, ended: false, onButtons: true, status: 'ready', model: { name: 'M', id: 'm', best: true, sha256: MODEL.sha256 },
	backend: 'box', ms: 12, forced: false, win, team: { hidden: 5, rows: [] }, mons: [], calc: null, chosen: null, options: [], hidden: false, guess: null, intent, pick, held: { ours: null, theirs: null }, turnedDown: false, controls: null, ...more });

export function memory() {
	const m = new Map();
	return { m, get: async (k) => structuredClone(m.get(k)), put: async (k, v) => void m.set(k, structuredClone(v)), del: async (k) => void m.delete(k), keys: async () => [...m.keys()] };
}
export const eventsOf = (pieces) => pieces.flatMap((p) => p.body.split('\n').filter(Boolean).map((x) => JSON.parse(x)));

/** A saver over `store`; `pieces`: what the box took. */
export function saverOver(store, pieces, now = () => 5000) {
	// (a game on Showdown goes the owner's way; a demo game or one on a server of ours is a test game, saved because the
	// setting is on here: the box, in this file, takes both)
	const take = async (p) => (pieces.push(p), { game: p.game, piece: p.piece, sha256: p.sha256 });
	const saver = new Saver({ rules, store, now, send: take, sendOther: take });
	saver.configure({ on: true, token: TOKEN, others: true });
	return saver;
}

/** Play the game. -> {saver, store, pieces, id}; with `after`, also what follows the end (from a NEW saver over the same store). */
export async function play({ after = true, room = 'battle-gen3ou-77', key = 'b', store = memory(), pieces = [], now = () => 5000, where = 'public' } = {}) {
	const saver = saverOver(store, pieces, now);
	let ended = false;
	const hosts = where === 'public' ? { page: 'play.pokemonshowdown.com', server: 'sim3.psim.us' } : { page: 'box.example', server: 'box.example' };
	const facts = () => ({ side: 'p1', name: 'Me', playing: true, ended, watch: false, server: 'public', where, hosts, room, rated: false, format: 'gen3ou', team: null, backend: 'box',
		versions: { addon: '1.4.0', format: 1 }, settings: {}, model: MODEL });
	let n = 0;
	let t = 100;
	const msg = (lines) => saver.in(key, facts, { page: 'p', pseq: ++n, at: ++t, c: 1, lines });
	const out = (text, token = null) => saver.out(key, facts, { page: 'p', pseq: ++n, at: ++t, c: 1, text, auto: false, token });
	const advice = (rqid, turn, win, pick, tokens) => saver.advice(key, facts, { at: ++t, rqid, status: 'ok', model: MODEL, frame: { b64: 'AAAA', mask: [1], tokens, turn, rqid, n: 1 },
		out: { win_prob: new Float32Array([win]) }, probs: Object.fromEntries(Object.values(tokens).map((k, i) => [k, i ? 0.25 : 0.5])), win, pick, ms: 12 });
	const shown = (rqid, v) => saver.shown(key, facts, { at: ++t, rqid, view: v });
	const MOVES = { 1: 'switch Zap', 6: 'move surf', 7: 'move icebeam' };
	const picks = [row('move surf', 'Surf', 0.5), row('switch Zap', 'Switch to Zapdos (Zap)', 0.25), row('move icebeam', 'Ice Beam', 0.25)];
	const intent = [{ kind: 'move', id: 'spikes', label: 'Spikes', seen: false, p: 0.6 }, { kind: 'move', id: 'drillpeck', label: 'Drill Peck', seen: false, p: 0.3 }];

	// turn 1: seen, and our pick
	msg(INIT);
	msg(request(2));
	advice(2, 1, 0.55, 'move surf', MOVES);
	shown(2, view(1, 0.55, [row('move surf', 'Surf', 0.4), picks[1], picks[2]], intent));          // (an earlier drawing of the same request: not the one a step shows)
	out('/choose move 1|2.0123456789abcdef', 'move surf');
	shown(2, view(1, 0.55, picks, intent, { chosen: 'move 1' }));        // (the panel after the choice: the LAST one of the request)
	msg(['|', '|move|p1a: Pert|Surf|p2a: Nick', '|-damage|p2a: Nick|60/100', '|move|p2a: Nick|Spikes|p1a: Pert', '|-sidestart|p1: Me|Spikes', '|', '|upkeep', '|turn|2']);
	// turn 2: seen, and not our pick; Pert faints
	msg(request(4));
	advice(4, 2, 0.48, 'move surf', MOVES);
	const last2 = { turn: 1, theirs: { text: 'used Spikes', guess: null, guessHit: false, model: 'Spikes', modelHit: true, modelP: 0.6, modelTopP: 0.6 }, ours: { pick: 'Surf', pickP: 0.5, chose: 'Surf', same: true, inferred: false, refused: false } };
	shown(4, view(2, 0.48, picks, intent, { last: last2 }));
	out('/choose move 2|4.0123456789abcdef', 'move icebeam');
	msg(['|', '|move|p1a: Pert|Ice Beam|p2a: Nick', '|-supereffective|p2a: Nick', '|-damage|p2a: Nick|20/100', '|move|p2a: Nick|Drill Peck|p1a: Pert', '|-crit|p1a: Pert', '|-damage|p1a: Pert|0 fnt', '|faint|p1a: Pert']);
	// the replacement, inside turn 2: the timer chose
	msg(request(5, { forceSwitch: true }));
	advice(5, 2, 0.31, 'switch Zap', { 1: 'switch Zap' });
	const last5 = { turn: 2, theirs: { text: 'used Drill Peck', guess: null, guessHit: false, model: 'Spikes', modelHit: false, modelP: 0.3, modelTopP: 0.6 }, ours: { pick: 'Surf', pickP: 0.5, chose: 'Ice Beam', same: false, inferred: false, refused: false } };
	shown(5, view(2, 0.31, [row('switch Zap', 'Switch to Zapdos (Zap)', 1)], null, { forced: true, last: last5 }));
	msg(['|', '|switch|p1a: Zap|Zapdos|100/100', '|-damage|p1a: Zap|88/100|[from] Spikes', '|', '|upkeep', '|turn|3']);
	// turn 3: no advice (the box did not answer), and a choice all the same
	msg(request(7));
	saver.advice(key, facts, { at: ++t, rqid: 7, status: 'unreachable', why: 'the box at http://box.example:9371 did not answer (timeout)' });
	out('/choose move 1|7.0123456789abcdef');
	msg(['|', '|move|p1a: Zap|Thunderbolt|p2a: Nick', '|-damage|p2a: Nick|0 fnt', '|faint|p2a: Nick', '|', '|upkeep']);
	msg(['|', '|switch|p2a: Bliss|Blissey, F|100/100', '|turn|4']);
	// turn 4: not seen at all; the page is reloaded meanwhile (the whole battle comes again)
	msg(request(9));
	advice(9, 4, 0.62, 'move surf', MOVES);
	shown(9, view(4, 0.62, picks, [{ kind: 'move', id: 'softboiled', label: 'Soft-Boiled', seen: false, p: 0.7 }]));
	msg([...INIT, '|', '|move|p1a: Pert|Surf|p2a: Nick', '|turn|4']);
	msg(['|', '|cant|p1a: Zap|par', '|move|p2a: Bliss|Seismic Toss|p1a: Zap', '|-damage|p1a: Zap|64/100', '|', '|upkeep', '|turn|5']);
	// turn 5: the owner forfeits
	msg(request(11));
	advice(11, 5, 0.4, 'move icebeam', MOVES);
	shown(11, view(5, 0.4, [picks[2], picks[0], picks[1]], intent));
	out('/forfeit');
	ended = true;
	msg(['|', '|-message|Me forfeited.', '|', '|win|Them']);
	await saver.games.get(key).chain;
	await saver.flush();
	const id = pieces[0].game;
	if (!after) return { saver, store, pieces, id };

	// after the end, from the stored record alone (a new saver over the same store: the add-on restarted)
	const next = saverOver(store, pieces, now);
	await next.ready;
	const said = [
		await next.markEnded(id, { at: 201, on: 'game', mark: 'inconclusive', set: true, by: 'panel', offered: 'forfeit', turn: 5, win: 0.4 }),
		await next.noteEnded(id, { at: 202, on: 'decision', rqid: 4, turn: 2, text: 'I wanted the freeze', why: 'reason' }),
		await next.noteEnded(id, { at: 203, on: 'decision', rqid: 4, turn: 2, text: 'Ice Beam for the freeze: Surf does not KO either', why: 'reason' }),
		await next.noteEnded(id, { at: 204, on: 'decision', rqid: 9, turn: 4, text: 'I was away from the screen', why: 'answer', asked: { id: ASK.id, text: ASK.text } }),
		await next.noteEnded(id, { at: 205, on: 'decision', rqid: 9, turn: 4, text: '', why: 'answer', asked: { id: ASK.id, text: ASK.text } }),
	];
	await next.flush();
	return { saver: next, store, pieces, id, said };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
	await import('../extension/lookback.js');
	const g = await play();
	const events = eventsOf(g.pieces);
	const text = `${JSON.stringify({ about: 'One small saved game and its look-back copy: js_tests/lookback_game.mjs makes it (--write); extension/lookback.js copy() and saved_games.lookback() must both give "lookback" from "events".',
		game: g.id, events, lookback: globalThis.Gen3Lookback.copy(events, g.id) }, null, '\t')}\n`;
	if (process.argv.includes('--write')) fs.writeFileSync(FIXTURE, text);
	else process.stdout.write(text);
}
