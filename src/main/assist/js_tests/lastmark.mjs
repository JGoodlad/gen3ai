// The home panel's mark on the last game, from the browser's side: one short game recorded by the add-on's saver, the
// add-on "restarted" (a new Saver over the same store, nothing in memory), the mark set from the stored record, a
// second restart, the mark removed. Prints every piece that left for the box, in order, and how many there were at
// each stage: `saved_games_test.py` gives them to the box's own saver and reads the game back (its chain verified).
import fs from 'node:fs';
import { Saver } from '../extension/save.js';

const rules = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url))).save;
const TOKEN = 'k'.repeat(40);
const store = new Map();
const mem = { get: async (k) => structuredClone(store.get(k)), put: async (k, v) => void store.set(k, structuredClone(v)), del: async (k) => void store.delete(k), keys: async () => [...store.keys()] };
const pieces = [];
let clock = 1_798_000_000_000;
const start = () => {
	const saver = new Saver({ rules, store: mem, now: () => ++clock, send: async (p) => (pieces.push(p), { game: p.game, piece: p.piece, sha256: p.sha256 }) });
	saver.configure({ on: true, token: TOKEN });
	return saver;
};
const facts = (more = {}) => () => ({ side: 'p1', name: 'Us Two', playing: true, ended: false, watch: false, server: 'public', where: 'public', hosts: { page: 'play.pokemonshowdown.com', server: 'sim3.psim.us' }, room: 'battle-gen3ou-77', rated: false,
	format: 'gen3ou', team: null, backend: 'box', versions: { addon: 'test' }, settings: {}, ...more });

// one game: it starts, a decision is advised, and the owner forfeits
let saver = start();
saver.in('b', facts(), { page: 'p', pseq: 1, at: 1, c: 1, lines: ['|init|battle', '|title|Us Two vs. Them', '|j|☆Them', '|t:|1798000000', '|player|p1|Us Two|102|1500', '|player|p2|Them|2|1480', '|',
	'|switch|p1a: Bob|Swampert, M|100/100', '|switch|p2a: Nick|Skarmory, F|100/100', '|turn|1'] });
saver.in('b', facts(), { page: 'p', pseq: 2, at: 2, c: 1, lines: [`|request|${JSON.stringify({ rqid: 2, active: [{}], side: { name: 'Us Two' } })}`] });
saver.advice('b', facts(), { at: 3, rqid: 2, status: 'ok', model: { id: 'm', name: 'M', sha256: 'f'.repeat(64) }, frame: { b64: 'AAAA', mask: [1], tokens: {}, turn: 1, rqid: 2, n: 1 },
	out: { win_prob: new Float32Array([0.25]) }, probs: {}, win: 0.25, pick: null, ms: 1 });
saver.out('b', facts(), { page: 'p', pseq: 3, at: 4, c: 1, text: '/forfeit', auto: false, token: null });
saver.in('b', facts({ ended: true }), { page: 'p', pseq: 4, at: 5, c: 1, lines: ['|', '|-message|Us Two forfeited.', '|', '|win|Them'] });
await saver.games.get('b').chain;
await saver.flush();
const stages = { ended: pieces.length };
const ended = await saver.last();

// the add-on restarts; the home panel sets the mark by the game's id
saver = start();
await saver.ready;
const afterRestart = await saver.last();
const set = await saver.markEnded(afterRestart.game, { at: 6, on: 'game', mark: 'inconclusive', set: true, by: 'panel', offered: 'forfeit', turn: afterRestart.turn, win: afterRestart.win });
await saver.flush();
stages.set = pieces.length;
const marked = await saver.last();

// it restarts once more; the mark is removed
saver = start();
await saver.ready;
const removed = await saver.markEnded(marked.game, { at: 7, on: 'game', mark: 'inconclusive', set: false, by: 'panel', offered: 'forfeit', turn: marked.turn, win: marked.win });
await saver.flush();
stages.removed = pieces.length;
console.log(JSON.stringify({ pieces, stages, ok: [set, removed], last: [ended, afterRestart, marked, await saver.last()], held: [...store.keys()].filter((k) => k.startsWith('piece:') || k.startsWith('open:')), token: TOKEN }));
