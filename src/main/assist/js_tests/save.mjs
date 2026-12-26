// Saving a game, end to end without a browser: `node save.mjs READER.wasm DATA_DIR`.
// One scripted battle is played in Showdown's own simulator THREE times, the same but for the other player's name and
// the nicknames they typed, and each is recorded by the add-on's saver (`extension/save.js`) into a store in memory:
//   hostile  the other player is called like a species that is on our team and like a part of our own name; their
//            Pokemon are called like a move, like a part of our name, like an identity of ours, and with regex characters
//   plain    the other player is "Zed" and typed no nicknames
//   marked   a name and nicknames that occur nowhere else, to search the stored bytes for
// What is stored must be the SAME BYTES for hostile and plain (so nothing stored depends on who the other player was),
// must not hold a marked string or the room's id anywhere, and must read to the same frames as the lines it came from.
// Prints one JSON object: the checks, and the pieces as the box would be sent them (`extension_test.py` sends them).
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadReader } from '../extension/reader.js';
import { Saver } from '../extension/save.js';

const [wasm, data] = process.argv.slice(2);
const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const ps = path.resolve(process.env.SHOWDOWN || path.join(here, '../../../../deps/pokemon-showdown'));
const { BattleStream, getPlayerStreams } = require(path.join(ps, 'dist/sim/battle-stream'));
const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));

const ROOM = 'battle-gen3ou-1234567890';
const TOKEN = 't'.repeat(40);
const US = 'Tyranitar Fan';
const OURS = 'Swampert||leftovers|torrent|earthquake,icebeam,toxic,protect|Relaxed|252,,216,,40,|||||]Skarmory||leftovers|keeneye|spikes,drillpeck,roar,toxic|Impish|252,,252,,4,|||||]'
	+ 'Tyranitar||leftovers|sandstream|rockslide,crunch,earthquake,pursuit|Adamant|252,252,,,4,|||||';
const theirs = ([a, b, c, d]) => `${a}|Vaporeon|leftovers|waterabsorb|wish,surf,protect,toxic|Bold|252,,252,,4,|||||]${b}|Magneton|leftovers|magnetpull|substitute,thunderbolt,hiddenpowerice,toxic|Timid|4,,,252,,252||,2,,30,,|||]`
	+ `${c}|Skarmory|leftovers|keeneye|spikes,drillpeck,roar,toxic|Impish|252,,252,,4,|||||]${d}|Celebi|leftovers|naturalcure|healbell,batonpass,leechseed,recover|Bold|252,,252,,4,|||||`;
const NAMINGS = {
	hostile: { name: 'Tyranitar', nicks: ['Earthquake', '(.*)+$', 'p1a: Zapdos', 'Fan'] },
	plain: { name: 'Zed', nicks: ['', '', '', ''] },
	marked: { name: 'Qq(x)+.*Zz', nicks: ['Wwisher', 'Mmagnet[^a]', 'Ssteelbird', 'Oonion*'] },
};
// (our choice as the client sends it, what the other side does) per turn; `undo` and `bad` are sent before the choice
const TURNS = [
	{ mine: 'move 3', theirs: 'move 1' },                          // our Toxic; their Wish
	{ mine: 'switch 2', theirs: 'move 3', undo: 'move 1' },        // a choice taken back; their Protect; the Wish heals ([wisher])
	{ mine: 'move 1', theirs: 'switch 4' },                        // our Spikes on their side (a side identity); they switch
	{ mine: 'move 4', theirs: 'move 1', bad: 'move 9' },           // a refused choice; their Heal Bell (an identity with no position)
	{ mine: 'move 3', theirs: 'move 3' },                          // our Roar drags one of theirs in
	{ mine: 'move 2', theirs: 'move 1' },
	{ mine: 'move 2', theirs: 'move 1', unseen: true },             // a choice the page never sent (the timer's): read from the battle, and marked
];

const tick = () => new Promise((r) => setTimeout(r, 0));

/** Play the script; -> the page's events in order: {in: lines} | {out: text, sim: what the simulator is told}. */
async function play({ name, nicks }) {
	const streams = getPlayerStreams(new BattleStream());
	const events = [];
	const fresh = [];
	let asked = 0;
	// (a server numbers its requests, and its clock lines differ from run to run: here they are fixed)
	const asServed = (ln) => {
		if (ln.startsWith('|t:|')) return '|t:|1798000000';
		if (!ln.startsWith('|request|{')) return ln;
		return `|request|${JSON.stringify({ ...JSON.parse(ln.slice(9)), rqid: (asked += 2) })}`;
	};
	(async () => {
		for await (const chunk of streams.p1) fresh.push(chunk.split('\n').map(asServed));
	})();
	const settle = async () => {
		for (let i = 0; i < 6; i++) await tick();
		for (const m of fresh.splice(0)) events.push({ in: m });
	};
	streams.omniscient.write(`>start ${JSON.stringify({ formatid: 'gen3ou', seed: [5, 6, 7, 8] })}`);
	streams.omniscient.write(`>player p1 ${JSON.stringify({ name: US, team: OURS })}`);
	streams.omniscient.write(`>player p2 ${JSON.stringify({ name, team: theirs(nicks) })}`);
	await settle();
	// what a server puts around the battle: the room's first lines, a join, chat, the timer, a rating line, a line of a newer protocol
	events[0].in.unshift('|init|battle', `|title|${US} vs. ${name}`, `|j|☆${US}`, `|j|☆${name}`);
	events.splice(1, 0, { in: [`|c|☆${name}|gl hf ${US}`, `${name} is typing in the chat without a pipe`, `|inactive|${name} has 30 seconds left.`, '|somethingnew|a line of a protocol newer than ours'] });
	const rqid = () => JSON.parse(events.findLast((e) => e.in?.some((ln) => ln.startsWith('|request|'))).in.find((ln) => ln.startsWith('|request|')).slice(9)).rqid;
	for (const t of TURNS) {
		if (t.undo) events.push({ out: `/choose ${t.undo}|${rqid()}` }, { out: '/undo' });
		if (t.bad) {
			events.push({ out: `/choose ${t.bad}|${rqid()}` });
			streams.omniscient.write(`>p1 ${t.bad}`);
			await settle();
		}
		if (t.unseen) events.push({ sim: t.mine });
		else events.push({ out: `/choose ${t.mine}|${rqid()}`, sim: t.mine });
		streams.omniscient.write(`>p1 ${t.mine}`);
		streams.omniscient.write(`>p2 ${t.theirs}`);
		await settle();
	}
	streams.omniscient.write('>forcewin p1');
	await settle();
	const last = events.findLast((e) => e.in?.some((ln) => ln.startsWith('|win|')));
	last.in.splice(last.in.findIndex((ln) => ln.startsWith('|win|')), 0, `|-message|${name} forfeited.`);
	last.in.push(`|raw|${name}'s rating: 1500 &rarr; <strong>1475</strong>`, `|l|☆${name}`);
	return events;
}

const memory = () => {
	const m = new Map();
	return { m, get: async (k) => structuredClone(m.get(k)), put: async (k, v) => void m.set(k, structuredClone(v)), del: async (k) => void m.delete(k), keys: async () => [...m.keys()] };
};

/** The token the reader names a choice by, from the request it answers. */
function tokenOf(choice, request) {
	const [what, n] = choice.split(' ');
	if (what === 'move') return `move ${request.active[0].moves[Number(n) - 1]?.id}`;
	return `switch ${request.side.pokemon[Number(n) - 1].details.split(',')[0]}`;
}

/** The tokens of a frame for this request, as the reader gives them: action index -> token. */
function tokensOf(request) {
	const out = {};
	(request.side.pokemon || []).forEach((p, i) => {
		if (!p.active && !p.condition.endsWith(' fnt')) out[i] = `switch ${p.ident.replace(/^p[12]: /, '')}`;
	});
	(request.active?.[0]?.moves || []).forEach((m, i) => {
		out[6 + i] = `move ${m.id}`;
	});
	return out;
}

/** Record one playthrough; -> {store: what this browser holds while the box is away, pieces: what the box is sent, events}. */
async function record(events) {
	const store = memory();
	const pieces = [];
	let boxUp = false;
	const saver = new Saver({ rules: tables.save, store, now: () => 1798000000000, send: async (p) => {
		if (!boxUp) throw Object.assign(new Error('the box is away'), { code: 'network' });
		pieces.push(p);
		return { game: p.game, piece: p.piece, sha256: p.sha256 };
	} });
	saver.configure({ on: true, token: TOKEN });
	const session = { side: null, name: null, playing: null, ended: false };
	const info = () => ({ ...session, watch: false, server: 'public', where: 'public', hosts: { page: 'play.pokemonshowdown.com', server: 'sim3.psim.us' }, room: ROOM, rated: true, format: 'gen3ou', team: OURS, backend: 'browser',
		versions: { addon: 'test' }, settings: { simple: false, guess_first: false } });
	let at = 1798000000000;
	let pseq = 0;
	let request = null;
	for (const ev of events) {
		at += 1000;
		if (ev.in) {
			saver.in('b', info, { page: 'page-1', pseq: ++pseq, at, c: 1, lines: ev.in });
			// (the session reads the message after the saver was told of it, as in the add-on)
			if (ev.in.some((ln) => ln.startsWith('|player|p1|'))) Object.assign(session, { side: 'p1', name: US, playing: true });
			if (ev.in.some((ln) => ln.startsWith('|win|'))) session.ended = true;
			const rq = ev.in.find((ln) => ln.startsWith('|request|'));
			if (rq) {
				request = JSON.parse(rq.slice(9));
				if (!request.wait) {
					saver.advice('b', info, { at: at + 50, rqid: request.rqid, status: 'ok', why: null, model: { id: 'm', name: 'M', sha256: 'f'.repeat(64) },
						frame: { b64: 'AAAA', mask: [1, 1], tokens: tokensOf(request), turn: 1, rqid: request.rqid, n: 1 }, out: { win_prob: new Float32Array([0.5]), logp: new Float32Array([-1, -2]) },
						probs: { 'move toxic': 0.6 }, win: 0.5, pick: 'move toxic', ms: 12 });
					saver.screen('b', info, { at: at + 60, rqid: request.rqid, pick_visible: true, panel: 'full', tab: 'visible', guess_first: 'off' });
				}
			}
			saver.poke('b', info);
		} else if (ev.out) {
			// (no token is handed over: the saver names each choice itself, from the request and the frame's tokens)
			saver.out('b', info, { page: 'page-1', pseq: ++pseq, at, c: 1, text: ev.out, auto: false, token: null });
		}
	}
	await saver.games.get('b').chain;
	await saver.flush();
	const held = JSON.stringify([...store.m.entries()].sort());
	const settledAway = saver.settled();
	boxUp = true;
	await saver.flush();
	return { held, pieces, left: [...store.m.keys()], settledAway, status: saver.status('b') };
}

/** The frames the reader gives for these writes (each: the battle lines of one message) and our choices. */
async function frames(open, writes) {
	const r = await open({ side: 'p1', name: US, team: OURS }, []);
	const out = [];
	const skip = new Set(tables.room_skip);
	for (const w of writes) {
		if (w.choose) {
			await r.choose(w.choose);
			continue;
		}
		const lines = w.lines.filter((ln) => ln !== '' && ln.startsWith('|') && !skip.has(ln.split('|')[1]) && ln.split('|')[1] !== 'somethingnew');
		if (!lines.length) continue;
		const { frame } = await r.feed(lines);
		if (frame) out.push(frame);
	}
	await r.close();
	return out;
}

const runs = {};
for (const [k, naming] of Object.entries(NAMINGS)) {
	const events = await play(naming);
	runs[k] = { events, ...(await record(events)) };
}
const checks = {};
const bytes = (r) => r.held + JSON.stringify(r.pieces);
checks.same_bytes_whoever_they_were = runs.hostile.held === runs.plain.held && JSON.stringify(runs.hostile.pieces) === JSON.stringify(runs.plain.pieces);
const marks = [NAMINGS.marked.name, ...NAMINGS.marked.nicks, ROOM, ROOM.replace('battle-', ''), '1234567890'];
checks.marked_strings_stored = marks.filter((m) => bytes(runs.marked).includes(m) || bytes(runs.marked).toLowerCase().includes(m.toLowerCase()));
checks.hostile_strings_stored = ['(.*)+$', 'p1a: Zapdos', 'Zapdos', 'p2a: Fan', 'p2a: Earthquake', 'p2: Tyranitar', '|player|p2|Tyranitar', 'wisher] Earthquake', 'gl hf', 'typing in the chat', 'seconds left', 'rating']
	.filter((m) => bytes(runs.hostile).includes(m));
// every piece left the browser's store once the box had it, and only then
// (what stays of a finished game the box has: its small record, and its look-back copy, which is in `held` above and so
// under the same checks: the same bytes whoever the other player was, and none of the marked strings)
checks.left_after_the_box_answered = runs.hostile.left.filter((k) => !k.startsWith('done:') && !k.startsWith('look:'));
checks.look_back_copy_kept = runs.hostile.left.filter((k) => k.startsWith('look:')).length;
checks.settled_with_the_box_away = runs.hostile.settledAway;
checks.status = runs.hostile.status;
// what the saved game holds
const saved = runs.hostile.pieces.flatMap((p) => p.body.split('\n').filter(Boolean).map((ln) => JSON.parse(ln)));
const kinds = (k) => saved.filter((e) => e.k === k);
checks.seq_runs_on = saved.every((e, i) => e.seq === i);
checks.pieces = runs.hostile.pieces.map((p) => [p.piece, p.turn]);
checks.dropped = kinds('in').flatMap((e) => e.dropped || []).map((d) => d.kind).sort().join(' ');
checks.divider_kept = kinds('in').some((e) => e.lines.includes('|'));
checks.decisions = kinds('decision').map((d) => ({ turn: d.turn, choices: d.choices.map((c) => `${c.text} ${c.outcome}`), seen: d.seen, final: d.final, inferred: d.inferred, agreed: d.agreed,
	agreed_inferred: d.agreed_inferred, ms: d.pick_visible_ms_before_choice }));
checks.end = kinds('end')[0] || null;
checks.head = kinds('head').map((h) => ({ ...h, team: !!h.team }));
checks.kept = {
	player: kinds('in').flatMap((e) => e.lines).filter((ln) => ln.startsWith('|player|')),
	title: kinds('in').flatMap((e) => e.lines).find((ln) => ln.startsWith('|title|')),
	side: kinds('in').flatMap((e) => e.lines).find((ln) => ln.startsWith('|-sidestart|')),
	wisher: kinds('in').flatMap((e) => e.lines).find((ln) => ln.includes('[wisher]')),
	benched: kinds('in').flatMap((e) => e.lines).filter((ln) => /\|p2: /.test(ln) && !ln.startsWith('|-side')),
	forfeit: kinds('in').flatMap((e) => e.lines).find((ln) => ln.startsWith('|-message|')),
	win: kinds('in').flatMap((e) => e.lines).find((ln) => ln.startsWith('|win|')),
	error: kinds('in').flatMap((e) => e.lines).find((ln) => ln.startsWith('|error|')),
	drag: kinds('in').flatMap((e) => e.lines).find((ln) => ln.startsWith('|drag|')),
};
// the reader on the lines as they came, and on the lines as they were saved: the same frames
const open = await loadReader(fs.readFileSync(wasm), Object.fromEntries(tables.reader_data.map((n) => [n, new Uint8Array(fs.readFileSync(path.join(data, n)))])));
const choices = (events) => {
	let request = null;
	const out = [];
	for (const ev of events) {
		if (ev.in) {
			const rq = ev.in.find((ln) => ln.startsWith('|request|'));
			if (rq) request = JSON.parse(rq.slice(9));
			out.push({ lines: ev.in });
		} else if (ev.sim) out.push({ choose: tokenOf(ev.sim, request) });
	}
	return out;
};
const original = await frames(open, choices(runs.hostile.events));
// (the saved game alone says what to tell the reader: each decision's final choice, or the one read from the battle, after its request)
const told = new Map(kinds('decision').map((d) => [d.request_seq, d.final ?? d.inferred]));
const replayed = await frames(open, saved.filter((e) => e.k === 'in').flatMap((e) => (told.get(e.seq) ? [{ lines: e.lines }, { choose: told.get(e.seq) }] : [{ lines: e.lines }])));
checks.frames = original.length;
checks.same_frames_from_the_saved_lines = original.length >= TURNS.length && JSON.stringify(original) === JSON.stringify(replayed);
console.log(JSON.stringify({ checks, pieces: runs.hostile.pieces, plain: runs.plain.pieces, marked: runs.marked.pieces, marks, token: TOKEN, room: ROOM }));
