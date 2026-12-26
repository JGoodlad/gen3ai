// The owner's own games, saved turn by turn: this browser's store first, then the box.
//
// What is saved and in what shape is `../saved_games.py` (the box's half) and the README's "Saved games". Three rules
// shape this file:
//   - the other player's name and typed nicknames are replaced BEFORE anything is stored (`Redactor`), and the room's
//     id is never stored at all (a game's id is a keyed hash of it);
//   - a piece leaves this browser's store only when the box answers with the same sha256;
//   - nothing here can delay or stop advice: every entry point returns at once and never throws, and the work runs on
//     a chain of its own.
// The rules (which lines are kept) are `tables.json`'s `save`, written by `saved_games.rules()`.

import './choice.js';
import './lookback.js';
import { choiceToken, inferChoice, inferredToken } from './session.js';

const { splitChoice } = globalThis.Gen3Choice;
const LOOK = globalThis.Gen3Lookback;                 // the look-back copy of a finished game (`lookback.js`)

const IDENT = /^(\[of\] )?(p[12])([a-c]?): (.*)$/;
const enc = new TextEncoder();
const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');
export const sha256 = async (text) => hex(await crypto.subtle.digest('SHA-256', enc.encode(text)));
const size = (text) => enc.encode(text).length;

/** The first twelve digits of a game's id: its room, keyed by the box's token (`saved_games.room_key`). */
export async function roomKey(token, server, room) {
	const key = await crypto.subtle.importKey('raw', enc.encode(token), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
	return hex(await crypto.subtle.sign('HMAC', key, enc.encode(`gen3ai room|${server}|${room}`))).slice(0, 12);
}

/** A game's id: the same after a reload, a browser restart or a reinstall, and never the room's own id. */
export async function gameId(token, server, room, t0) {
	const k = await roomKey(token, server, room);
	return k + (await sha256(`${k}|${t0}`)).slice(0, 8);
}

/** A typed array as the saved game holds it. */
export function packArray(a) {
	const dtype = a instanceof Float32Array ? 'f4' : a instanceof Int32Array ? 'i4' : a instanceof BigInt64Array ? 'i8' : a instanceof Uint8Array ? 'u1' : a instanceof Float64Array ? 'f8' : null;
	if (!dtype) return { dtype: 'json', n: a.length, values: Array.from(a, Number) };
	const bytes = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
	let s = '';
	for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
	return { dtype, n: a.length, b64: btoa(s) };
}

/**
 * One battle's lines with the other player taken out. `side` / `name`: the owner's seat and name.
 * A kept line comes back as a string; a line that is not kept as `{kind}`.
 */
export class Redactor {
	constructor(rules, side, name) {
		Object.assign(this, { rules, side, name, opp: null, nick: new Map() });
		this.keep = new Set(rules.keep);
		this.verbatim = new Set(rules.verbatim);
		this.sides = new Set(rules.side_idents);
	}

	/** What a message teaches: the other player's name, and which species each of their nicknames is. */
	learn(lines) {
		for (const ln of lines) {
			if (!ln.startsWith('|')) continue;
			const f = ln.split('|');
			if (f[1] === 'player' && f[2] !== this.side && f[3]) this.opp = f[3];
			else if (f[1] === 'switch' || f[1] === 'drag' || f[1] === 'replace') {
				const m = IDENT.exec(f[2] || '');
				const species = (f[3] || '').split(',')[0].trim();
				if (m && m[2] !== this.side && species) this.nick.set(m[4], /[|:]/.test(species) ? `Pokemon ${this.nick.size + 1}` : species);
			}
		}
	}

	line(ln) {
		if (!ln.startsWith('|')) return { kind: 'chat' };
		const f = ln.split('|');
		const kw = f[1];
		const a = f.slice(2);
		if (Object.hasOwn(this.rules.drop, kw)) return { kind: this.rules.drop[kw] };
		if (!this.keep.has(kw)) return /^-?[a-z:]{1,24}$/.test(kw) ? { kind: 'unknown', keyword: kw } : { kind: 'unknown' };
		if (this.verbatim.has(kw)) return ln;
		const O = this.rules.opponent;
		if (kw === 'player') {
			if (a[0] === this.side || !a[1]) return ln;
			return `|player|${a[0]}|${O}|1|${/^[0-9]+$/.test(a[3] || '') ? a[3] : ''}`;
		}
		if (kw === 'win') return a[0] === this.name ? ln : `|win|${O}`;
		if (kw === 'title') return `|title|${this.side === 'p1' ? `${this.name} vs. ${O}` : `${O} vs. ${this.name}`}`;
		if (kw === 'rated') return a.length && a.join('|') ? '|rated|' : ln;
		if (kw === '-message' || kw === 'message') {
			const text = a.join('|');
			for (const m of this.rules.messages) {
				if (text === this.name + m) return ln;
				if (this.opp !== null && text === this.opp + m) return `|${kw}|${O}${m}`;
			}
			return { kind: 'text' };
		}
		if (kw === 'error') return this.rules.errors.some((e) => a.join('|').startsWith(e)) ? ln : { kind: 'text' };
		// a structured line: every identity of the other seat, wherever it stands
		let theirs = false;
		const out = [];
		for (let i = 0; i < a.length; i++) {
			const x = a[i];
			const m = IDENT.exec(x);
			if (!m) {
				if (x.startsWith('[wisher] ') && theirs) {
					const sp = this.nick.get(x.slice(9));
					if (!sp) return { kind: 'name' };
					out.push(`[wisher] ${sp}`);
				} else out.push(x);
				continue;
			}
			if (i === 0) theirs = m[2] !== this.side;
			if (m[2] === this.side) out.push(x);
			else if (this.sides.has(kw) && !m[3]) out.push(`${m[1] || ''}${m[2]}: ${O}`);
			else {
				const sp = this.nick.get(m[4]);
				if (!sp) return { kind: 'name' };
				out.push(`${m[1] || ''}${m[2]}${m[3]}: ${sp}`);
			}
		}
		return ['', kw, ...out].join('|');
	}

	/** One server message -> {lines: the kept ones in order, n: how many it had, dropped: [{at, kind}]}. */
	message(lines) {
		this.learn(lines);
		const kept = [];
		const dropped = [];
		lines.forEach((ln, at) => {
			const r = this.line(ln);
			if (typeof r === 'string') kept.push(r);
			else dropped.push({ at, ...r });
		});
		return { lines: kept, n: lines.length, dropped };
	}
}

/** How many battles are still going in an open tab. Unsure counts as going: one still being read, waiting for the box,
 *  only watched, or whose reader was refused. Only a battle that has ended, or whose tab is gone, does not count. */
export const liveCount = (battles, pages) => [...battles].filter((b) => pages.has(b.page) && !b.session?.ended).length;

const ROOM_ID = /battle-[a-z0-9]+-[0-9]+/;
const pad = (k) => String(k).padStart(6, '0');
// what the panel and the tab can be at a `screen` event; anything else handed over is written as null, never as it came
const PANELS = ['full', 'simple', 'minimised'];
const TABS = ['visible', 'hidden'];
const oneOf = (x, words) => (words.includes(x) ? x : null);
/**
 * What was drawn on the client's own buttons (`buttons.js`), as a saved game keeps it:
 *   null    the page did not say (an add-on before 1.3.0)
 *   false   nothing was drawn
 *   {pick, dashed, ranks: [[token, rank, dashed]]}   the ring was on `pick` (null: on none), dashed or not; each rank
 *           shown, with its token as the advice names it
 */
export function outlineOf(o) {
	if (o === false) return false;
	if (!o || typeof o !== 'object' || !Array.isArray(o.ranks)) return null;
	const token = (t) => (typeof t === 'string' && t.length <= 60 ? t : null);
	return { pick: token(o.pick), dashed: o.dashed === true,
		ranks: o.ranks.slice(0, 3).filter((r) => Array.isArray(r) && token(r[0]) && [1, 2, 3].includes(r[1])).map((r) => [r[0], r[1], r[2] === true]) };
}
const IDLE_MS = 10 * 60 * 1000;
const KEEP_OPEN_MS = 7 * 24 * 3600 * 1000;
const KEEP_DONE_MS = 30 * 24 * 3600 * 1000;
const KEEP_LOOKS = 5;                 // how many finished games OF ONE PLACE keep their look-back copy in this browser
/** ... and how many bytes those of one place may take together (a copy is about 40 KB a choice: 2 to 4 MB for a long
 *  game). The copies are a store of their own: they are never counted against the room kept for the pieces of the
 *  owner's games that the box has not taken yet (`cap`, `pending`). */
const LOOKS_BYTES = 12 << 20;
// what may follow a game's end, each in a piece of its own: the owner's marks, and their typed notes (the look-back)
const AFTER_END = new Set(['mark', 'note']);

/**
 * store: {get(key), put(key, value), del(key), keys()} over this add-on's own storage (nothing else is kept there).
 * send:  async (piece) => the box's answer {game, piece, sha256}; throws {code, message} (`network` = try again later).
 */
export class Saver {
	constructor({ rules, store, send, now = () => Date.now(), cap = 64 << 20, onChange = () => {} }) {
		Object.assign(this, { rules, store, send, now, cap, onChange });
		this.games = new Map();      // battle key -> its recorder
		this.on = false;
		this.token = '';
		this.pending = 0;            // bytes held here that the box has not confirmed
		this.busy = 0;               // steps not yet stored
		this.stuck = new Map();      // game id -> why the box will not take its pieces
		this.box = null;             // why the box is not answering, or null
		this.failed = null;          // why this browser's own store failed
		this.sent = new Map();       // game id -> the last turn the box confirmed
		this.left = new Map();       // game id -> how many of its pieces wait here for the box
		this.after = new Map();      // game id -> a finished game of an earlier run of the add-on, opened again for a mark (`markEnded`)
		this.tail = null;            // the chain those marks are written on
		this.ready = this.count();
	}

	configure({ on, token }) {
		this.on = !!on && !!token;
		this.token = token || '';
		if (!this.on) {
			this.games.clear();
			this.after.clear();
		}
	}

	async count() {
		try {
			let n = 0;
			for (const key of await this.store.keys()) {
				if (!key.startsWith('piece:') && !key.startsWith('open:')) continue;
				const v = await this.store.get(key);
				n += v?.bytes || 0;
				if (key.startsWith('piece:')) this.bump(key.split(':')[1], 1);
			}
			this.pending = n;
		} catch (e) {
			this.failed = e.message;
		}
	}

	tell(key) {
		try {
			this.onChange(key);
		} catch { /* whoever listens is not our concern */ }
	}

	bump(game, by) {
		const n = (this.left.get(game) || 0) + by;
		if (n > 0) this.left.set(game, n);
		else this.left.delete(game);
	}

	// ------------------------------------------------------------------------------------------ what the core says
	/** A server message for a battle room: {page, pseq, at, c, lines}. `info()` says whose battle it is, when asked. */
	in(key, info, m) { this.add(key, info, { k: 'in', ...m }); }

	/** What the client sent to the room: {page, pseq, at, c, text, auto, token}. */
	out(key, info, m) { this.add(key, info, { k: 'out', ...m }); }

	/** The add-on's answer for a request, or that it has none: {at, rqid, status, why, model, frame, out, probs, win, pick, ms}. */
	advice(key, info, m) { this.add(key, info, { k: 'advice', ...m }); }

	/** What the panel is drawn from for the open decision: {at, rqid, view}. Said at every draw; saved when it changed. */
	shown(key, info, m) { this.add(key, info, { k: 'shown', ...m }); }

	/** Whether our pick can be seen right now, and why not: {at, rqid, pick_visible, panel, tab, guess_first}. */
	screen(key, info, m) { this.add(key, info, { k: 'screen', ...m }); }

	/**
	 * A mark of the owner's (README "Saved games", the `mark` event): {at, on: 'leave' | 'game' | 'decision', …its fields}.
	 * During the game it is one more event of the open piece; after the game's end it is a piece of its own, chained on
	 * the last one (the box takes pieces after an end). Resolves true once it is in this browser's store, false when it
	 * could not be saved (saving is off, the game is not being recorded, the store failed, or nothing came of it within
	 * `waitMs`): whoever asked must not act as if it had been.
	 */
	mark(key, info, m, waitMs = 1200) {
		return new Promise((done) => {
			let said = false;
			const ack = (ok) => {
				if (said) return;
				said = true;
				done(!!ok);
			};
			setTimeout(() => ack(false), waitMs);
			this.add(key, info, { k: 'mark', ...m, ack });
		});
	}

	/** Whether a mark can still be added to this battle's game after its end (it ended in this browser, in this run of the add-on). */
	marksAfterEnd(key) {
		const g = this.games.get(key);
		return !!(this.on && g?.st?.ended);
	}

	/** The id of the game this battle is saved as, or null. */
	gameOf(key) {
		const g = this.games.get(key);
		return g?.st?.id ?? g?.over ?? null;
	}

	/**
	 * The last game saved that is over, from this browser's store: it is there after a reload of the page and after a
	 * restart of the add-on. -> {game, endedAt, end: {result, how, by}, turn, win, mark: true | false | null (the last
	 * game mark), waiting: how many of its pieces still wait here for the box, stuck: why the box will not take them or
	 * null, canMark} or null. The record is `done:<game id>`: what a mark after the end needs, and nothing of the game.
	 * `where`: the place asked for ('public', 'demo', 'local'): only a game PLAYED THERE is the last game there. A demo
	 * or a local game never stands for a public one (1.3.2 showed a demo game as the last one on the real site). A record that does not say where it was played (written by 1.3.1 or 1.3.2) is shown nowhere.
	 */
	async last(where = undefined) {
		try {
			let best = null;
			for (const key of await this.store.keys()) {
				if (!key.startsWith('done:')) continue;
				const r = await this.store.get(key);
				if (!r || !Number.isInteger(r.k) || !r.end) continue;      // (closed unfinished, or by an add-on before 1.3.1: nothing to chain a mark on)
				if (where !== undefined && r.where !== where) continue;
				if (!best || r.endedAt > best.endedAt) best = { ...r, game: key.slice('done:'.length) };
			}
			if (!best) return null;
			return { game: best.game, where: best.where ?? null, endedAt: best.endedAt, end: best.end, turn: best.turn, win: best.win ?? null, mark: best.mark ?? null,
				waiting: this.left.get(best.game) || 0, stuck: this.stuck.get(best.game) || null, canMark: this.on };
		} catch {
			return null;
		}
	}

	/**
	 * A mark on a game that is over, by the game's id: one more piece chained on its last one. The game need not be in
	 * memory: what the piece needs (its number, the last piece's sha256, the next event's number, the turn) is kept in
	 * this browser's store when a game ends and after each later mark. Resolves as `mark` does: true once it is stored.
	 */
	markEnded(id, m, waitMs = 1200) {
		return this.afterEndOf(id, { k: 'mark', ...m }, waitMs);
	}

	/**
	 * A NOTE on a game that is over (the look-back: the owner's typed reason for a choice, or their answer to the box's
	 * question): `{at, on: 'decision', rqid, turn, text, why, asked?}`, written as typed, in a piece of its own chained
	 * on the game's last piece, from the same stored record a mark after the end is written from. The last note of a
	 * request counts and an empty text withdraws it. Resolves true once it is in this browser's store.
	 */
	noteEnded(id, m, waitMs = 1200) {
		return this.afterEndOf(id, { k: 'note', ...m }, waitMs);
	}

	afterEndOf(id, event, waitMs) {
		return new Promise((done) => {
			let said = false;
			const ack = (ok) => {
				if (said) return;
				said = true;
				done(!!ok);
			};
			setTimeout(() => ack(false), waitMs);
			const item = { ...event, ack };
			if (!this.on) {
				ack(false);
				return;
			}
			// (a game that ended in this run of the add-on is still held: its mark goes the way the battle panel's does)
			const live = [...this.games.values()].find((g) => g.st?.id === id);
			if (live) {
				if (live.st.ended) this.add(live.key, live.info, item);
				else ack(false);
				return;
			}
			this.busy++;
			this.tail = (this.tail || this.ready).then(async () => {
				let g = this.after.get(id);
				if (!g) {
					const r = await this.store.get(`done:${id}`);
					if (!r || !Number.isInteger(r.k) || !r.end) {
						ack(false);
						return;
					}
					g = { key: null, held: [], dead: true, st: { id, k: r.k, prev: r.prev, seq: r.seq, turn: r.turn, pieceTurn: r.turn, events: [], bytes: 0, ended: true, endedAt: r.endedAt,
						end: r.end, mark: r.mark ?? null, win: r.win ?? null, where: r.where ?? null } };
					this.after.set(id, g);
				}
				await this.afterEnd(g, item);
			}).catch((e) => {
				this.after.delete(id);          // (what is held in memory may be ahead of the store: read again next time)
				this.failed = e?.message || String(e);
				ack(false);
			}).finally(() => {
				this.busy--;
				this.tell(null);
			});
		});
	}

	/** The owner's own forfeit went out and the room was closed before the server's result came back: {at}. The game is
	 *  over; its end is written as that, `said: false` (the result is the forfeit's, not a line of the server's). */
	forfeited(key, info, m) { this.add(key, info, { k: 'left', ...m }); }

	/** Nothing new, but what was waiting may now be known to be ours. */
	poke(key, info) { this.add(key, info, null); }

	add(key, info, item) {
		try {
			if (!this.on) {
				item?.ack?.(false);
				return;
			}
			let g = this.games.get(key);
			if (!g) {
				if (!item || AFTER_END.has(item.k)) {       // (a mark or a note never begins a game's record)
					item?.ack?.(false);
					return;
				}
				g = { key, info, held: [], chain: this.ready, st: null, red: null, dead: false };
				this.games.set(key, g);
			}
			g.info = info;
			if (g.dead) {
				// the game is over and its record closed: a mark is still taken, as a piece of its own after the end
				if (AFTER_END.has(item?.k) && g.st?.ended) {
					this.busy++;
					g.chain = g.chain.then(() => this.afterEnd(g, item)).catch((e) => {
						this.failed = e?.message || String(e);
						item.ack(false);
					}).finally(() => {
						this.busy--;
						this.tell(key);
					});
				} else item?.ack?.(false);
				return;
			}
			if (item?.k === 'note') {            // (a note is written after the end only)
				item.ack(false);
				return;
			}
			if (item) g.held.push(item);
			if (!g.held.length) return;
			this.busy++;
			g.chain = g.chain.then(() => this.drain(g)).catch((e) => {
				this.failed = e?.message || String(e);
				for (const it of g.held.splice(0)) it.ack?.(false);
			}).finally(() => {
				this.busy--;
				this.tell(key);
			});
		} catch { /* saving never reaches the battle */ }
	}

	// ------------------------------------------------------------------------------------------ the recorder
	async drain(g) {
		if (g.dead) return;
		const f = g.info();
		// a watched battle, one the add-on plays, or one that was over when it was first seen: not the owner's game to record
		if (f.watch || f.playing === false || (f.ended && f.playing !== true)) {
			g.dead = true;
			for (const it of g.held.splice(0)) it.ack?.(false);
			return;
		}
		if (!f.side || f.playing !== true || !f.name) return;
		if (!g.st && f.settled === false) return;       // the head waits for the first request: by then the team we sent is known
		if (!g.st) {
			let t0 = null;
			for (const it of g.held) {
				const ln = it.k === 'in' && it.lines.find((x) => x.startsWith('|t:|'));
				if (ln) {
					t0 = ln.slice(4);
					break;
				}
			}
			if (t0 === null) return;
			const id = await gameId(this.token, f.server, f.room, t0);
			if (await this.store.get(`done:${id}`)) {
				g.dead = true;
				g.over = id;                 // (which finished game this battle is: the look-back asks)
				g.held = [];
				return;
			}
			g.st = (await this.store.get(`open:${id}`)) || { id, side: f.side, seq: 0, k: 0, prev: null, events: [], bytes: 0, turn: 0, pieceTurn: 0, pages: {}, dec: null,
				decisions: 0, ended: false, gap: null, advised: null, screen: null };
			g.red = new Redactor(this.rules, f.side, f.name);
		}
		let wrote = false;
		const acks = [];
		while (g.held.length && !g.dead) {
			const it = g.held.shift();
			const did = await this.one(g, f, it);
			wrote = did || wrote;
			// (a mark is acknowledged only once what it wrote is in the store: below)
			if (it.ack) {
				if (did && !it.refused) acks.push(it.ack);
				else it.ack(false);
			}
		}
		// (the game ended under what was waiting: a mark is still taken, after the end; the rest is nobody's)
		for (const it of g.held.splice(0)) {
			if (AFTER_END.has(it.k) && g.st?.ended) await this.afterEnd(g, it);
			else it.ack?.(false);
		}
		if (wrote && !g.dead) await this.keep(g.st);
		for (const ack of acks) ack(!g.dead || !!g.st?.ended);
	}

	/** A mark or a note after the game's end: one event, in a piece of its own. */
	async afterEnd(g, it) {
		const { k, at, ack, ...fields } = it;
		// (a note is the owner's own words: one that holds a battle's address cannot be saved, and is refused, not cut)
		if (k === 'note' && ROOM_ID.test(JSON.stringify(fields))) {
			ack(false);
			return;
		}
		await this.emit(g, { k: k === 'note' ? 'note' : 'mark', t: at, ...fields });
		if (fields.on === 'game' && fields.mark === 'inconclusive') g.st.mark = !!fields.set;
		await this.close(g);
		ack(true);
	}

	async keep(st) {
		st.at = this.now();
		await this.store.put(`open:${st.id}`, st);
	}

	async emit(g, ev) {
		const st = g.st;
		let line = `${JSON.stringify({ seq: st.seq, ...ev })}\n`;
		// the last guard: nothing shaped like a room's id is stored, whatever handed it over (the box would refuse the piece)
		if (ROOM_ID.test(line)) line = `${JSON.stringify({ seq: st.seq, k: 'gap', t: ev.t, why: `an event that held a room id (${ev.k})`, from_t: ev.t, to_t: ev.t })}\n`;
		let n = size(line);
		if (n > this.rules.max_piece) {
			line = `${JSON.stringify({ seq: st.seq, k: 'gap', t: ev.t, why: `an event too large to save (${ev.k})`, from_t: ev.t, to_t: ev.t })}\n`;
			n = size(line);
		}
		if (st.events.length && st.bytes + n > this.rules.max_piece) await this.close(g);
		st.events.push(line);
		st.bytes += n;
		this.pending += n;
		return st.seq++;
	}

	head(g, f, t, rejoin, first) {
		const turns = first.filter((ln) => ln.startsWith('|turn|')).map((ln) => Number(ln.split('|')[2]));
		const ev = { k: 'head', t, v: 1, where: f.where, side: f.side, name: f.name, model: f.model ?? null, rated: f.rated ?? null, format: f.format, team: f.team ? { packed: f.team, from: 'utm' } : null,
			versions: f.versions, backend: f.backend, joined_at_turn: rejoin ? g.st.turn : Math.max(0, ...turns), settings: f.settings };
		if (rejoin) ev.rejoin = true;
		g.st.where = f.where ?? null;          // (the place the game is played on: its record after the end is shown only there)
		return this.emit(g, ev);
	}

	/** One thing that happened. True when the game's stored state changed. */
	async one(g, f, it) {
		const st = g.st;
		const paged = it.page !== undefined;
		const again = paged && (st.pages[it.page] ?? 0) >= it.pseq;      // a restarted core hears the page's events again
		if (it.k === 'in' && again) {
			g.red.learn(it.lines);
			return false;
		}
		if (again) return false;
		if (it.k === 'out' && it.auto) {              // the add-on chose (the demo's Watch scene): not the owner's game
			g.dead = true;
			return false;
		}
		const mark = () => {
			if (!paged) return;
			st.pages[it.page] = it.pseq;
			const ids = Object.keys(st.pages);
			if (ids.length > 4) delete st.pages[ids[0]];
		};
		if (this.pending >= this.cap) {               // the box has not taken what is here: nothing more is added, and the gap is marked
			it.refused = true;
			st.gap ??= { from_t: it.at };
			if (it.k === 'in') g.red.learn(it.lines);
			mark();
			return true;
		}
		if (st.gap) {
			await this.emit(g, { k: 'gap', t: it.at, why: 'local cap reached', from_t: st.gap.from_t, to_t: it.at });
			st.gap = null;
		}
		if (it.k === 'in') await this.message(g, f, it);
		else if (it.k === 'out') await this.sent_(g, it);
		else if (it.k === 'advice') await this.advised(g, it);
		else if (it.k === 'screen') await this.seen(g, it);
		else if (it.k === 'left') {
			if (!st.ended) {
				await this.decided(g, it.at);
				await this.emit(g, { k: 'end', t: it.at, result: 'loss', turns: st.turn, decisions: st.decisions, how: 'forfeit', by: 'us', said: false });
				st.end = { result: 'loss', how: 'forfeit', by: 'us' };
				st.ended = true;
				await this.close(g);
			}
		} else if (it.k === 'mark') {
			// the owner's own tap: written as handed over, with the turn it was made on
			const { k, at, ack, refused, ...fields } = it;
			await this.emit(g, { k: 'mark', t: at, turn: st.turn, ...fields });
		}
		else if (it.k === 'shown') {
			// the data the panel was drawn from (picks, damage lines with the sets they assume, warnings): what the owner saw,
			// which a later calculation could not work out again. Only when it differs from the last one saved.
			const drawn = JSON.stringify([it.rqid, it.view]);
			if (drawn === g.drawn) return false;
			g.drawn = drawn;
			await this.emit(g, { k: 'shown', t: it.at, rqid: it.rqid ?? null, view: it.view });
		}
		mark();
		return true;
	}

	async message(g, f, it) {
		const st = g.st;
		const init = it.lines.find((ln) => ln !== '') === '|init|battle';
		const r = g.red.message(it.lines);
		const rejoin = init && st.seq > 0;
		if (st.seq === 0 || rejoin) await this.head(g, f, it.at, rejoin, it.lines);
		const ev = { k: 'in', t: it.at, conn: it.c, lines: r.lines, n: r.n };
		if (r.dropped.length) ev.dropped = r.dropped;
		if (rejoin) ev.rejoin = true;
		const seq = await this.emit(g, ev);
		let cut = rejoin;
		for (const ln of r.lines) {
			const p = ln.split('|');
			// (what the battle shows after a decision opened: a choice the page never sent is read from here)
			if (st.dec && !rejoin && p[1] !== 'request' && st.dec.acted.length < 400) st.dec.acted.push(ln);
			if (p[1] === 'turn') {
				if (!rejoin) await this.decided(g, it.at);       // the turn went on: whatever was chosen stood
				st.turn = Math.max(st.turn, Number(p[2]) || 0);
				cut = true;
			} else if (p[1] === 'error' && st.dec && !rejoin) {
				// the server refused what was sent last. A refused undo leaves the choice it tried to take back standing; "too
				// late" answers a click for a request that is gone, which was never this decision's (`session.js` `onRefused`)
				const why = p.slice(2).join('|');
				const c = st.dec.choices.findLast((x) => !x.outcome);
				if (/^\[Invalid choice\] Can't undo/i.test(why)) {
					const back = st.dec.choices.at(-1);
					if (!c && back?.outcome === 'cancelled') back.outcome = null;
				} else if (c && !/too late|nothing to (choose|cancel)/i.test(why)) c.outcome = 'refused';
			} else if (p[1] === 'request' && !rejoin) {
				let q = null;
				try {
					q = JSON.parse(ln.slice('|request|'.length) || 'null');
				} catch { /* the reader refuses it; the line is saved as it came */ }
				if (!q || q.rqid === undefined) continue;
				if (q.wait) await this.decided(g, it.at);
				else if (!st.dec || st.dec.rqid !== q.rqid) {
					await this.decided(g, it.at);
					st.dec = { rqid: q.rqid, request_seq: seq, turn: st.turn, advice_seq: null, pick: null, choices: [], on: false, since: 0, ms: 0, guess_first: null,
						panel: null, tab: null, tokens: null, acted: [],
						req: { side: { pokemon: (q.side?.pokemon || []).map((x) => ({ ident: x.ident })) }, active: q.active ? [{ moves: (q.active[0]?.moves || []).map((x) => ({ id: x.id })) }] : undefined } };
				}
			} else if (p[1] === '-message' && !rejoin) {
				// how the game ended, when it was not played out: the server's own words (the other player's name is replaced by now)
				const m = /^(.*) (forfeited\.|lost due to inactivity\.)$/.exec(p.slice(2).join('|'));
				if (m) st.how = { how: m[2].startsWith('forfeited') ? 'forfeit' : 'inactivity', by: m[1] === f.name ? 'us' : 'them' };
			} else if ((p[1] === 'win' || p[1] === 'tie') && !st.ended) {
				await this.decided(g, it.at);
				st.end = { result: p[1] === 'tie' ? 'tie' : p[2] === f.name ? 'win' : 'loss', how: st.how?.how ?? 'normal', by: st.how?.by ?? null };
				await this.emit(g, { k: 'end', t: it.at, result: st.end.result, turns: st.turn, decisions: st.decisions, how: st.end.how, by: st.end.by });
				st.ended = true;
				cut = true;
			}
		}
		if (cut) await this.close(g);
	}

	visible(d, t) {
		return d.ms + (d.on ? Math.max(0, t - d.since) : 0);
	}

	async sent_(g, it) {
		const st = g.st;
		// (`choice.js`: the request id is the number before the dot; the real site sends `|2.fedcba9876543210`. A message
		// that names no request goes by the one that is open; one whose request id cannot be read does too, and says so:
		// `rqid_from` is `text`, `open` or `unread`. A click for a request that is no longer open is kept as sent, and is
		// no choice of the open decision.)
		const c = splitChoice(it.text);
		const named = c && c.rqid !== null;
		const rqid = named ? c.rqid : st.dec?.rqid ?? null;
		const seq = await this.emit(g, { k: 'out', t: it.at, conn: it.c, text: it.text, rqid, rqid_from: named ? 'text' : c?.odd ? 'unread' : 'open', auto: false });
		const d = st.dec;
		if (!c || !d || rqid !== d.rqid || c.cmd === 'forfeit') return;
		const live = d.choices.findLast((x) => !x.outcome);
		if (c.undo) {
			if (live) live.outcome = 'cancelled';
			return;
		}
		if (live) live.outcome = 'changed';
		// (what was on screen at this choice, kept with it: the decision's summary states it for the choice that stood)
		d.choices.push({ seq, text: it.text, token: it.token ?? null, outcome: null, pick_visible: d.on, pick_visible_ms: this.visible(d, it.at), panel: d.panel ?? null, tab: d.tab ?? null, outline: d.outline ?? null });
	}

	async advised(g, it) {
		const st = g.st;
		const key = `${it.rqid}:${it.status}:${it.model?.sha256 || ''}`;
		if (st.advised === key) return;
		st.advised = key;
		const ev = { k: 'advice', t: it.at, rqid: it.rqid ?? null, status: it.status, why: it.why ?? null, model: it.model ?? null };
		if (it.status === 'ok') {
			Object.assign(ev, { frame: it.frame, out: Object.fromEntries(Object.entries(it.out).map(([k, v]) => [k, packArray(v)])), probs: it.probs, win: it.win, pick: it.pick, ms: it.ms });
			// (`pick` is the first option SHOWN: the network's first choice among those that can happen. When a trap took its
			// own first choice out, or moved it below, that one is kept beside it.)
			if (it.net_pick) ev.net_pick = it.net_pick;
		}
		const seq = await this.emit(g, ev);
		if (it.status === 'ok' && typeof it.win === 'number') st.win = it.win;        // (the estimate a game was left at, for a mark set after it)
		if (st.dec && st.dec.rqid === it.rqid && it.status === 'ok') Object.assign(st.dec, { advice_seq: seq, pick: it.pick, tokens: it.frame?.tokens || null });
	}

	async seen(g, it) {
		const st = g.st;
		const panel = oneOf(it.panel, PANELS);
		const tab = oneOf(it.tab, TABS);
		const outline = outlineOf(it.outline);
		const now = JSON.stringify([it.rqid, it.pick_visible, panel, tab, it.guess_first, outline]);
		if (st.screen === now) return;
		st.screen = now;
		// (`outline`: what was drawn on the client's own buttons, `outlineOf`; null from a page that does not say)
		await this.emit(g, { k: 'screen', t: it.at, rqid: it.rqid ?? null, pick_visible: !!it.pick_visible, panel, tab, guess_first: it.guess_first, outline });
		const d = st.dec;
		if (!d || d.rqid !== it.rqid) return;
		if (d.on && !it.pick_visible) d.ms += Math.max(0, it.at - d.since);
		else if (!d.on && it.pick_visible) d.since = it.at;
		d.on = !!it.pick_visible;
		d.guess_first = it.guess_first;
		d.outline = outline;
		d.panel = panel;
		d.tab = tab;
	}

	/** The open decision is over: the summary of it (derived from the events before it). */
	async decided(g, t) {
		const st = g.st;
		const d = st.dec;
		if (!d) return;
		st.dec = null;
		st.decisions++;
		const stood = d.choices.findLast((x) => !x.outcome);
		if (stood) stood.outcome = 'stood';
		// the reader's own tokens (the strings of `advice.frame.tokens`): a choice sent before its frame was here is named now
		if (d.tokens) {
			for (const c of d.choices) {
				if (c.token === null) c.token = choiceToken(splitChoice(c.text)?.what ?? '', d.tokens, d.req);
			}
		}
		// No choice of the page's stood (the timer chose, or the page was not listening): what the battle then showed our
		// side do, as `inferred`. It is never `final`, and never counts as agreement.
		const inferred = stood || !d.tokens ? null : inferredToken(inferChoice(d.acted, st.side), Object.values(d.tokens));
		await this.emit(g, { k: 'decision', t, rqid: d.rqid, turn: d.turn, request_seq: d.request_seq, advice_seq: d.advice_seq,
			choices: d.choices.map(({ seq, text, token, outcome }) => ({ seq, text, token, outcome })),
			seen: !!stood, final: stood ? stood.token : null, final_text: stood ? stood.text : null, inferred, pick: d.pick,
			agreed: stood?.token && d.pick ? stood.token === d.pick : null, agreed_inferred: inferred && d.pick ? inferred === d.pick : null,
			pick_visible_at_choice: stood ? stood.pick_visible : null, pick_visible_ms_before_choice: stood ? stood.pick_visible_ms : null, guess_first: d.guess_first, outline: stood ? stood.outline : d.outline ?? null,
			// the panel's view and the tab at the choice that stood (the last `screen` event before it; `head.settings` is only how the game STARTED)
			panel: stood ? stood.panel ?? null : null, tab: stood ? stood.tab ?? null : null });
	}

	/** Close the open piece: hashed, stored, and offered to the box. */
	async close(g) {
		const st = g.st;
		if (st.events.length) {
			const body = st.events.join('');
			const sha = await sha256(body);
			await this.store.put(`piece:${st.id}:${pad(st.k)}`, { v: 1, game: st.id, piece: st.k, turn: st.pieceTurn, sha256: sha, prev: st.prev, body, bytes: st.bytes, at: this.now() });
			this.bump(st.id, 1);
			await this.foldLook(st);
			Object.assign(st, { k: st.k + 1, prev: sha, events: [], bytes: 0, pieceTurn: st.turn });
		}
		if (st.ended) {
			// the game is over. What stays here of it is what a later mark needs to be chained on (`markEnded`), and how it
			// ended (the home panel's "last game"): no line of the battle, no name
			st.endedAt ??= this.now();
			await this.store.put(`done:${st.id}`, { at: this.now(), endedAt: st.endedAt, k: st.k, prev: st.prev, seq: st.seq, turn: st.turn, end: st.end ?? null, mark: st.mark ?? null, win: st.win ?? null,
				where: st.where ?? null });
			await this.store.del(`open:${st.id}`);
			g.dead = true;         // (what is still waiting is `drain`'s to answer: a mark is taken after the end, the rest is dropped)
		} else await this.keep(st);
		this.flush();
	}

	// ------------------------------------------------------------------------------------------ the look-back copy
	/**
	 * THE LOOK-BACK COPY (`lookback.js`): made from the very events of each piece as it is closed, so from what the box
	 * is sent, the other player's name already replaced. While a game runs, what the copy needs of its events waits
	 * under `lookopen:<game id>`; at the game's end the copy is made and kept under `look:<game id>` for the last
	 * `KEEP_LOOKS` games; a mark or a note after the end is added to it. A failure here never reaches the saving.
	 */
	async foldLook(st) {
		try {
			const events = st.events.map((ln) => LOOK.reduce(JSON.parse(ln))).filter(Boolean);
			if (!events.length) return;
			const done = await this.store.get(`look:${st.id}`);
			if (done) {
				if (events.map((e) => LOOK.fold(done.copy, e)).some(Boolean)) await this.store.put(`look:${st.id}`, done);
				return;
			}
			let held = (await this.store.get(`lookopen:${st.id}`))?.events || [];
			for (const e of events) {
				// (a step is drawn from the LAST `shown` of its request: the earlier ones are not kept)
				if (e.k === 'shown') held = held.filter((x) => !(x.k === 'shown' && x.rqid === e.rqid));
				held.push(e);
			}
			if (!events.some((e) => e.k === 'end')) {
				await this.store.put(`lookopen:${st.id}`, { at: this.now(), events: held });
				return;
			}
			const copy = LOOK.copy(held, st.id);
			await this.store.put(`look:${st.id}`, { at: this.now(), copy, bytes: JSON.stringify(copy).length });
			await this.store.del(`lookopen:${st.id}`);
			await this.keepLooks(st.id);
		} catch { /* the copy is a convenience: the game itself is on its way to the box */ }
	}

	/**
	 * Which finished games keep a copy: of EACH PLACE (the real site, the demo page, a server of our own) the last
	 * `KEEP_LOOKS` by when they ended, and no more of them than fit `LOOKS_BYTES` together; the newest of a place is
	 * always kept. A demo or a local game never pushes out a copy of a game on the real site. (`mine`: the one just made.)
	 */
	async keepLooks(mine) {
		const places = new Map();
		for (const key of await this.store.keys()) {
			if (!key.startsWith('look:')) continue;
			const id = key.slice('look:'.length);
			const rec = await this.store.get(key);
			const done = await this.store.get(`done:${id}`);
			const where = done?.where ?? rec?.copy?.head?.where ?? '?';
			if (!places.has(where)) places.set(where, []);
			places.get(where).push({ key, ended: id === mine ? Infinity : done?.endedAt ?? 0, bytes: rec?.bytes ?? JSON.stringify(rec?.copy ?? null).length });
		}
		for (const held of places.values()) {
			held.sort((a, b) => b.ended - a.ended);
			let bytes = 0;
			for (const [i, h] of held.entries()) {
				bytes += h.bytes;
				if (i >= KEEP_LOOKS || (i > 0 && bytes > LOOKS_BYTES)) await this.store.del(h.key);
			}
		}
	}

	/** Whether a mark or a note can still be chained on this finished game (`afterEndOf`): saving is on, and the game
	 *  ended in this run of the add-on or left its record in the store. */
	async takesAfterEnd(id) {
		if (!this.on) return false;
		const live = [...this.games.values()].find((g) => g.st?.id === id);
		if (live) return !!live.st.ended;
		try {
			const r = await this.store.get(`done:${id}`);
			return !!(r && Number.isInteger(r.k) && r.end);
		} catch {
			return false;
		}
	}

	/** The look-back copy of a finished game held in this browser, or null. */
	async look(id) {
		try {
			return (await this.store.get(`look:${id}`))?.copy ?? null;
		} catch {
			return null;
		}
	}

	/** A copy the box sent of a game this browser no longer holds one of: kept, so that a note written now is in it. */
	async keepLook(id, copy) {
		try {
			if (!LOOK.sound(copy) || !(await this.store.get(`done:${id}`))) return;
			await this.store.put(`look:${id}`, { at: this.now(), copy, bytes: JSON.stringify(copy).length });
			await this.keepLooks(id);
		} catch { /* as above */ }
	}

	// ------------------------------------------------------------------------------------------ the trip to the box
	flush() {
		if (this.flushing) {
			this.again = true;
			return this.flushing;
		}
		this.flushing = (async () => {
			try {
				do {
					this.again = false;
					await this.flushOnce();
				} while (this.again);
			} catch (e) {
				this.failed = e?.message || String(e);
			} finally {
				this.flushing = null;
				this.tell(null);
			}
		})();
		return this.flushing;
	}

	async flushOnce() {
		const keys = (await this.store.keys()).filter((k) => k.startsWith('piece:')).sort();
		for (const key of keys) {
			const game = key.split(':')[1];
			if (this.stuck.has(game)) continue;
			const p = await this.store.get(key);
			if (!p) continue;
			let r;
			try {
				r = await this.send({ v: p.v, game: p.game, piece: p.piece, turn: p.turn, sha256: p.sha256, prev: p.prev, body: p.body });
			} catch (e) {
				if (['network', 'token', 'full', 'internal', 'origin', 'host', 'route'].includes(e.code) || !e.code) {
					this.box = e.message || String(e);      // the box is away, or full: everything waits here
					return;
				}
				this.stuck.set(game, e.message);          // the box will not take this game's pieces: they stay here, and it says so
				continue;
			}
			if (r?.sha256 !== p.sha256 || r.game !== p.game || r.piece !== p.piece) {
				this.stuck.set(game, 'the box answered with another hash');
				continue;
			}
			await this.store.del(key);                  // only now: the box holds exactly these bytes
			this.bump(game, -1);
			this.pending = Math.max(0, this.pending - (p.bytes || 0));
			this.sent.set(game, p.turn);
			this.box = null;
		}
	}

	/** Every so often: a game nobody is playing any more is closed, old leftovers go. */
	async tidy() {
		try {
			const live = new Map([...this.games.values()].filter((g) => g.st && !g.dead).map((g) => [g.st.id, g]));
			const now = this.now();
			for (const key of await this.store.keys()) {
				if (key.startsWith('done:')) {
					if (now - ((await this.store.get(key))?.at || 0) > KEEP_DONE_MS) await this.store.del(key);
					continue;
				}
				// (a look-back copy goes with its game's record; one of a game that is no longer open here was never finished)
				if (key.startsWith('look:') || key.startsWith('lookopen:')) {
					const id = key.slice(key.indexOf(':') + 1);
					if (!(await this.store.get(`${key.startsWith('look:') ? 'done' : 'open'}:${id}`))) await this.store.del(key);
					continue;
				}
				if (key.startsWith('piece:')) {             // a piece the box never took, a month on: it goes, so that it cannot fill the store for ever
					const p = await this.store.get(key);
					if (p && now - (p.at || 0) > KEEP_DONE_MS) {
						await this.store.del(key);
						this.bump(p.game, -1);
						this.pending = Math.max(0, this.pending - (p.bytes || 0));
					}
					continue;
				}
				if (!key.startsWith('open:')) continue;
				const st = await this.store.get(key);
				if (!st || now - (st.at || 0) < IDLE_MS) continue;
				const g = live.get(st.id);
				if (g) {
					if (g.st.events.length) {
						this.busy++;
						g.chain = g.chain.then(() => this.close(g)).catch(() => {}).finally(() => {
							this.busy--;
						});
					}
				} else if (st.events.length) await this.close({ st, held: [] });
				else if (now - (st.at || 0) > KEEP_OPEN_MS) {
					await this.store.put(`done:${st.id}`, { at: now });
					await this.store.del(key);
				}
			}
			await this.flush();
		} catch (e) {
			this.failed = e?.message || String(e);
		}
	}

	/** Delete everything held here that the box has not confirmed (the settings page's button). */
	async forget() {
		// (and the look-back copies: after this button nothing of a game's content is held in this browser)
		for (const key of await this.store.keys()) if (['piece:', 'open:', 'look:', 'lookopen:'].some((p) => key.startsWith(p))) await this.store.del(key);
		// (a finished game whose pieces were just deleted has nothing on the box to chain a mark on any more)
		for (const id of this.left.keys()) if (await this.store.get(`done:${id}`)) await this.store.put(`done:${id}`, { at: this.now() });
		this.after.clear();
		for (const g of this.games.values()) g.dead = true;
		this.pending = 0;
		this.stuck.clear();
		this.left.clear();
	}

	// ------------------------------------------------------------------------------------------ what it says
	/** For the panel's foot: null when this battle is not being saved. */
	status(key) {
		if (!this.on) return null;
		const g = this.games.get(key);
		if (!g || (g.dead && !g.st)) return null;
		const mb = (this.pending / (1 << 20)).toFixed(this.pending < (10 << 20) ? 1 : 0);
		if (this.failed) return { state: 'failed', text: `Not saving this game: ${this.failed}` };
		if (this.pending >= this.cap) return { state: 'paused', text: `Game saving is paused: ${mb} MB are waiting for the box` };
		if (!g.st) return { state: 'saving', text: 'Saving this game' };
		if (this.stuck.has(g.st.id)) return { state: 'stuck', text: `Saved here, not on the box: ${this.stuck.get(g.st.id)}` };
		const waits = this.left.get(g.st.id) || 0;
		if (g.st.ended) return waits ? { state: 'waiting', text: 'Game saved here; the box has not taken it yet' } : { state: 'saved', text: 'Game saved on the box' };
		if (this.box) return { state: 'waiting', text: `Saving this game here (${mb} MB wait for the box)` };
		const to = this.sent.get(g.st.id);
		return { state: 'saving', text: to === undefined ? 'Saving this game' : `Saving this game (on the box to turn ${to})` };
	}

	/** For the settings page. */
	async state() {
		const keys = await this.store.keys().catch(() => []);
		return { on: this.on, pending: this.pending, pieces: keys.filter((k) => k.startsWith('piece:')).length, cap: this.cap, box: this.box, failed: this.failed,
			stuck: this.stuck.size };
	}

	/** True when nothing of a finished game is still on its way into this browser's store. */
	settled() {
		if (!this.on) return true;
		if (this.busy > 0) return false;
		for (const g of this.games.values()) {
			if (g.dead || !g.held.length) continue;
			const f = g.info();
			if (f.ended && f.playing === true) return false;
		}
		return true;
	}
}
