// One battle, exactly as a live client reads it. This is the framing `src/main/live/client.py` keeps (one server
// message = one write; the declared room lines dropped; lines before our seat is known held), plus the two things a
// browser adds: a page that reloads mid-battle, and a player who makes their own choices.
//
// The whole input is kept as an ordered list of operations, so a reader that is lost (the box restarted, the network
// dropped) is rebuilt by replaying them. Anything that would leave the reader with an input a live client could not
// have seen ends in `dead` with the reason: no advice, never a guess.
import './choice.js';
import { matchTeam, moveKey, toID } from './team.js';

const { splitChoice } = globalThis.Gen3Choice;

export const keyword = (ln) => {
	if (!ln.startsWith('|')) return null;
	const end = ln.indexOf('|', 1);
	return end < 0 ? ln.slice(1) : ln.slice(1, end);
};

/** A failure of the way to the reader (not of its input): the battle can go on when the way is back. */
export class Unreachable extends Error {}
/** The reader refused the input: the T28 halt. */
export class ReaderRefused extends Error {
	/** recorded: the box that raised it already wrote the halt marker. */
	constructor(message, recorded = false) {
		super(message);
		this.recorded = recorded;
	}
}

export const FORMAT = 'gen3ou';
const INVALID = '|error|[Invalid choice]';
const UNAVAILABLE = '|error|[Unavailable choice]';
// lines that can arrive while a decision is open and leave it open
const PASSIVE = new Set(['player', 't:', '', '-message', 'bigerror', 'error', 'debug', '-hint']);
const noHP = (ln) => ln.replace(/\d+\/\d+/g, 'HP');
const isRequest = (ln) => ln.startsWith('|request|');

/** What the panel says of a battle that has ended. `over`: it had ended before the add-on first saw it (a page reloaded on it). */
export function endedText(s) {
	if (s.endHow?.said === false) return 'You forfeited this battle.';
	const how = s.winner === null ? 'The battle ended in a tie.' : `${s.winner} won.`;
	return s.over ? `This battle is over. ${s.winner === null ? 'It ended in a tie.' : how}` : how;
}

export function splitRoom(text) {
	const lines = text.split('\n');
	return lines[0].startsWith('>') ? [lines[0].slice(1).trim(), lines.slice(1)] : [null, lines];
}

export function parseFrame(raw) {
	const o = JSON.parse(raw);
	const bin = atob(o.frame.b64);
	const bytes = new Uint8Array(bin.length);
	for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
	const row = new Float32Array(bytes.buffer);
	if (o.frame.dtype !== '<f4' || row.length !== o.frame.shape[0]) throw new ReaderRefused('a malformed frame');
	return { row, mask: o.mask, tokens: o.tokens, turn: o.turn, rqid: o.rqid, n: o.n, raw, b64: o.frame.b64 };
}

/**
 * The reader's own token for what a client sent (`move 2`, `switch 4`, `move earthquake`), or null when it names none of
 * the legal ones. `tokens`: the frame's (action index -> token); `request`: the request it answers.
 */
export function choiceToken(what, tokens, request) {
	const all = Object.values(tokens);
	if (all.includes(what)) return what;
	const m = /^(move|switch)\s+(\S.*)$/.exec(what.split(',')[0].trim());
	if (!m) return null;
	const arg = m[2].trim();
	if (m[1] === 'switch') {
		const mon = /^\d+$/.test(arg) ? request?.side?.pokemon?.[Number(arg) - 1] : null;
		const name = mon ? mon.ident.replace(/^p[12][a-c]?: /, '') : arg;
		return all.find((t) => t === `switch ${name}`) ?? all.find((t) => t.startsWith('switch ') && toID(t.slice(7)) === toID(name)) ?? null;
	}
	const moves = request?.active?.[0]?.moves || [];
	const first = arg.split(' ')[0];
	const slot = /^\d+$/.test(first) ? Number(first) - 1 : moves.findIndex((x) => moveKey(x.id) === moveKey(arg));
	return tokens[6 + slot] ?? all.find((t) => t.startsWith('move ') && moveKey(t.slice(5)) === moveKey(arg)) ?? null;
}

/**
 * What our side did, read from the battle's own lines after a decision: the first thing our active Pokemon did.
 * {kind: 'move', id} | {kind: 'switch', name} | null when the lines do not say (it could not move, or fainted first).
 * A switch the server forced after a faint answers a later request, and is that request's.
 */
export function inferChoice(lines, side) {
	for (const ln of lines) {
		const p = ln.split('|');
		if (!p[2]?.startsWith(`${side}a: `)) continue;
		if (p[1] === 'move') return { kind: 'move', id: toID(p[3] || '') };
		if (p[1] === 'switch') return { kind: 'switch', name: p[2].slice(5) };
		if (p[1] === 'cant' || p[1] === 'faint' || p[1] === 'drag') return null;
	}
	return null;
}

/** The token of a choice read from the battle, among the tokens that were legal. */
export function inferredToken(found, tokens) {
	if (!found) return null;
	if (found.kind === 'switch') return tokens.find((t) => t === `switch ${found.name}`) ?? null;
	return tokens.find((t) => t.startsWith('move ') && moveKey(t.slice(5)) === moveKey(found.id)) ?? null;
}

export class BattleSession {
	/**
	 * room      the battle's room id
	 * tables    tables.json
	 * account   our Showdown name on this connection
	 * teams     () => packed teams the page sent, newest first
	 * open      async ({room, side, name, team}, ops) => reader {feed, choose, label, close, replayed: {frame, at, label}}
	 * saved     operations stored before a restart (a list this object may adopt), or null
	 */
	constructor({ room, tables, account, teams, open, saved = null }) {
		Object.assign(this, { room, tables, account, teams, openReader: open });
		this.skip = new Set(tables.room_skip);
		this.format = room.split('-')[1] || '';
		this.ops = [];
		this.roomLog = [];       // every battle line that is in the room's own log (what a rejoin replays), but for `|player|`
		this.held = [];          // lines received before our seat was known
		this.buffer = [];        // writes received before the team was known
		this.side = null;
		this.name = null;
		this.team = null;
		this.opponent = null;
		this.rated = null;
		this.reader = null;
		this.lost = false;       // the reader must be rebuilt before the next write
		this.lostWhy = null;
		this.dead = null;        // why there is no advice in this battle, for good
		this.refused = null;     // the T28 refusal, when that is why
		this.ended = false;
		this.endHow = null;      // {how: 'forfeit' | 'inactivity', by: 'us' | 'them'} when the game was not played out
		this.over = false;       // it had already ended when it was first seen: nothing was read, nothing is saved
		this.winner = null;
		this.turn = 0;
		this.request = null;
		this.requestText = null;
		this.rqid = null;
		this.sinceRequest = false;
		this.decision = null;    // {frame, label, id}
		this.decisions = 0;
		this.choice = null;      // our latest choice for the open decision {token, text, rqid, auto}
		this.resync = null;
		this.started = false;
		this.playing = null;     // null = not known yet, false = we are watching
		if (this.format !== FORMAT) this.die(`This model plays ${FORMAT} only; this battle is ${this.format || 'another format'}.`);
		else if (saved && saved.ops.length) this.adopt(saved);
	}

	/** What a restart needs to carry on: plain data. */
	save() {
		const { ops, roomLog, side, name, team, opponent, rated, rqid, requestText, sinceRequest, decisions, turn } = this;
		return { ops, roomLog, side, name, team, opponent, rated, rqid, requestText, sinceRequest, decisions, turn };
	}

	adopt(saved) {
		Object.assign(this, saved, { started: true, playing: true, lost: true });
		this.request = saved.requestText ? JSON.parse(saved.requestText) : null;
	}

	/** `detail`: what exactly did not fit, in the battle's own lines (shown on hover; never sent anywhere). */
	die(why, detail = null) {
		this.dead = why;
		this.deadDetail = detail;
		this.decision = null;
		this.closeReader();
	}

	refuse(e, lines) {
		const why = e.message;
		this.refused = { recorded: e.recorded, room: this.room, reason: why, offending: lines, stream: this.ops.filter((o) => o.w).flatMap((o) => o.w) };
		this.die(why);
	}

	closeReader() {
		const r = this.reader;
		this.reader = null;
		if (r) Promise.resolve(r.close()).catch(() => {});
	}

	battleLines(lines) {
		return lines.filter((ln) => ln !== '' && !this.skip.has(keyword(ln)));
	}

	/** One server message for this room. */
	async onMessage(lines, account = this.name || this.account) {
		const first = lines.find((ln) => ln !== '');
		if (this.dead || this.ended || (this.playing === false && first !== '|init|battle')) return;
		try {
			if (first === '|init|battle') await this.onInit(lines, account);
			else await this.onLines(lines);
		} catch (e) {
			if (e instanceof ReaderRefused) this.refuse(e, this.battleLines(lines));
			else if (e instanceof Unreachable) {
				this.lost = true;
				this.lostWhy = e.message;
			}
			else throw e;
		}
	}

	async onInit(lines, account) {
		// `|player|` lines say who is in the room, and one still on its way when we join arrives twice: no part of the reading
		const log = this.battleLines(lines).filter((ln) => !this.started || keyword(ln) !== 'player');
		if (!this.started) {
			this.account = account;
			// A battle that is over is over whoever is asking. A page reloaded on its own finished battle joins before it is
			// logged in, so the names below would call its player a watcher; and what was stored of it went when it ended.
			const end = log.find((ln) => ['win', 'tie'].includes(keyword(ln)));
			if (end !== undefined) {
				this.ended = true;
				this.over = true;
				this.winner = keyword(end) === 'win' ? end.split('|')[2] : null;
				return;
			}
			const names = log.filter((ln) => keyword(ln) === 'player').map((ln) => toID(ln.split('|')[3]));
			if (names.length >= 2 && !names.includes(toID(account))) {
				this.playing = false;
				return;
			}
			this.playing = null;
			const at = log.findIndex((ln) => keyword(ln) === 'turn');
			const after = at < 0 ? [] : log.slice(at + 1).filter((ln) => !PASSIVE.has(keyword(ln)));
			if (after.length) {
				// a reload before our first choice is still a full reading; past it, the requests we were sent are gone
				this.die('This battle was already under way when the add-on first saw it, so it cannot be read correctly. Advice starts with your next battle.');
				return;
			}
			await this.onLines(lines);
			return;
		}
		// The page came back. The room's log must begin with exactly what we already read. A reloading page joins before it
		// is logged in, so it may be sent the spectators' version: HP rounded. And a `[silent]` line is sent to some
		// viewers and not to others, in either direction: our own side's are left out for a spectator, and the log sent on
		// a join can hold one of the OTHER side's that the live stream never carried (their Natural Cure curing a status as
		// it switched out: seen 2026-12-25, where it made a sound battle unreadable). So the two are compared line by
		// line with the silent lines of either that the other does not hold stepped over.
		const watcher = toID(account) !== toID(this.name);
		const silent = (ln) => ln.includes('|[silent]');
		const read = this.roomLog;
		let [i, j] = [0, 0];
		let off = -1;
		while (i < read.length) {
			if (j < log.length && noHP(read[i]) === noHP(log[j])) {
				i++;
				j++;
			} else if (silent(read[i])) i++;                          // ours alone: this viewer's log does not hold it
			else if (j < log.length && silent(log[j])) j++;            // the log's alone: the live stream never carried it
			else {
				off = i;
				break;
			}
		}
		if (off >= 0) {
			console.warn('rejoin: line', off, 'of', read.length, 'read', read[off], 'server', log[j]);
			this.die('After the reload the server\'s log did not match what was read before it, so this battle can no longer be read correctly.',
				`Line ${off + 1} of the ${read.length} read before the reload; the server now sent ${log.length}. Read before: ${read[off]} · Sent now: ${log[j] ?? '(nothing: its log ends earlier)'}`.slice(0, 700));
			return;
		}
		// (what came after: a spectator's copy of a silent line is nothing the reader was ever sent live)
		const missed = log.slice(j).filter((ln) => !(watcher && silent(ln)));
		if (watcher && missed.some((ln) => !PASSIVE.has(keyword(ln)))) {
			this.die('A turn was played while the page was reloading, and the server only showed it as a spectator sees it (HP rounded), so this battle can no longer be read correctly.');
			return;
		}
		this.roomLog.push(...missed);
		if (missed.some((ln) => ['win', 'tie'].includes(keyword(ln)))) {
			await this.write(missed, true);
			return;
		}
		this.resync = { missed };
	}

	async onLines(lines) {
		const req = lines.find(isRequest);
		if (req !== undefined) {
			const text = req.slice('|request|'.length);
			// the server sends the open request again to a page that (re)joins: not a new decision
			if (this.requestText !== null && text === this.requestText) {
				const missed = this.resync ? this.resync.missed : [];
				this.resync = null;
				if (missed.length) await this.write(missed, true);
				const sent = lines.find((ln) => keyword(ln) === 'sentchoice');
				// (the server says what we had chosen for the request it sends again: it is this request's, frame or no frame yet)
				if (sent) this.onSent(`/choose ${sent.slice('|sentchoice|'.length)}|${this.rqid ?? ''}`);
				return;
			}
			if (this.resync) {
				const { missed } = this.resync;
				this.resync = null;
				const rqid = this.rqidOf(text);
				// the server numbers both players' requests from one counter: exactly one round passed iff ours moved by 2
				if (rqid !== this.rqid + 2 || !(missed.length || this.sinceRequest)) {
					this.die('The battle moved on by more than one choice while the page was away, so it can no longer be read correctly.');
					return;
				}
				if (missed.length) await this.write(missed, true);
				await this.write([req]);
				return;
			}
		}
		const battle = [];
		for (const ln of lines) {
			const kw = keyword(ln);
			if (ln === '' || this.skip.has(kw)) continue;
			if (this.ownSeat(ln)) continue;
			if (ln.startsWith(INVALID) || ln.startsWith(UNAVAILABLE)) {
				if (ln.startsWith(INVALID) && this.choice && this.choice.auto) {
					throw new ReaderRefused(`the server REFUSED the choice autoplay sent (${this.choice.token}): ${ln}`);
				}
				this.onRefused(ln);
				continue;   // the player's own click came too late or was not allowed: nothing the reader reads
			}
			if (this.side === null && kw === 'player') {
				const p = ln.split('|');
				if (p.length >= 4 && this.account && toID(p[3]) === toID(this.account) && /^p[12]$/.test(p[2])) {
					this.side = p[2];
					this.name = p[3];
					this.playing = true;
				}
			}
			battle.push(ln);
			if (kw === 'win' || kw === 'tie') break;
		}
		if (battle.length) await this.write(battle);
	}

	/** Our own seat leaving and coming back: a client that never left is not sent these, so the reader is not either. */
	ownSeat(ln) {
		return this.team !== null && keyword(ln) === 'player' && ln.split('|')[2] === this.side;
	}

	rqidOf(text) {
		try {
			return JSON.parse(text || 'null')?.rqid ?? null;
		} catch {
			throw new ReaderRefused('a request that is not JSON');
		}
	}

	/** One write to the reader. `logged`: a rejoin already set the room log to the server's whole log. */
	async write(battle, logged = false) {
		this.started = true;
		const open = this.decision;
		const chosen = this.choice;
		for (const ln of battle) this.note(ln, logged);
		if (battle.some((ln) => !PASSIVE.has(keyword(ln)))) {
			// the battle went on: what we chose at the decision that was open stands, and the lines from here show what we did
			if (open) {
				// (`refused`: nothing stood, and the last thing the player sent was turned down: a switch out of a trap, after
				// which the server sends the request again, corrected, and that is what closes this decision)
				this.closed = { id: open.id, token: chosen?.token ?? null, text: chosen?.text ?? null, tokens: Object.values(open.frame.tokens),
					refused: chosen || !this.turnedDown ? null : { token: this.turnedDown.token, text: this.turnedDown.text } };
				this.turnedDown = null;
				this.acted = [];
			}
			if (this.acted && this.acted.length < 400) this.acted.push(...battle);
		}
		if (this.side === null) {
			this.held.push(...battle);
			return;
		}
		if (this.held.length) {
			battle = [...this.held, ...battle];
			this.held = [];
		}
		if (battle.some((ln) => !PASSIVE.has(keyword(ln)))) {
			await this.commitChoice();
			this.decision = null;
			this.choice = null;
		}
		if (this.team === null) {
			this.buffer.push(battle);
			if (!battle.some(isRequest) || !this.request?.side) return;
			for (const t of this.teams()) {
				this.team = matchTeam(this.tables, t, this.request);
				if (this.team) break;
			}
			if (this.team === null) {
				this.die('The add-on did not see the team you are using being sent to the server (it must be running before you start the battle). Reload the Showdown page, then start your next battle.');
				return;
			}
			const writes = this.buffer;
			this.buffer = [];
			await this.push(writes.map((w) => ({ w })));
			return;
		}
		await this.push([{ w: battle }]);
	}

	/** Facts the panel and the rules need, read off a line as it passes. */
	note(ln, logged) {
		const kw = keyword(ln);
		const p = ln.split('|');
		if (isRequest(ln)) {
			const text = ln.slice('|request|'.length);
			this.rqid = this.rqidOf(text) ?? this.rqid;
			this.requestText = text;
			this.request = JSON.parse(text || 'null');
			this.sinceRequest = false;
			return;
		}
		if (kw === 'error') return;
		if (!logged && kw !== 'player') this.roomLog.push(ln);
		this.sinceRequest = true;
		if (kw === 'player' && p[3] && toID(p[3]) !== toID(this.account)) this.opponent = p[3];
		else if (kw === 'rated') this.rated = true;
		else if (kw === 'turn') {
			this.turn = Number(p[2]);
			this.rated ??= false;
		} else if (kw === '-message') {
			// how the game ended, when it was not played out (the server's own words)
			const m = /^(.*) (forfeited\.|lost due to inactivity\.)$/.exec(p.slice(2).join('|'));
			if (m) this.endHow = { how: m[2].startsWith('forfeited') ? 'forfeit' : 'inactivity', by: toID(m[1]) === toID(this.name) ? 'us' : 'them' };
		} else if (kw === 'win' || kw === 'tie') {
			this.ended = true;
			this.winner = kw === 'win' ? p[2] : null;
			this.decision = null;
		}
	}

	async push(ops) {
		this.ops.push(...ops);       // recorded before anything can fail, so a rebuild holds them all
		if (this.lost || !this.reader) {
			await this.rebuild();
			return;
		}
		for (const op of ops) await this.apply(op);
	}

	async apply(op) {
		if (op.c !== undefined) {
			await this.reader.choose(op.c);
			return;
		}
		const { frame } = await this.reader.feed(op.w);
		if (frame) await this.decided(parseFrame(frame));
	}

	async decided(frame) {
		this.decisions = frame.n + 1;
		const { label } = await this.reader.label();
		this.decision = { frame, label, id: `${this.room}#${frame.n}`, noted: false };
		this.nameChoice();
	}

	/** A choice that was sent before this request's frame was here (`onSent`) is named now that it is. */
	nameChoice() {
		const c = this.choice;
		if (c && c.token === null && this.decision && c.rqid === this.rqid) c.token = this.tokenOf(c.text);
	}

	/**
	 * What we did at the decision that closed last: {id, token, text, inferred, refused}. `refused`: nothing stood, the
	 * battle shows nothing of ours either, and what the player had sent was turned down by the server. The choice the page sent; failing that
	 * (it was never seen: a timer's choice, a page that was not listening), what the battle's own lines show, marked.
	 */
	lastChoice() {
		const c = this.closed;
		if (!c) return null;
		if (c.token) return { id: c.id, token: c.token, text: c.text, inferred: false };
		const read = inferredToken(inferChoice(this.acted || [], this.side), c.tokens);
		if (read === null && c.refused?.token) return { id: c.id, token: c.refused.token, text: c.refused.text, inferred: false, refused: true };
		const token = inferredToken(inferChoice(this.acted || [], this.side), c.tokens);
		return { id: c.id, token, text: c.text, inferred: token !== null };
	}

	/** Open a reader that has read every operation so far; the open decision (if any) comes back with it. */
	async rebuild() {
		this.closeReader();
		this.lost = true;
		this.decision = null;
		this.reader = await this.openReader({ room: this.room, side: this.side, name: this.name, team: this.team }, this.ops);
		const { frame, at, label } = this.reader.replayed;
		this.lost = false;
		if (!frame || this.ended) return;
		const later = this.ops.slice(at + 1);
		const f = parseFrame(frame);
		this.decisions = f.n + 1;
		if (later.some((op) => op.w && op.w.some((ln) => !PASSIVE.has(keyword(ln))))) return;
		this.decision = { frame: f, label, id: `${this.room}#${f.n}`, noted: later.some((op) => op.c !== undefined) };
		this.nameChoice();
	}

	/** Called on a timer while the reader is unreachable. True when the battle is readable again. */
	async retry() {
		if (this.dead || this.ended || !this.lost || !this.team) return false;
		try {
			await this.rebuild();
			return true;
		} catch (e) {
			if (e instanceof ReaderRefused) this.refuse(e, []);
			else if (!(e instanceof Unreachable)) throw e;
			this.lostWhy = e.message;
			return false;
		}
	}

	async commitChoice() {
		if (!this.choice || !this.decision || this.decision.noted || !this.choice.token) return;
		this.decision.noted = true;
		await this.push([{ c: this.choice.token }]);
	}

	/**
	 * The page sent our own forfeit, and the server's result never came back: the client closes the room with the forfeit
	 * ("Close after forfeiting"), and a room that was left is told nothing more. The battle is over for us all the same.
	 * Nothing here was read from the server, and `endHow.said` says so. False when the battle is already over.
	 */
	forfeited() {
		if (this.ended || this.dead) return false;
		this.ended = true;
		this.endHow = { how: 'forfeit', by: 'us', said: false };
		this.winner = this.opponent ?? null;
		this.decision = null;
		return true;
	}

	/** Something the page sent in this room (the player's click, or autoplay's own send). */
	onSent(body, auto = false) {
		// (`choice.js`: the request id is the number before the dot; the real site sends `|2.fedcba9876543210`)
		const c = splitChoice(body);
		if (!c || c.cmd === 'forfeit') return;
		const other = c.rqid !== null && this.rqid !== null && c.rqid !== this.rqid;
		// the older client takes a choice back with `/undo`, the newer one with `/undo |<request id>`
		if (c.undo) {
			if (!other) {
				this.undone = this.choice;        // (the server may refuse to take it back: then it stands, `onRefused`)
				this.choice = null;
			}
			return;
		}
		if (!c.what || other) return;         // (`other`: a late click for a request that is no longer the open one)
		// With no frame for this request yet (the reader is being rebuilt after a reload, or the box did not answer) the
		// choice is still the player's: it is kept as it was sent, and named when the frame comes (`nameChoice`). Only a
		// choice that says no request id, with no decision open, cannot be placed.
		if (!this.decision && c.rqid === null) return;
		this.undone = null;
		this.turnedDown = null;
		this.choice = { token: this.decision ? this.tokenOf(c.what) : null, text: c.what, rqid: this.rqid, auto };
	}

	/**
	 * The server refused what the player sent (`|error|[Invalid choice] …`, `[Unavailable choice] …`): that choice does not
	 * stand. A refused undo leaves the choice it tried to take back standing. "Too late" answers a click for a request
	 * that is gone, which was never taken as this request's choice.
	 */
	onRefused(ln) {
		const why = ln.slice('|error|'.length);
		if (/too late/i.test(why) || /nothing to (choose|cancel)/i.test(why)) return;
		if (/^\[Invalid choice\] Can't undo/i.test(why)) {
			if (this.undone) this.choice = this.undone;
			this.undone = null;
			return;
		}
		// (`at`: the advice that was up when it was refused; what is drawn on the client's buttons stays away until there is new advice)
		this.turnedDown = this.choice ? { ...this.choice, at: this.decision?.id ?? null } : this.turnedDown;
		this.choice = null;
		this.undone = null;
	}

	tokenOf(what) {
		return choiceToken(what, this.decision.frame.tokens, this.request);
	}
}
