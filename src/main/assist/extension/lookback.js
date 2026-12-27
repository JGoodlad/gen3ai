// THE LOOK-BACK after a game: what it is made of, and its words. Nothing here asks anything, calculates a battle or
// reads the page: a saved game's events in, the compact LOOK-BACK COPY out, and from that copy the steps, their labels
// and every sentence the panel says about a choice. The panel (`panel.js`) only draws what these functions answer.
//
// A STEP IS ONE CHOICE, not one turn: a replacement after a faint is a choice of its own. Each step is drawn from the
// LAST `shown` event of its request, the very data the panel was drawn from when the choice was made.
//
// The copy's shape (README "Saved games"; the box's `saved_games.lookback` makes the same from the game's file, and
// `testdata/lookback_fixture.json` holds the two equal):
//   {v: 1, game, head: {where, side, rated, addon, model}, end: the end event or null, marks: the game and leave marks,
//    steps: [{rqid, turn, shown: the last shown view or null, advice: {status, why, win, pick, net_pick, probs} or null,
//             decision: the decision event, marks, notes, lines: the battle's lines from that request to the next}]}
// It holds nothing the saved game does not, and never the network's raw arrays. Loaded as a plain script on the pages,
// and imported by the core (`save.js`).
(() => {
	const NOTE_MAX = 500;
	const ROOM = 'lookback';              // what a step's view names as its room: no battle room is called so
	const QUIET = new Set(['', 'error', 't:', 'request', 'sentchoice', 'inactive', 'inactiveoff']);
	const toID = (s) => String(s ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
	const pct = (p) => (p >= 0.995 && p < 1 ? '>99%' : p > 0 && p < 0.005 ? '<1%' : `${Math.round(p * 100)}%`);
	const keyword = (ln) => (typeof ln === 'string' && ln.startsWith('|') ? ln.split('|', 3)[1] : null);
	const num = (x) => typeof x === 'number' && Number.isFinite(x);

	// ------------------------------------------------------------------------------------------ the copy
	/** What the copy needs of one saved event, or null: the browser keeps these while a game runs (`save.js`). */
	function reduce(e) {
		if (!e || typeof e !== 'object') return null;
		if (e.k === 'head') return { seq: e.seq, k: 'head', where: e.where ?? null, side: e.side ?? null, rated: e.rated ?? null, versions: { addon: e.versions?.addon ?? null }, model: e.model ?? null };
		if (e.k === 'in') {
			if (e.rejoin || !Array.isArray(e.lines)) return null;         // (a reload sends the whole battle again: not a second time)
			const lines = e.lines.filter((ln) => !ln.startsWith('|request|'));
			return lines.length ? { seq: e.seq, k: 'in', lines } : null;
		}
		if (e.k === 'advice') {
			return { seq: e.seq, k: 'advice', rqid: e.rqid ?? null, status: e.status, why: e.why ?? null, win: e.win ?? null, pick: e.pick ?? null, net_pick: e.net_pick ?? null, probs: e.probs ?? null };
		}
		if (e.k === 'shown') return { seq: e.seq, k: 'shown', rqid: e.rqid ?? null, view: e.view ?? null };
		if (['decision', 'end', 'mark', 'note'].includes(e.k)) return e;
		return null;
	}

	/** The look-back copy of a game from its events (whole, or reduced: the answer is the same). */
	function copy(events, game) {
		const ev = events.map(reduce).filter(Boolean);
		const head = ev.find((e) => e.k === 'head') || null;
		const ds = ev.filter((e) => e.k === 'decision');
		const steps = ds.map((d, i) => {
			const from = d.request_seq ?? -1;
			const to = ds[i + 1] ? ds[i + 1].request_seq ?? Infinity : Infinity;
			const of = (k) => ev.filter((e) => e.k === k && e.rqid === d.rqid);
			const adv = of('advice');
			const a = adv.findLast((e) => e.status === 'ok') ?? adv.at(-1) ?? null;
			return { rqid: d.rqid, turn: d.turn, shown: of('shown').at(-1)?.view ?? null,
				advice: a ? { status: a.status, why: a.why, win: a.win, pick: a.pick, net_pick: a.net_pick, probs: a.probs } : null, decision: d,
				marks: of('mark').filter((e) => e.on === 'decision'), notes: of('note').filter((e) => e.on === 'decision'),
				lines: ev.filter((e) => e.k === 'in' && e.seq > from && e.seq <= to).flatMap((e) => e.lines) };
		});
		return { v: 1, game, head: head ? { where: head.where, side: head.side, rated: head.rated, addon: head.versions.addon, model: head.model } : null,
			end: ev.find((e) => e.k === 'end') ?? null, marks: ev.filter((e) => e.k === 'mark' && (e.on === 'game' || e.on === 'leave')), steps };
	}

	/** One event that followed the game's end (a mark, a note), added to a finished copy. True when it changed. */
	function fold(c, e) {
		if (!c || !e) return false;
		if (e.k === 'mark' && (e.on === 'game' || e.on === 'leave')) {
			c.marks.push(e);
			return true;
		}
		if ((e.k !== 'mark' && e.k !== 'note') || e.on !== 'decision') return false;
		const s = c.steps.find((x) => x.rqid === e.rqid);
		if (!s) return false;
		(e.k === 'mark' ? s.marks : s.notes).push(e);
		return true;
	}

	/** A copy that can be drawn: its shape, as far as the panel leans on it (the box's answer is looked at before use). */
	const sound = (c) => !!c && typeof c === 'object' && c.v === 1 && Array.isArray(c.steps) && Array.isArray(c.marks)
		&& c.steps.every((s) => s && typeof s === 'object' && Number.isInteger(s.turn) && Array.isArray(s.lines) && Array.isArray(s.notes) && s.decision && typeof s.decision === 'object');

	// ------------------------------------------------------------------------------------------ the steps
	/** Whether the battle went on in these lines (a move, a switch, a faint): anything but an error, a divider or a clock. */
	const acted = (lines) => lines.some((ln) => {
		const k = keyword(ln);
		return k !== null && !QUIET.has(k);
	});

	/**
	 * Every step with its place: -> [{i, rqid, turn, label, first: the first choice of its turn, inside: the battle
	 * went on between the start of its turn and this choice, after: our Pokemon that fainted before it, or null}].
	 * A choice the server refused and asked again (a switch out of a trap) is a second choice of the turn, but nothing
	 * happened in between: it is not `inside`, and the start of the turn is the moment it was made at.
	 */
	function steps(c) {
		const n = c.steps.length;
		const side = c.head?.side || 'p1';
		const out = [];
		c.steps.forEach((s, i) => {
			const prev = out[i - 1];
			const same = !!prev && prev.turn === s.turn;
			const inside = same && (prev.inside || acted(c.steps[i - 1].lines));
			let after = null;
			if (inside) {
				for (let j = i - 1; j >= 0 && c.steps[j].turn === s.turn && !after; j--) {
					const ln = c.steps[j].lines.findLast((x) => x.startsWith(`|faint|${side}`));
					if (ln) after = ln.split('|')[2].replace(/^p[12][a-c]?: /, '');
				}
			}
			out.push({ i, rqid: s.rqid, turn: s.turn, label: `Turn ${s.turn} (choice ${i + 1} of ${n})`, first: !same, inside, after });
		});
		return out;
	}

	/** The first choice of a turn (where Showdown's own controls put the picture): its index; -1, the summary, before turn 1. */
	function follow(c, turn) {
		if (!Number.isInteger(turn) || turn < 1 || !c.steps.length) return -1;
		const at = c.steps.findIndex((s) => s.turn >= turn);
		return at < 0 ? c.steps.length - 1 : at;
	}

	/** A choice that was SEEN and was not our pick. One that was not seen is neither agreement nor disagreement. */
	const disagreed = (s) => s.decision?.seen === true && s.decision.agreed === false;
	const nextDisagreement = (c, from) => c.steps.findIndex((s, i) => i > from && disagreed(s));

	// ------------------------------------------------------------------------------------------ the three lines
	const tokenWords = (t) => (typeof t !== 'string' ? null : t.startsWith('switch ') ? `switch to ${t.slice(7)}` : t.startsWith('move ') ? t.slice(5) : t);
	const label = (s, token) => {
		const r = (s.shown?.pick || []).find((x) => x.token === token);
		return r ? String(r.label).replace(/^Switch to /, 'switch to ') : tokenWords(token);
	};
	const NO_ADVICE = { halted: 'advice was stopped', unreachable: 'the box did not answer', no_model: 'no model was ready', refused: 'the add-on could not read this battle', dead: 'the add-on could not read this battle' };

	/** Why a choice has no advice, in words with the saved reason; null when it has advice. */
	function noAdvice(s) {
		const a = s.advice;
		if (a?.status === 'ok' && s.shown) return null;
		if (!a) return 'no advice was saved for this choice';
		if (a.status === 'ok') return 'the panel was not drawn at this choice';
		return `no advice at this choice: ${a.why || NO_ADVICE[a.status] || a.status}`;
	}

	/**
	 * "You chose X", against our pick. The saved decision's `seen`, `final`, `inferred` and `agreed` are taken as they
	 * are in the file. -> {kind, said: [what you did, how it stands against our pick or null]}; kind is
	 * 'agreed' | 'differed' | 'read' (not seen, read from the battle) | 'unseen' | 'noadvice'.
	 */
	function chose(c, i) {
		const s = c.steps[i];
		const d = s.decision || {};
		const pick = d.pick ?? s.advice?.pick ?? null;
		const p = pick === null ? null : (s.shown?.pick || []).find((x) => x.token === pick)?.p ?? s.advice?.probs?.[pick] ?? null;
		const ours = pick === null ? null : `our pick was ${label(s, pick)}${num(p) ? ` (${pct(p)})` : ''}`;
		const none = noAdvice(s);
		if (d.seen === true) {
			const marked = ['sure', 'unsure', 'testing'].includes(d.mark) ? ` (marked "${d.mark}")` : '';
			const what = (d.final ? label(s, d.final) : String(d.final_text ?? '').replace(/^\/(choose )?/, '').replace(/\|.*$/, '') || 'something the add-on has no name for') + marked;
			if (d.agreed === true) return { kind: 'agreed', said: [`You chose ${what}`, 'our pick too'] };
			if (d.agreed === false) return { kind: 'differed', said: [`You chose ${what}`, ours] };
			return { kind: 'noadvice', said: [`You chose ${what}`, none || ours] };
		}
		if (d.inferred) return { kind: 'read', said: [`You chose ${label(s, d.inferred)}`, ['read from the battle, not a click', ours || none].filter(Boolean).join(' · ')] };
		const last = (d.choices || []).at(-1);
		const how = i === c.steps.length - 1 && c.end?.how === 'forfeit' && c.end.by === 'us' ? 'You forfeited here'
			: last?.outcome === 'refused' ? `The server refused ${label(s, last.token) || String(last.text ?? '').replace(/^\/(choose )?/, '').replace(/\|.*$/, '')}` : 'Your choice was not seen';
		return { kind: 'unseen', said: [how, ours || none] };
	}

	/**
	 * "They did Z", with what was expected and its percentage: from the NEXT step's saved last-turn data when it is
	 * about this choice, else from the battle's own lines and this step's own saved expectation.
	 * -> {said: [what they did, what was expected or null], hit: true | false | null}
	 */
	function they(c, i) {
		const s = c.steps[i];
		const next = c.steps[i + 1];
		if (s.shown?.forced) return { said: ['They had no choice here', 'you were replacing a Pokémon'], hit: null };
		const l = next?.shown?.last;
		const t = l && l.turn === s.turn ? l.theirs : null;
		if (t?.text) {
			return { said: [`They ${t.text}${num(t.modelP) ? ` (${pct(t.modelP)})` : ''}`, t.modelHit ? 'as expected' : `expected ${t.model}${num(t.modelTopP) ? ` (${pct(t.modelTopP)})` : ''}`], hit: !!t.modelHit };
		}
		const them = c.head?.side === 'p2' ? 'p1' : 'p2';
		const did = s.lines.map((ln) => ln.split('|')).find((f) => ['move', 'switch', 'cant'].includes(f[1]) && String(f[2]).startsWith(`${them}a`));
		if (!did) return { said: [i === c.steps.length - 1 && c.end ? 'They did not act before the game ended' : 'The battle does not show what they chose', null], hit: null };
		if (did[1] === 'cant') return { said: ['They could not move', null], hit: null };
		const name = did[1] === 'move' ? did[3] : String(did[3]).split(',')[0];
		const top = (s.shown?.intent || [])[0];
		const same = top && (did[1] === 'move' ? top.kind === 'move' && (toID(name) === top.id || (toID(name).startsWith('hiddenpower') && String(top.id).startsWith('hiddenpower')))
			: top.kind === 'switch' && toID(name) === top.id);
		return { said: [did[1] === 'move' ? `They used ${name}` : `They switched to ${name}`, !top ? null : same ? `as expected (${pct(top.p)})` : `expected ${top.label} (${pct(top.p)})`], hit: top ? !!same : null };
	}

	/** One line of the battle as a person would say it (`saved_games.line_in_words`, with "our" and "their"); '' for a line with nothing to say. */
	function lineInWords(line, side) {
		const f = line.split('|').slice(1);
		const kw = f[0] ?? '';
		const a = f.slice(1);
		const w = (ident) => {
			const m = /^(?:\[of\] )?(p[12])[a-c]?: (.*)$/.exec(ident ?? '');
			return m ? `${m[1] === side ? 'our' : 'their'} ${m[2]}` : String(ident ?? '');
		};
		const bare = (t) => String(t).replace(/[[\]]/g, '');
		if (a.length < { move: 2, switch: 3, drag: 3, '-damage': 2, '-heal': 2, faint: 1, cant: 2, '-status': 2, '-curestatus': 2, '-boost': 3, '-unboost': 3, win: 1 }[kw]) return '';
		if (kw === 'move') return `${w(a[0])} used ${a[1]}${a.length > 3 ? ` (${a.slice(3).map(bare).join(', ')})` : ''}`;
		if (kw === 'switch' || kw === 'drag') return `${w(a[0])} (${a[1].split(',')[0]}) ${kw === 'switch' ? 'came in' : 'was dragged in'} at ${a[2]}`;
		if (kw === '-damage' || kw === '-heal') return `${w(a[0])} ${kw === '-damage' ? 'went down' : 'went up'} to ${a[1]}${a.length > 2 ? ` (${bare(a[2])})` : ''}`;
		if (kw === 'faint') return `${w(a[0])} fainted`;
		if (kw === 'cant') return `${w(a[0])} could not move (${a[1]})`;
		if (kw === '-status' || kw === '-curestatus') return `${w(a[0])} ${kw === '-status' ? 'is now' : 'is no longer'} ${a[1]}`;
		if (kw === '-boost' || kw === '-unboost') return `${w(a[0])}: ${a[1]} ${kw === '-boost' ? '+' : '-'}${a[2]}`;
		const paren = { '-crit': 'a critical hit', '-supereffective': 'super effective', '-resisted': 'not very effective', '-immune': 'no effect', '-miss': 'it missed', '-fail': 'it failed' }[kw];
		if (paren) return `(${paren})`;
		if (kw === 'win') return `${a[0]} won the game`;
		if (kw === 'tie') return 'the game ended in a tie';
		if (kw === '-message' || kw === 'message') return a.join('|');
		// what stands on a side, the weather, and what starts and ends on a Pokemon, each as a few words
		const what = (t) => bare(t ?? '').replace(/^(move|ability|item): /, '');
		const whose = /^(p[12])/.exec(a[0] ?? '')?.[1] === side ? 'our' : 'their';
		if (kw === '-sidestart' || kw === '-sideend') return a.length < 2 ? '' : `${what(a[1])} ${kw === '-sidestart' ? 'went up' : 'ended'} on ${whose} side`;
		if (kw === '-weather') return a[0] === 'none' ? 'the weather cleared' : a[1] === '[upkeep]' || !a[0] ? '' : `the weather turned to ${a[0]}`;
		if (kw === '-start' || kw === '-end') return a.length < 2 ? '' : `${w(a[0])}: ${what(a[1])} ${kw === '-start' ? 'started' : 'ended'}`;
		if (kw === '-item' || kw === '-enditem') return a.length < 2 ? '' : `${w(a[0])} ${kw === '-item' ? 'holds' : 'lost its'} ${a[1]}`;
		if (kw === '-ability') return a.length < 2 ? '' : `${w(a[0])} has ${a[1]}`;
		if (kw === '-mustrecharge') return `${w(a[0])} must recharge`;
		if (kw.startsWith('-') && a.length) return `${w(a[0])}: ${a.slice(1).map(what).join(', ') || kw.slice(1)}`;
		return '';
	}

	/** "What followed": the battle's own lines after this choice, in plain words, up to the next choice. */
	const followed = (c, i) => {
		const side = c.head?.side || 'p1';
		return c.steps[i].lines.map((ln) => lineInWords(ln, side)).filter(Boolean).map((t) => t[0].toUpperCase() + t.slice(1));
	};

	// ------------------------------------------------------------------------------------------ the notes
	/** The owner's own words on a choice: the LAST note of that kind counts, and an empty one withdraws it. `why`:
	 *  'reason', or 'answer' with the question's id. -> the text, or ''. */
	function noteOf(s, why, askId = null) {
		const n = s.notes.findLast((e) => e.why === why && (why !== 'answer' || e.asked?.id === askId));
		return typeof n?.text === 'string' ? n.text : '';
	}

	/** A note as the saved game holds it (README "Saved games", the `note` event), or null when it cannot be one. */
	function noteEvent({ rqid, turn, text, why, asked }) {
		if (!Number.isInteger(rqid) || !Number.isInteger(turn) || typeof text !== 'string' || (why !== 'reason' && why !== 'answer')) return null;
		const ev = { on: 'decision', rqid, turn, text: text.slice(0, NOTE_MAX), why };
		if (why === 'answer') {
			if (!ask({ ...asked, rqid })) return null;
			ev.asked = { id: asked.id, text: asked.text };
		}
		return ev;
	}

	/** The box's one question about a game, when it is one: {id, rqid, text}; else null. */
	function ask(x) {
		return x && typeof x === 'object' && typeof x.id === 'string' && /^[a-z0-9-]{1,40}$/.test(x.id) && Number.isInteger(x.rqid) && typeof x.text === 'string' && x.text.length > 0 && x.text.length <= 300
			? { id: x.id, rqid: x.rqid, text: x.text } : null;
	}

	// ------------------------------------------------------------------------------------------ the summary
	/** The win estimate over the game: one point for each choice that has one. */
	const winLine = (c) => c.steps.map((s, i) => ({ i, win: s.advice?.win })).filter((x) => num(x.win));

	/**
	 * Where things stand on the win estimate's line, in pixels of its drawing: the ONE place that says so, for drawing
	 * it and for reading a pointer's place back. n: the game's choices, every one of them, also those with no estimate.
	 * The scale is always 0 to 100 %. `named`: tall enough to write 100, 50 and 0 beside it.
	 * -> {named, x0, x1, x(i), y(win), at(px): the choice nearest to that place, never outside the game}
	 */
	function chart(width, height, n) {
		const named = height >= 60;
		const [x0, x1] = [named ? 25 : 6, width - 7];
		const pad = named ? 7 : 5;
		return { named, x0, x1, x: (i) => (n > 1 ? x0 + ((x1 - x0) * i) / (n - 1) : (x0 + x1) / 2), y: (win) => pad + (height - 2 * pad) * (1 - win),
			at: (px) => Math.min(n - 1, Math.max(0, Math.round(((px - x0) / (x1 - x0)) * (n - 1)))) };
	}

	/**
	 * How tall the line may be, best first, for a panel that has `room` px of window to stand in. The line gives way
	 * before the decision does: the panel goes down these at a density before it draws the decision more compactly, and 0
	 * (no line) is the last. `short`: the decision is drawn in its few-line form already; `first`: the first page, which
	 * always has the line. 36 px is what the line had before 1.4.7: where it fitted, it still does.
	 */
	function chartHeights(room, { short = false, first = false } = {}) {
		const tall = room >= 1100 ? 132 : room >= 800 ? 96 : room >= 680 ? 64 : 36;
		const down = [132, 96, 64, 36].filter((x) => x <= tall);
		return first || !short ? down : room >= 680 ? [...down, 0] : [0];
	}

	/** Whether the game is marked inconclusive: its last game mark says so (`saved_games.inconclusive`). */
	const inconclusive = (c) => c.marks.findLast((e) => e.on === 'game' && e.mark === 'inconclusive')?.set === true;

	/**
	 * The first page: -> {end, turns, marked, choices: how many, judged: seen with a pick to compare, ours: of those,
	 * our pick, unseen, read: of the unseen, read from the battle, noAdvice, moves: the three largest moves of the win
	 * estimate between consecutive choices [{i: the choice it followed, from, to}], disagreements}
	 */
	function summary(c) {
		const d = c.steps.map((s) => s.decision || {});
		const judged = d.filter((x) => x.seen === true && typeof x.agreed === 'boolean');
		const unseen = d.filter((x) => x.seen !== true);
		const moves = [];
		c.steps.forEach((s, i) => {
			const [a, b] = [s.advice?.win, c.steps[i + 1]?.advice?.win];
			if (num(a) && num(b)) moves.push({ i, from: a, to: b });
		});
		moves.sort((x, y) => Math.abs(y.to - y.from) - Math.abs(x.to - x.from) || x.i - y.i);
		return { end: c.end, turns: c.end?.turns ?? Math.max(0, ...c.steps.map((s) => s.turn)), marked: inconclusive(c), choices: d.length, judged: judged.length, ours: judged.filter((x) => x.agreed).length,
			unseen: unseen.length, read: unseen.filter((x) => x.inferred).length, noAdvice: d.filter((x) => x.seen === true && typeof x.agreed !== 'boolean').length,
			moves: moves.slice(0, 3), disagreements: c.steps.filter(disagreed).length };
	}

	/** The summary's sentence about the choices. */
	function countsInWords(m) {
		const n = (k, one, many) => `${k} ${k === 1 ? one : many}`;
		const out = [m.judged ? `${m.ours} of ${n(m.judged, 'choice was', 'choices were')} our pick.` : 'No choice of yours could be set against our pick.'];
		if (m.unseen) out.push(`${n(m.unseen, 'choice was', 'choices were')} not seen${m.read ? ` (${m.read} read from the battle, not a click)` : ''}: neither agreement nor disagreement.`);
		if (m.noAdvice) out.push(`${n(m.noAdvice, 'choice', 'choices')} had no advice.`);
		return out;
	}

	// ------------------------------------------------------------------------------------------ Showdown's own picture
	/**
	 * The one line about Showdown's own battle picture: where it is against the choice on screen. The panel never shows
	 * one turn while the picture shows another without this line saying so.
	 *   st    the step's place (`steps`), or null on the summary
	 *   room  the battle room of this game on this page, or null (the page was reloaded, the room closed)
	 *   pic   what `picture.js` last answered: {ok, turn, why, atStart, paused, atEnd, by: 'goto' | 'moved'}, or null
	 *   late  asked, and no answer in time
	 * -> {text, tone: 'ok' | 'warn' | 'off'} or null (nothing to say)
	 */
	function pictureLine({ st, room, pic, late = false }) {
		if (!room) return { text: 'This look-back works alone: the battle of this game is not open on this page, so Showdown\'s picture is not moved.', tone: 'off' };
		if (!pic) return late ? { text: 'Showdown\'s picture was not moved: the page did not answer.', tone: 'warn' } : null;
		if (!pic.ok) {
			if (pic.why === 'not available here') return { text: 'Showdown\'s picture of this game is no longer on this page.', tone: 'warn' };
			if (!st) return null;
			return Number.isInteger(pic.turn) && pic.turn !== st.turn ? { text: `Showdown's picture is at turn ${pic.turn}, not turn ${st.turn}: ${pic.why}.`, tone: 'warn' }
				: { text: `Showdown's picture was not moved: ${pic.why}.`, tone: 'warn' };
		}
		if (!st) return null;
		if (pic.turn !== st.turn) return { text: `Showdown's picture is at turn ${pic.turn}.`, tone: 'warn' };
		const start = pic.by === 'goto' || pic.atStart === true;
		if (!start) return { text: pic.atEnd ? `Showdown's picture is at the end of the game (turn ${pic.turn}).` : pic.paused === false ? `Showdown's picture is playing turn ${pic.turn}.` : `Showdown's picture is inside turn ${pic.turn}.`, tone: 'warn' };
		if (st.inside) return { text: `Showdown's picture shows the start of turn ${st.turn}; this choice came ${st.after ? `after ${st.after} fainted` : 'later in that turn'}.`, tone: 'warn' };
		return { text: `Showdown's picture shows the start of turn ${st.turn}.`, tone: 'ok' };
	}

	// ------------------------------------------------------------------------------------------ the box's reports
	/**
	 * A report of the box's for one of the look-back's places (`luck` for the game, `turns[rqid]` for a choice), as
	 * plain text: a string, a list of strings, or {title, lines}. -> {title, lines} or null. A place is drawn only for
	 * a key that is there and holds one of these: no placeholder, no empty heading.
	 */
	function report(x) {
		const text = (t) => (typeof t === 'string' && t.trim() ? t.slice(0, 600) : null);
		if (typeof x === 'string') return text(x) ? { title: null, lines: [text(x)] } : null;
		const lines = (Array.isArray(x) ? x : x && typeof x === 'object' && Array.isArray(x.lines) ? x.lines : []).map(text).filter(Boolean).slice(0, 12);
		return lines.length ? { title: Array.isArray(x) ? null : text(x.title), lines } : null;
	}
	/** The box's written review of the game, as the paragraphs and lines it was written in; null when there is none. */
	const review = (x) => (typeof x === 'string' && x.trim() ? x.trim().slice(0, 6000).split('\n').map((t) => t.trimEnd()) : null);
	const stepReport = (turns, rqid) => (turns && typeof turns === 'object' && !Array.isArray(turns) && Object.hasOwn(turns, String(rqid)) ? report(turns[String(rqid)]) : null);

	// ------------------------------------------------------------------------------------------ a step as the panel draws it
	/** The view a step is drawn from: the saved one as it is, with what belongs to a live turn taken off. */
	const view = (s) => (s.shown ? { ...s.shown, room: ROOM, id: `${ROOM}#${s.rqid}`, status: 'ready', lookback: true, chosen: null, turnedDown: false, tally: { turns: 0, guessed: 0 }, guessFirst: false,
		saving: null, rules: false, halt: null, autoplay: false, controls: null } : null);

	globalThis.Gen3Lookback = { NOTE_MAX, ROOM, reduce, copy, fold, sound, steps, follow, disagreed, nextDisagreement, noAdvice, chose, they, lineInWords, followed, noteOf, noteEvent, ask, winLine, chart, chartHeights,
		inconclusive, summary, countsInWords, pictureLine, report, review, stepReport, view, pct };
})();
