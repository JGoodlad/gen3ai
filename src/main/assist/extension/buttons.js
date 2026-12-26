// Our pick on Showdown's OWN buttons: a ring round the button of the first pick, and a small rank beside the top three
// ("1 (88%)"). They are drawn from the same rows as "Our pick" in the panel (`advice.js`), never worked out again.
//
// Nothing of the client's is touched. The ring and the ranks are elements of the add-on's own layer, laid over the
// page at the buttons' places: no attribute, class or child is ever added to a button of the client's, so its own
// redraws (and another add-on's) cannot be disturbed, and ours are simply laid again. The ring takes no click (the
// click goes to the button under it). A rank sits just outside its button, above its right end, or below it when the
// client has words or a control there (its "You might be trapped" line stands above the switch row in one client and
// below it in the other): it covers no text and no control of the client's, and a rank with no such place is left
// out. It can be hovered for what it means.
//
// A button is matched BY THE REQUEST, never by its place or its words alone: the client's own slot number of the
// button (its `value` or its command) and the client's own tooltip key must both be the request's for that slot,
// for EVERY button of the menu. If one does not match, or the menus are not found, nothing is drawn at all, and
// everything else in the add-on carries on.
//
// ROOM FOR THE RING. Showdown's buttons stand 4 px apart, and a ring between them feels tight. While this setting is on,
// one stylesheet of the add-on's gives them air: 10 px between the move buttons and 8 px between the switch buttons
// (each button a few pixels narrower, so every button keeps its left edge and the row its length), and, in a window
// tall enough, room above each row for the ranks. Looks only: the same buttons, in the same order, pressed the same
// way. It is in place from the page's load, so nothing moves while a person aims; it is put in or taken out only
// between turns, never with a choice open. It is used only on a page whose buttons have been seen, unchanged, at
// exactly the sizes this rule was made for, times the scale the person gave the battle side (`split.js`: its zoom
// scales this stylesheet's own sizes with everything else); and if a row ever breaks onto a second line, leaves its box
// or the window with it, it is taken out at once and stays out until the window changes. Without it the ring is drawn
// inside the button's edge instead of round it.
//
// THE MARKS. Under each of the client's move and switch buttons that can be pressed stand three small buttons of the
// add-on's: "sure", "unsure", "testing". One click on a mark plays the action of the button above it AND saves the mark.
// This file only draws them, in the same layer, and hands a click to `press.js` (the one file that presses a control of
// the client). So that nothing of the client's moves while a person aims, the room for them is always there: the same
// one stylesheet keeps 26 px free under both rows from the page's load, with or without marks in it, under the same rules
// as the room for the ring (`fitPage`). The client's own words under a row (its trapped warning) come after that room. Where
// the room is not there (the first turn on a page never seen, the setting just switched on, a page of other sizes) the
// marks stand in ONE STRIP below everything of the client's, each button's three in its own column with its name, and
// nothing moves to make room. In a window too low for either there are none. They are shown only for a battle the person
// plays, with a choice open, whose game is being saved: a mark that could not be kept is never offered.
//
// What is drawn belongs to ONE request: the advice names the request it answers, and the page itself reads the number
// of the request it passed on last for that room (`sawIn`). When the two differ (a new turn has begun and the advice
// for it is not here yet) nothing is drawn. The layer lies below the client's own popups and tooltips.
(() => {
	const id = (s) => String(s ?? '').toLowerCase().replace(/[^a-z0-9]+/g, '');
	const text = (e) => String(e?.textContent || '').replace(/\s+/g, ' ').trim();
	const pct = (p) => (p >= 0.995 && p < 1 ? '>99%' : `${Math.round(p * 100)}%`);
	/** A rank is shown for a row the network gives at least this much. */
	const LEAST = 0.01;
	const TOP = 3;

	/**
	 * Showdown's own move and switch buttons of one battle room, each with the request's slot it stands for; or null
	 * when anything about them is not exactly what the request says.
	 * room      the room's element
	 * controls  {moves: [{n, name, disabled}], switches: [{i, name, species, active}]}: the open request, as the core read it
	 * -> {moves: Map(n -> button), switches: Map(i -> button)}
	 */
	function match(room, controls) {
		if (!room || !controls) return null;
		const box = room.querySelector('.battle-controls');
		if (!box) return null;
		const out = { moves: new Map(), switches: new Map() };
		const menu = (cls) => {
			const m = box.querySelectorAll(cls);
			return m.length === 1 ? [...m[0].querySelectorAll('button')] : m.length ? null : [];
		};
		const moves = menu('.movemenu');
		const switches = menu('.switchmenu');
		if (!moves || !switches || (!moves.length && !switches.length)) return null;
		// the older client says the slot in `value`, the newer one in its command; both carry the same tooltip key
		const slot = (b, what) => {
			const cmd = new RegExp(`^/${what} (\\d+)$`).exec(b.getAttribute('data-cmd') || '');
			if (cmd) return Number(cmd[1]);
			const v = b.getAttribute('value');
			return ['chooseMove', 'chooseSwitch', 'chooseDisabled'].includes(b.getAttribute('name')) && /^\d+$/.test(v || '') ? Number(v) + (what === 'switch' ? 1 : 0) : null;
		};
		if (moves.length) {
			if (moves.length !== controls.moves.length) return null;
			for (const b of moves) {
				const tip = /^move\|(.*)\|\d+$/.exec(b.getAttribute('data-tooltip') || '');
				if (!tip) return null;
				// (the request names a Hidden Power with its power, "Hidden Power Ice 70"; the client may leave the power out)
				const same = (m) => id(tip[1]) === id(m.name) || id(tip[1]) === id(m.name.replace(/ \d+$/, ''));
				let n = slot(b, 'move');
				// a move that cannot be chosen carries no slot in the older client (a disabled button with only its tooltip key):
				// it is the request's one move of that name that no other button stands for, and nothing is drawn on it
				if (n === null) {
					const free = controls.moves.filter((m) => same(m) && !out.moves.has(m.n));
					if (free.length !== 1 || !b.disabled) return null;
					n = free[0].n;
				}
				const want = controls.moves.find((m) => m.n === n);
				if (!want || !same(want) || out.moves.has(n)) return null;
				out.moves.set(n, b);
			}
		}
		if (switches.length) {
			if (switches.length !== controls.switches.length) return null;
			for (const b of switches) {
				const tip = /^switchpokemon\|(\d+)$/.exec(b.getAttribute('data-tooltip') || '');
				if (!tip) return null;
				const i = Number(tip[1]);
				const want = controls.switches.find((m) => m.i === i);
				// (the active Pokemon's own button is disabled and carries no slot in the older client)
				const n = slot(b, 'switch');
				const names = want ? [want.name, want.species].map(id) : [];
				if (!want || (n !== null && n !== i + 1) || !names.includes(id(text(b))) || out.switches.has(i)) return null;
				out.switches.set(i, b);
			}
		}
		return out;
	}

	/**
	 * What to draw for a view of the panel: [{token, rank (1..3 or null), ring, dashed, p, why}], or [] when nothing may
	 * be shown: while a turn is read, with no advice, before a guess in "Guess first", once a choice is made, after a
	 * choice the server refused (until new advice), or when the setting is off.
	 */
	function plan(v) {
		if (!v || v.status !== 'ready' || v.hidden || v.chosen || v.turnedDown || v.onButtons === false || !v.pick?.length || !v.controls) return [];
		return v.pick.map((r, k) => ({ token: r.token, at: placeOf(r, v.controls), p: r.p, ring: k === 0, rank: k < TOP && (r.p >= LEAST || k === 0) ? k + 1 : null, dashed: !!r.unsure,
			why: r.mark?.kind === 'trapped' ? 'it is probably trapped' : r.mark?.kind === 'cannot' ? 'it probably cannot be used'
				: r.dead && r.swap ? 'it does little or nothing to their active Pokémon and is for the switch the network expects'
				: r.dead ? 'it does little or nothing to their active Pokémon' : r.unsure ? 'it may well not work' : null }))
			.filter((r) => r.at && (r.ring || r.rank));
	}

	/** The request's slot a row of our pick stands for: {move: n} (1 to 4, as the request lists its moves) or
	 *  {switch: i} (the Pokemon's place in the request's side); null when the request does not say with certainty. */
	function placeOf(r, controls) {
		if (r.kind === 'move') {
			// (the reader's actions 6 to 9 are the request's four moves in order; 10 is Struggle, the only move when it is offered)
			const n = r.idx >= 6 && r.idx <= 9 ? r.idx - 5 : r.idx === 10 && controls.moves.length === 1 && id(controls.moves[0].name) === 'struggle' ? 1 : null;
			return n !== null && controls.moves.some((m) => m.n === n) ? { move: n } : null;
		}
		if (r.kind === 'switch') {
			const named = controls.switches.filter((m) => m.name === r.nick);
			return named.length === 1 && !named[0].active ? { switch: named[0].i } : null;
		}
		return null;
	}

	// ---- the marks. Quiet at rest (a light fill, or a dark one on the client's dark theme, grey words, a thin coloured edge)
	// and in full colour under the pointer: the ring and the ranks stay the strongest thing on the client's buttons.
	const MARKS = ['sure', 'unsure', 'testing'];
	const SAYS = { sure: 'you are sure of this choice', unsure: 'you are not sure of it', testing: 'you are trying something out' };
	/** At the client's own size: a mark's height, its least distance to anything of the client's, the distance between two
	 *  marks, the room under a row that these make, and the height of a name in the strip. All of it grows with the battle side. */
	const MARK = { h: 16, clear: 5, between: 2, name: 13 };
	const ROOM_FOR_MARKS = MARK.clear + MARK.h + MARK.clear;
	/** The share of a button's width each mark has: thirds under a move; under a narrow switch button by the words' lengths. */
	const SHARE = { move: [1 / 3, 1 / 3, 1 / 3], switch: [24 / 94, 35 / 94, 35 / 94] };

	const pressable = (b) => !b.disabled && !/\bdisabled\b/.test(b.className || '') && b.getAttribute('aria-disabled') !== 'true' && b.getClientRects().length > 0;
	const crosses = (a, o) => a.left < o.right && a.right > o.left && a.top < o.bottom && a.bottom > o.top;

	/** Whether marks may be shown for a view: a battle the person plays, a choice open and not made, the setting on, and the
	 *  game being saved (`save.js` `status`). */
	const marking = (v) => !!v && v.status === 'ready' && v.mine === true && !v.chosen && v.marks !== false && !v.autoplay && !!v.controls
		&& !!v.saving && !['notsaved', 'failed', 'paused'].includes(v.saving.state);

	/**
	 * Where the marks of one room go. rows: [{kind: 'move' | 'switch', box, ...}], the client's buttons that can be pressed;
	 * others: the box of every control and every piece of text of the client's; k: the battle side's scale; low: the window's height.
	 * -> {way: 'under' | 'strip' | null (no place in this window), placed: [{...row, marks: [{mark, box}], name: box | null}]}
	 */
	function placeMarks(rows, others, k = 1, low = Infinity) {
		const [height, clear, between] = [MARK.h * k, MARK.clear * k, MARK.between * k];
		const three = (r, top) => {
			let left = r.box.left;
			return MARKS.map((mark, i) => {
				const w = (r.box.right - r.box.left - 2 * between) * SHARE[r.kind][i];
				const box = { left, top, right: left + w, bottom: top + height };
				left += w + between;
				return { mark, box };
			});
		};
		const inView = (ps) => ps.every((r) => r.marks.every((m) => m.box.bottom <= low));
		const under = rows.map((r) => ({ ...r, marks: three(r, r.box.bottom + clear), name: null }));
		// (half a pixel to spare: the browser places a zoomed button on fractions of one)
		const near = (b) => ({ left: b.left, right: b.right, top: b.top - clear + 0.5, bottom: b.bottom + clear - 0.5 });
		if (rows.length && under.every((r) => r.marks.every((m) => !others.some((o) => crosses(near(m.box), o))))) return inView(under) ? { way: 'under', placed: under } : { way: null, placed: [] };
		// the strip, below everything of the client's: each button's marks in its own column, under its name
		let top = Math.max(...others.map((o) => o.bottom)) + 8 * k;
		const strip = [];
		for (const kind of ['move', 'switch']) {
			const rs = rows.filter((r) => r.kind === kind);
			for (const r of rs) strip.push({ ...r, marks: three(r, top + MARK.name * k), name: { left: r.box.left, top, right: r.box.right, bottom: top + MARK.name * k } });
			if (rs.length) top += (MARK.name + MARK.h + 8) * k;
		}
		// (a client's row on two lines would put two buttons in one column: then there is no strip either)
		const apart = strip.every((a, i) => strip.every((b, j) => i >= j || !crosses({ ...a.name, bottom: a.marks[0].box.bottom }, { ...b.name, bottom: b.marks[0].box.bottom })));
		return strip.length && apart && inView(strip) ? { way: 'strip', placed: strip } : { way: null, placed: [] };
	}

	const NTH = ['first', 'second', 'third'];
	/** The room a rank takes (its words are never wider), and its height. */
	const RANK_W = 58;
	const RANK_H = 14;

	/** Where the client's own words stand inside an element: the box of every line of every piece of its text. */
	function textBoxes(doc, el) {
		const out = [];
		if (!el) return out;
		const walk = doc.createTreeWalker(el, 4);         // NodeFilter.SHOW_TEXT
		const range = doc.createRange();
		for (let n = walk.nextNode(); n; n = walk.nextNode()) {
			if (!n.nodeValue.trim()) continue;
			range.selectNodeContents(n);
			for (const b of range.getClientRects()) if (b.width > 0 && b.height > 0) out.push(b);
		}
		return out;
	}
	const CSS = `
:host { all: initial; }
.layer { position: fixed; inset: 0; pointer-events: none; font: 10.5px/1.25 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
.ring { position: fixed; border: 2px solid #3fae7a; border-radius: 6px; box-sizing: border-box; pointer-events: none; }
.ring.dashed { border-style: dashed; border-color: #c79a3a; }
.rank { position: fixed; box-sizing: border-box; height: 14px; padding: 0 4px; border-radius: 4px; background: #14171c; color: #fff; border: 1px solid #3fae7a; white-space: nowrap; font-weight: 650; pointer-events: auto; cursor: default; }
.rank i { font-style: normal; font-weight: 400; color: #9aa3b0; margin-left: 3px; }
.rank.dashed { border-style: dashed; border-color: #c79a3a; background: #1f1b12; }
.mark { position: fixed; box-sizing: border-box; margin: 0; padding: 0; border: 1px solid; border-radius: 4px; background: #f3f4f6; color: #4b5361; font-family: Arial, Helvetica, sans-serif; line-height: 1; text-align: center; white-space: nowrap; overflow: hidden; cursor: pointer; pointer-events: auto; }
.mark[data-mark=sure] { border-color: #7cc4a1; }
.mark[data-mark=unsure] { border-color: #d9bd80; }
.mark[data-mark=testing] { border-color: #a3b5e2; }
.name { position: fixed; box-sizing: border-box; padding: 0 2px; background: #f3f4f6d9; color: #4b5361; border-radius: 3px; font-family: Arial, Helvetica, sans-serif; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: center; pointer-events: none; }
.dark .mark { background: #2b3038; color: #b4bcc8; }
.dark .mark[data-mark=sure] { border-color: #3c7a5d; }
.dark .mark[data-mark=unsure] { border-color: #7f6a3a; }
.dark .mark[data-mark=testing] { border-color: #53679a; }
.dark .name { background: #2b3038d9; color: #b4bcc8; }
.mark.mark[data-mark=sure]:is(:hover, :focus-visible) { background: #20754d; border-color: #20754d; color: #fff; }
.mark.mark[data-mark=unsure]:is(:hover, :focus-visible) { background: #e0ac3f; border-color: #e0ac3f; color: #1d1a12; }
.mark.mark[data-mark=testing]:is(:hover, :focus-visible) { background: #3b5cb0; border-color: #3b5cb0; color: #fff; }
.said { position: fixed; box-sizing: border-box; padding: 3px 7px; border-radius: 4px; background: #14171c; color: #f0c674; border: 1px solid #c79a3a; pointer-events: none; }
`;

	/** The client's own popups and overlays lie at level 20 and its tooltips above that: ours stays below both. */
	const LEVEL = 15;

	// ---- room for the ring: the one stylesheet
	/** The client's own sizes this rule was made for (both public clients): the controls box, a move button and its
	 *  step to the next, a switch button and its step. */
	const THEIRS = { box: 640, move: 155, moveStep: 159, sw: 102, swStep: 106 };
	/** The same steps, with narrower buttons: 10 px between moves, 8 px between switches (a switch button narrower than
	 *  98 px cuts the last letter of the widest names, "Salamence"); the room above a row for a rank, in a tall window. */
	const OURS = { move: 149, sw: 98, above: 18, tall: 700 };
	/** From the battle picture's top to the end of the client's switch row, at its own size (measured in both clients). */
	const ROWS = 530;
	const RING_CSS = `.battle-controls .movemenu button { width: ${OURS.move}px !important; margin-right: ${THEIRS.moveStep - OURS.move}px !important; }
.battle-controls .switchmenu button { width: ${OURS.sw}px !important; margin-right: ${THEIRS.swStep - OURS.sw}px !important; }
@media (min-height: ${OURS.tall}px) { .battle-controls .movemenu button, .battle-controls .switchmenu button { margin-top: ${OURS.above}px !important; } }`;
	const MARKS_CSS = `.battle-controls .movemenu button, .battle-controls .switchmenu button { margin-bottom: ${ROOM_FOR_MARKS}px !important; }`;
	const KEY_RING = 'gen3ai-ring';
	const KEY_MARKS = 'gen3ai-marks';
	const KEY_PAGE = 'gen3ai-page';
	/** What "this page's buttons were seen at the sizes the rule was made for" is remembered as. */
	const SEEN = `${THEIRS.box}:${THEIRS.move}/${THEIRS.moveStep}:${THEIRS.sw}/${THEIRS.swStep}`;

	globalThis.Gen3Buttons = class {
		/** store: where the setting and "this page is known" are kept for the next page load (the page's localStorage).
		 *  scale: the scale the battle side is drawn at now (`split.js`; 1 is Showdown's own).
		 *  onMark: (event, {room, id, rqid, kind, slot, token, mark, under}): a click on a mark, handed on untouched (`press.js`
		 *  decides and presses); `under`: where the client's button stood when the mark was drawn. */
		constructor({ doc = document, win = globalThis, store = null, scale = () => 1, onMark = null } = {}) {
			Object.assign(this, { doc, win, store, scale, onMark, host: null, layer: null, views: [], drawn: new Map(), marked: new Map(), said: null, open: new Map(), was: '', style: null, parts: { ring: false, marks: false },
				ringOn: true, marksOn: true, known: false, unfit: false, low: false });
			try {
				this.ringOn = store?.getItem(KEY_RING) !== 'off';
				this.marksOn = store?.getItem(KEY_MARKS) !== 'off';
				this.known = store?.getItem(KEY_PAGE) === SEEN;
			} catch { /* no storage: on, and the page is looked at first */ }
		}

		/** The setting (ring and ranks on Showdown's buttons), as the add-on's core says it; kept for the next page load. */
		setRing(on) {
			this.ringOn = on !== false;
			try {
				this.store?.setItem(KEY_RING, this.ringOn ? 'on' : 'off');
			} catch { /* kept for this page only */ }
		}

		/** The setting of the marks, the same way. */
		setMarks(on) {
			this.marksOn = on !== false;
			try {
				this.store?.setItem(KEY_MARKS, this.marksOn ? 'on' : 'off');
			} catch { /* kept for this page only */ }
		}

		/** The height the room for the marks adds to the client's controls, at the client's own size (`split.js` counts it). */
		get tall() {
			return this.marksOn ? 2 * ROOM_FOR_MARKS : 0;
		}

		/** Whether the room for the ring is in the page now. */
		get spaced() {
			return !!this.style?.isConnected && this.parts.ring;
		}

		/** The one stylesheet, with the room for the ring, for the marks, for both, or gone. */
		put(parts) {
			this.style?.remove();
			this.parts = parts;
			if (!parts.ring && !parts.marks) return;
			this.style = this.doc.createElement('style');
			this.style.setAttribute('data-gen3ai', 'space');
			this.style.textContent = [parts.ring ? RING_CSS : '', parts.marks ? MARKS_CSS : ''].filter(Boolean).join('\n');
			(this.doc.head || this.doc.documentElement).append(this.style);
		}

		/** The client's move and switch buttons that are on screen now, by row, with the box they stand in; or null.
		 *  `open`: one of them can be pressed, so a choice is open. (While it waits for the other player the newer client
		 *  shows the team as a row of buttons that cannot be pressed, and may keep others in the page, hidden.) */
		rows() {
			const row = (box, sel) => [...box.querySelectorAll(`${sel} button`)].filter((b) => b.getClientRects().length);
			for (const box of this.doc.querySelectorAll('.battle-controls')) {
				if (!box.getClientRects().length) continue;
				const [moves, switches] = [row(box, '.movemenu'), row(box, '.switchmenu')];
				if (!moves.length && !switches.length) continue;
				const can = (b) => !b.disabled && !/\bdisabled\b/.test(b.className || '') && b.getAttribute('aria-disabled') !== 'true';
				return { box: box.getBoundingClientRect(), moves: moves.map((b) => b.getBoundingClientRect()), switches: switches.map((b) => b.getBoundingClientRect()), open: [...moves, ...switches].some(can) };
			}
			return null;
		}

		/**
		 * Put the stylesheet in or take it out. Only with no choice open (the client's buttons must never move under the
		 * pointer), with one exception: a row that broke, or left its box or the window, is put right at once.
		 */
		fitPage() {
			const r = this.rows();
			if (r?.open) {
				const near = (a, b) => Math.abs(a - b) < 0.6;
				// (the client's own sizes times the battle side's scale: at 1.3 a move button is 201.5 px wide on the screen)
				const k = this.scale() || 1;
				const sizes = (this.spaced ? [OURS.move, OURS.sw] : [THEIRS.move, THEIRS.sw]).map((w) => w * k);
				const inRow = (bs, w, step) => bs.every((b, i) => near(b.width, w) && near(b.top, bs[0].top) && (i === 0 || near(b.left - bs[i - 1].left, step * k)) && b.left >= r.box.left - 0.5 && b.right <= r.box.right + 0.5);
				const asMade = near(r.box.width, THEIRS.box * k) && r.moves.length <= 4 && r.switches.length <= 6 && inRow(r.moves, sizes[0], THEIRS.moveStep) && inRow(r.switches, sizes[1], THEIRS.swStep);
				// (out of view counts against the room above the rows only where that room is given: a window this tall. The room
				// for the marks counts with the buttons it is under: the first thing to go when a window is too low)
				const at = (extra) => [...r.moves, ...r.switches].every((b) => b.bottom + extra * k <= this.win.innerHeight + 0.5);
				const inside = !!this.style?.isConnected;
				if (inside && asMade && this.parts.marks && !at(ROOM_FOR_MARKS)) {
					this.low = true;                // (until the window changes)
					this.put({ ring: this.parts.ring, marks: false });
					this.was = '';
				} else if (inside && !(asMade && (this.win.innerHeight < OURS.tall || at(0)))) {
					this.unfit = true;              // (until the window changes)
					this.put({ ring: false, marks: false });
					this.was = '';
				} else if (!inside && !asMade) this.unfit = true;
				else if (!inside && !this.known) {
					this.known = true;
					try {
						this.store?.setItem(KEY_PAGE, SEEN);
					} catch { /* looked at again after the next load */ }
				}
				return;                           // a choice is open: nothing else changes now
			}
			const may = this.known && !this.unfit;
			// (a window too low for the marks' room is known by its height before any button is drawn: nothing is put in to be
			// taken out at the first choice. 56: the client's own bar at the top.)
			const h = this.win.innerHeight;
			const fits = h >= 56 + (ROWS + (h >= OURS.tall ? 2 * OURS.above : 0) + 2 * ROOM_FOR_MARKS) * (this.scale() || 1);
			const want = { ring: may && this.ringOn, marks: may && this.marksOn && !this.low && fits };
			if (want.ring !== this.parts.ring || want.marks !== this.parts.marks || ((want.ring || want.marks) && !this.style?.isConnected)) this.put(want);
		}

		mount() {
			if (this.host?.isConnected) return;
			this.host = this.doc.createElement('div');
			this.host.id = 'gen3ai-buttons';
			this.host.style.cssText = `position:fixed;left:0;top:0;width:0;height:0;z-index:${LEVEL};pointer-events:none`;
			const shadow = this.host.attachShadow({ mode: 'open' });
			const style = this.doc.createElement('style');
			style.textContent = CSS;
			this.layer = this.doc.createElement('div');
			this.layer.className = 'layer';
			shadow.append(style, this.layer);
			this.doc.documentElement.append(this.host);
		}

		/** Keep what is drawn where the buttons are: the client redraws and moves them at any moment. */
		start() {
			this.fitPage();                    // from the page's load: nothing moves later
			this.win.setInterval(() => this.lay(), 120);
			this.win.addEventListener?.('resize', () => {
				this.unfit = false;               // (another window: looked at anew)
				this.low = false;
				this.lay();
			});
		}

		/** A message the page passed on from the server: the number of the request a room has open now. */
		sawIn(text) {
			const s = String(text ?? '');
			const room = /^>(battle-[a-z0-9-]+)\n/.exec(s)?.[1];
			if (!room) return;
			for (const ln of s.split('\n')) {
				if (!ln.startsWith('|request|')) continue;
				let rqid = null;
				try {
					rqid = JSON.parse(ln.slice('|request|'.length) || 'null')?.rqid ?? null;
				} catch { /* not a request this add-on reads: nothing is drawn for this room */ }
				this.open.set(room, rqid);
			}
			this.lay();
		}

		/** The views the panel holds now, one a battle. */
		show(views) {
			this.views = [...(views || [])];
			this.lay();
		}

		/** What is on the buttons of a room right now, for the saved game (`save.js` `outlineOf`): false when nothing is. */
		shown(room) {
			return this.drawn.get(room) || false;
		}

		/** Which way a room's marks stand right now: 'under' | 'strip' | null (none). */
		marksShown(room) {
			return this.marked.get(room) || null;
		}

		/** The request a room has open, as the page hook wrote it on the page the moment its message came (`hook.js`): its
		 *  number, or null when it is not known. Read at a mark's click. */
		openNow(room) {
			const it = (this.doc.documentElement.getAttribute('data-gen3ai-rq') || '').split(' ').map((x) => x.split('=')).find(([r]) => r === room);
			return it && /^\d+$/.test(it[1]) ? Number(it[1]) : null;
		}

		/** The client's own button for a slot of a room's open request NOW, or null: the request must be the one the advice
		 *  names, the one the page heard of last and the one the hook wrote; every button must match it; and the button must
		 *  still stand where it stood when the mark was drawn (`under`). */
		current(room, rqid, kind, slot, under) {
			const v = this.views.find((x) => x.room === room);
			if (!marking(v) || !this.marksOn || v.controls.rqid !== rqid || this.open.get(room) !== rqid || this.openNow(room) !== rqid) return null;
			const found = match(this.doc.getElementById(`room-${room}`), v.controls);
			const b = found && (kind === 'move' ? found.moves.get(slot) : found.switches.get(slot));
			if (!b || !pressable(b)) return null;
			const box = b.getBoundingClientRect();
			return under && Math.abs(box.left - under.left) < 1 && Math.abs(box.top - under.top) < 1 ? b : null;
		}

		/** Say something beside a room's marks for a moment (a mark that could not be played). */
		say(room, words) {
			this.said = { room, words, until: Date.now() + 4000 };
			this.lay();
		}

		/** One room's marks, as elements; `taken`: everything of the client's. -> their boxes (a rank keeps off them). */
		layMarks(v, found, taken, els, tell) {
			const k = this.scale() || 1;
			const rows = [];
			for (const [kind, list, at] of [['move', v.controls.moves, (m) => m.n], ['switch', v.controls.switches, (m) => m.i]]) {
				for (const m of list) {
					const b = found[`${kind === 'move' ? 'moves' : 'switches'}`].get(at(m));
					if (b && pressable(b) && m.token) rows.push({ kind, slot: at(m), label: kind === 'move' ? m.name.replace(/ \d+$/, '') : m.name, token: m.token, box: b.getBoundingClientRect() });
				}
			}
			const { way, placed } = placeMarks(rows, taken, k, this.win.innerHeight);
			this.marked.set(v.room, way);
			const px = (b) => `left:${b.left}px;top:${b.top}px;width:${b.right - b.left}px;height:${b.bottom - b.top}px;`;
			for (const r of placed) {
				if (r.name) {
					const name = this.doc.createElement('div');
					name.className = 'name';
					name.textContent = r.label;
					name.style.cssText = `${px(r.name)}font-size:${10 * k}px;line-height:${MARK.name * k}px`;
					els.push(name);
				}
				for (const m of r.marks) {
					tell(`${way}|${r.kind}${r.slot}|${r.token}|${m.mark}|${Math.round(m.box.left)},${Math.round(m.box.top)},${Math.round(m.box.right - m.box.left)}`);
					const el = this.doc.createElement('button');
					el.setAttribute('type', 'button');
					el.className = 'mark';
					Object.assign(el.dataset, { mark: m.mark, kind: r.kind, slot: String(r.slot) });
					el.textContent = m.mark;
					el.title = `gen3ai: plays ${r.kind === 'move' ? r.label : `the switch to ${r.label}`} (presses Showdown's own button for it) and saves that ${SAYS[m.mark]}.`;
					el.style.cssText = `${px(m.box)}font-size:${10 * k}px`;
					const about = { room: v.room, id: v.id, rqid: v.controls.rqid, kind: r.kind, slot: r.slot, token: r.token, mark: m.mark, under: { left: r.box.left, top: r.box.top } };
					el.addEventListener('click', (ev) => this.onMark?.(ev, about));
					els.push(el);
				}
			}
			if (this.said?.room === v.room && this.said.until > Date.now()) {
				const note = this.doc.createElement('div');
				note.className = 'said';
				note.textContent = this.said.words;
				note.style.cssText = `left:${Math.min(...taken.map((o) => o.left)) + 4}px;top:${Math.max(...taken.map((o) => o.bottom), ...placed.flatMap((r) => r.marks.map((m) => m.box.bottom))) + 4}px`;
				tell(`said|${this.said.words}`);
				els.push(note);
			}
			return placed.flatMap((r) => r.marks.map((m) => m.box));
		}

		lay() {
			this.fitPage();
			this.marked = new Map();
			const els = [];
			const drawn = new Map();
			let sig = '';
			for (const v of this.views) {
				const rows = plan(v);
				// one request: the one the advice answers must be the one the page saw last for this room
				const marks = marking(v) && this.marksOn;
				if ((!rows.length && !marks) || !this.open.has(v.room) || this.open.get(v.room) !== v.controls.rqid) continue;
				const room = this.doc.getElementById(`room-${v.room}`);
				const found = match(room, v.controls);
				if (!found) continue;
				// everything of the client's that a mark and a rank must stay off: its controls, and every piece of its text
				const taken = [...[...room.querySelectorAll('.battle-controls button')].filter((b) => b.getClientRects().length).map((b) => b.getBoundingClientRect()), ...textBoxes(this.doc, room.querySelector('.battle-controls'))];
				if (marks) taken.push(...this.layMarks(v, found, taken, els, (s) => (sig += `${v.room}|${v.id}|${s};`)));
				const spots = [];
				for (const r of rows) {
					const b = r.at.move !== undefined ? found.moves.get(r.at.move) : found.switches.get(r.at.switch);
					// (a button that is not there, not shown or disabled gets nothing; the rest still do)
					if (!b || !pressable(b)) continue;
					spots.push({ r, box: b.getBoundingClientRect() });
				}
				if (!spots.length) continue;
				for (const { r, box } of spots) {
					sig += `${v.room}|${v.id}|${this.spaced}|${r.token}|${r.rank}|${r.ring}|${r.dashed}|${r.p}|${Math.round(box.left)},${Math.round(box.top)},${Math.round(box.width)},${Math.round(box.height)};`;
					if (r.ring) {
						const ring = this.doc.createElement('div');
						ring.className = `ring${r.dashed ? ' dashed' : ''}`;
						ring.dataset.token = r.token;
						// round the button where the page has the room for it; else inside the button's own edge
						const out = this.spaced ? 3 : 0;
						ring.style.cssText = `left:${box.left - out}px;top:${box.top - out}px;width:${box.width + 2 * out}px;height:${box.height + 2 * out}px`;
						els.push(ring);
					}
					if (r.rank) {
						// just outside the button at its right end: above it, or else below it
						const place = [{ left: box.right - RANK_W, top: box.top - RANK_H - 2, right: box.right - 2, bottom: box.top - 2 }, { left: box.right - RANK_W, top: box.bottom + 2, right: box.right - 2, bottom: box.bottom + 2 + RANK_H }]
							.find((at) => !taken.some((o) => crosses(at, o)));
						if (!place) continue;
						sig += `@${Math.round(place.top)};`;
						const rank = this.doc.createElement('div');
						const n = this.doc.createElement('span');
						n.textContent = String(r.rank);
						const share = this.doc.createElement('i');
						share.textContent = `(${pct(r.p)})`;
						rank.append(n, share);
						rank.className = `rank${r.dashed ? ' dashed' : ''}`;
						rank.dataset.token = r.token;
						rank.style.cssText = `left:${place.right}px;top:${place.top}px;transform:translateX(-100%)`;
						rank.title = `gen3ai: its ${NTH[r.rank - 1]} preference here (it would play this ${pct(r.p)} of the time). A preference, not a chance of winning.`
							+ (r.dashed && r.why ? ` Dashed because ${r.why}: see the panel.` : '');
						r.placed = true;
						els.push(rank);
					}
				}
				const first = spots.find((s) => s.r.ring)?.r;
				drawn.set(v.room, { pick: first?.token ?? null, dashed: !!first?.dashed, ranks: spots.filter((s) => s.r.placed).map((s) => [s.r.token, s.r.rank, s.r.dashed]) });
			}
			this.drawn = drawn;
			// (the client's dark theme is a class on its page, in both clients: the marks go quiet on it too)
			this.layer?.classList.toggle('dark', this.doc.documentElement.classList.contains('dark'));
			if (sig === this.was) return;          // nothing moved and nothing changed: what is drawn stays (a hover keeps its tooltip)
			this.was = sig;
			if (!els.length && !this.layer) return;
			this.mount();
			this.layer.classList.toggle('dark', this.doc.documentElement.classList.contains('dark'));
			this.layer.replaceChildren(...els);
		}
	};
	globalThis.Gen3Buttons.match = match;
	globalThis.Gen3Buttons.plan = plan;
	globalThis.Gen3Buttons.LEVEL = LEVEL;
	globalThis.Gen3Buttons.SPACE = { THEIRS, OURS };
	Object.assign(globalThis.Gen3Buttons, { MARKS, MARK, ROOM_FOR_MARKS, placeMarks, marking });
})();
