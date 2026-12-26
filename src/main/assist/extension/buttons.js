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
	const SPACE_CSS = `.battle-controls .movemenu button { width: ${OURS.move}px !important; margin-right: ${THEIRS.moveStep - OURS.move}px !important; }
.battle-controls .switchmenu button { width: ${OURS.sw}px !important; margin-right: ${THEIRS.swStep - OURS.sw}px !important; }
@media (min-height: ${OURS.tall}px) { .battle-controls .movemenu button, .battle-controls .switchmenu button { margin-top: ${OURS.above}px !important; } }`;
	const KEY_RING = 'gen3ai-ring';
	const KEY_PAGE = 'gen3ai-page';
	/** What "this page's buttons were seen at the sizes the rule was made for" is remembered as. */
	const SEEN = `${THEIRS.box}:${THEIRS.move}/${THEIRS.moveStep}:${THEIRS.sw}/${THEIRS.swStep}`;

	globalThis.Gen3Buttons = class {
		/** store: where the setting and "this page is known" are kept for the next page load (the page's localStorage).
		 *  scale: the scale the battle side is drawn at now (`split.js`; 1 is Showdown's own). */
		constructor({ doc = document, win = globalThis, store = null, scale = () => 1 } = {}) {
			Object.assign(this, { doc, win, store, scale, host: null, layer: null, views: [], drawn: new Map(), open: new Map(), was: '', style: null, ringOn: true, known: false, unfit: false });
			try {
				this.ringOn = store?.getItem(KEY_RING) !== 'off';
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

		/** Whether the room for the ring is in the page now. */
		get spaced() {
			return !!this.style?.isConnected;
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
				// (out of view counts against the room above the rows only where that room is given: a window this tall)
				const inView = this.win.innerHeight < OURS.tall || [...r.moves, ...r.switches].every((b) => b.bottom <= this.win.innerHeight + 0.5);
				if (this.spaced && !(asMade && inView)) {
					this.unfit = true;              // (until the window changes)
					this.style.remove();
					this.was = '';
				} else if (!this.spaced && !asMade) this.unfit = true;
				else if (!this.spaced && !this.known) {
					this.known = true;
					try {
						this.store?.setItem(KEY_PAGE, SEEN);
					} catch { /* looked at again after the next load */ }
				}
				return;                           // a choice is open: nothing else changes now
			}
			const want = this.ringOn && this.known && !this.unfit;
			if (want === this.spaced) return;
			if (!want) this.style.remove();
			else {
				this.style = this.doc.createElement('style');
				this.style.setAttribute('data-gen3ai', 'space');
				this.style.textContent = SPACE_CSS;
				(this.doc.head || this.doc.documentElement).append(this.style);
			}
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

		lay() {
			this.fitPage();
			const els = [];
			const drawn = new Map();
			let sig = '';
			for (const v of this.views) {
				const rows = plan(v);
				// one request: the one the advice answers must be the one the page saw last for this room
				if (!rows.length || !this.open.has(v.room) || this.open.get(v.room) !== v.controls.rqid) continue;
				const room = this.doc.getElementById(`room-${v.room}`);
				const found = match(room, v.controls);
				if (!found) continue;
				const spots = [];
				for (const r of rows) {
					const b = r.at.move !== undefined ? found.moves.get(r.at.move) : found.switches.get(r.at.switch);
					// (a button that is not there, not shown or disabled gets nothing; the rest still do)
					if (!b || b.disabled || /\bdisabled\b/.test(b.className || '') || b.getAttribute('aria-disabled') === 'true' || !b.getClientRects().length) continue;
					spots.push({ r, box: b.getBoundingClientRect() });
				}
				if (!spots.length) continue;
				// everything of the client's a rank must stay off: its controls, and every piece of its text
				const taken = [...[...room.querySelectorAll('.battle-controls button')].map((b) => b.getBoundingClientRect()), ...textBoxes(this.doc, room.querySelector('.battle-controls'))];
				const hits = (at, o) => o.left < at.right && o.right > at.left && o.top < at.bottom && o.bottom > at.top;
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
							.find((at) => !taken.some((o) => hits(at, o)));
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
			if (sig === this.was) return;          // nothing moved and nothing changed: what is drawn stays (a hover keeps its tooltip)
			this.was = sig;
			if (!els.length && !this.layer) return;
			this.mount();
			this.layer.replaceChildren(...els);
		}
	};
	globalThis.Gen3Buttons.match = match;
	globalThis.Gen3Buttons.plan = plan;
	globalThis.Gen3Buttons.LEVEL = LEVEL;
	globalThis.Gen3Buttons.SPACE = { THEIRS, OURS };
})();
