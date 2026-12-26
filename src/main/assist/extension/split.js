// YOUR OWN RATIO BETWEEN THE BATTLE AND ITS LOG. A thin line of the add-on's own lies between Showdown's battle and its
// battle log; dragging it makes the battle side (the picture and the move and switch buttons, as one piece) bigger or
// smaller, and the log takes the rest. A double click on the line puts Showdown's own size back.
//
// How: ONE stylesheet of the add-on's own, in the page from its load. It gives the battle side a CSS `zoom` (Chrome
// keeps the layout, the sharp text and the hit-testing right under it: every click lands on the button under the
// pointer) and moves the left edge of the log, its input box and its user list to the battle's new right edge. Nothing
// of the client's markup or numbers is changed: no element of the client's gets an attribute, a class or a child.
//
// Only where the client is exactly what this was made for: the plain side-by-side layout at the client's own scale 1,
// a picture 640 x 360 and controls 640 wide (measured on the page, divided by the scale in place). The older client
// (the real site's own page) says so with its room's classes (`small-layout` and `tiny-layout` are its other layouts),
// the newer one (`/preactalpha`) with the inline width of the box that holds its battle and controls. Anywhere else the
// stylesheet is empty and the line is not offered; if the page ever stops matching with a scale in place, the scale is
// taken out at once and stays out until the window changes.
//
// The scale really used is clamped on the page every time: the lower of the person's remembered ratio and what the
// room allows (the log at least 300 px wide, the picture and the controls inside the window); never below 0.8, and
// never made smaller than Showdown's own size against the person's wish. It is remembered per window size class
// (under 1280 px wide, 1280 to 1919, 1920 and over) in the page's own storage, across games and reloads. So that nothing
// moves under the pointer, the stylesheet changes only while the person drags the line, when the window itself changes,
// when a battle room first comes on screen, or, for a side room that opened or closed, once no choice is open.
(() => {
	const MIN = 0.8;
	/** The least the log keeps: what the panel's narrowest column needs when it must stand over the log (`panel.js`: its
	 *  least width 280 and a gap of 8 on either side, and 4 px to spare so that half a pixel of the zoomed layout never
	 *  decides it), as it must beside another add-on's panel. With less, the panel shrank to its title bar at the largest
	 *  size beside Showdex. */
	const LOG = 300;
	/** The height the battle side needs at scale 1: the picture (360), the gap (10) and the tallest controls (200). */
	const TALL = 570;
	const W = 640;
	const H = 360;
	const TOL = 1.5;
	const KEY_ON = 'gen3ai-split';
	const KEY = (cls) => `gen3ai-split-${cls}`;
	const LEVEL = 15;                     // with our marks on the buttons: below the client's popups (20) and our panel (19)
	const r2 = (x) => Math.round(x * 100) / 100;
	const floor2 = (x) => Math.floor(x * 100 + 1e-9) / 100;

	/** The window size class a width belongs to. */
	const classOf = (width) => (width < 1280 ? 'narrow' : width < 1920 ? 'mid' : 'wide');

	/** The largest scale the room allows: the log keeps `LOG` px, and the battle side stays inside the window. `more`: what the
	 *  add-on's own room for the marks adds to the height of the controls (`buttons.js` `tall`). */
	function largest({ roomRight, battleLeft, battleTop, winH, more = 0 }) {
		return floor2(Math.min((roomRight - battleLeft - LOG) / W, (winH - battleTop) / (TALL + more)));
	}

	/** The scale really used for a remembered ratio: never below 0.8; above 1 only as far as the room allows; never
	 *  below Showdown's own size because of the room (a smaller one is only ever the person's own choice). */
	function scaleFor(want, most) {
		const w = Number.isFinite(want) && want > 0 ? Math.max(MIN, r2(want)) : 1;
		return w <= 1 ? w : r2(Math.max(1, Math.min(w, most)));
	}

	/** The range the line can be dragged over. */
	const range = (most) => [MIN, Math.max(1, most)];

	/** The one stylesheet at scale s (empty at 1). Both clients' rules: each matches only its own client's markup. */
	function css(s) {
		if (s === 1) return '';
		const L = r2(W * s);
		const o = '.ps-room:not(.small-layout):not(.tiny-layout):has(> .battle):has(> .battle-controls)';
		const n = '.ps-room:has(> .scrollable-battle-container[style="width: 640px;"])';
		return `${o} > .battle, ${o} > .foehint, ${o} > .battle-controls { zoom: ${s} !important; }
${o} > .battle-log, ${o} > .battle-log-add { left: ${L}px !important; }
${o} > .battle-userlist { left: ${r2(L + 1)}px !important; }
${n} > .scrollable-battle-container { zoom: ${s} !important; }
${n} > .battle-log, ${n} > .chat-log-add, ${n} > .userlist { left: ${L}px !important; }`;
	}

	/**
	 * Whether a battle room's measured boxes are the client's own numbers at scale s: the picture 640 x 360 times s at the
	 * room's left, the controls 640 times s wide and 370 times s below the picture's top, the log's edge right after it.
	 * m: {s, structure (the markup the stylesheet is for is there), battle, picture, controls, log: {left, top, width, height}}
	 */
	function fits(m) {
		const near = (a, b) => Math.abs(a - b) <= TOL;
		const { s, battle: b, picture: p, controls: c, log } = m;
		return !!(m.structure && b && p && c && log) && near(b.width, W * s) && near(p.height, H * s) && near(c.width, W * s) && near(c.left, b.left)
			&& near(c.top - b.top, (H + 10) * s) && near(log.left, b.left + W * s);
	}

	/**
	 * What to do at a look at the page: {set: the scale the stylesheet must have now (or null: leave it), line: offer the
	 * line, broken: the page stopped matching with a scale in place}.
	 * x: {on, page (null: no battle room on screen; else {structure, fits, open, fresh}), applied, target, windowChanged, dragging, broken}
	 */
	function decide(x) {
		if (!x.on) return { set: 1, line: false, broken: x.broken };
		if (x.dragging) return { set: null, line: true, broken: false };
		if (!x.page) return { set: null, line: false, broken: x.broken };
		// (another layout of the client's own, or a client that is not this one: Showdown's own page, nothing broken)
		if (!x.page.structure) return { set: 1, line: false, broken: x.broken };
		// (the markup is there but its numbers are not the client's own at this scale: out at once, until the window changes)
		if (!x.page.fits) return { set: 1, line: false, broken: x.applied !== 1 || x.broken };
		if (x.broken) return { set: null, line: false, broken: true };
		const may = x.windowChanged || x.page.fresh || !x.page.open;
		return { set: x.target !== x.applied && may ? x.target : null, line: true, broken: false };
	}

	const CSS = `
:host { all: initial; }
.line { position: fixed; width: 6px; cursor: col-resize; pointer-events: auto; touch-action: none; }
.line::after { content: ''; position: absolute; left: 2px; top: 0; bottom: 0; width: 2px; border-radius: 1px; background: transparent; }
.line:hover::after, .line.on::after { background: #3fae7a; }
.shield { position: fixed; inset: 0; cursor: col-resize; background: transparent; pointer-events: auto; }
`;

	globalThis.Gen3Split = class {
		/** store: the page's localStorage (the setting and each size class's ratio); onChange: called after the scale changed;
		 *  more: () => what the add-on adds to the height of the controls. */
		constructor({ doc = document, win = globalThis, store = null, onChange = () => {}, more = () => 0 } = {}) {
			Object.assign(this, { doc, win, store, onChange, more, style: null, applied: 1, on: true, broken: false, dragging: false, host: null, line: null, room: null, was: null, size: '' });
			try {
				this.on = store?.getItem(KEY_ON) !== 'off';
			} catch { /* no storage: on */ }
		}

		/** The scale in the page now (1: Showdown's own). `buttons.js` judges the client's buttons by it. */
		get scale() {
			return this.applied;
		}

		/** The ratio remembered for the window's size class (1 when none). */
		want(width = this.win.innerWidth) {
			try {
				const v = Number(this.store?.getItem(KEY(classOf(width))));
				return Number.isFinite(v) && v > 0 ? v : 1;
			} catch {
				return 1;
			}
		}

		keep(s) {
			try {
				if (s === 1) this.store?.removeItem(KEY(classOf(this.win.innerWidth)));
				else this.store?.setItem(KEY(classOf(this.win.innerWidth)), String(s));
			} catch { /* kept for this page only */ }
		}

		/** The setting (the add-on's settings page, as the core says it); kept for the next page load. */
		setOn(on) {
			this.on = on !== false;
			try {
				this.store?.setItem(KEY_ON, this.on ? 'on' : 'off');
			} catch { /* kept for this page only */ }
			this.look(true);
		}

		/** Put the stylesheet at scale s (the one place it is written). */
		put(s) {
			if (!this.style?.isConnected) {
				this.style = this.doc.createElement('style');
				this.style.setAttribute('data-gen3ai', 'split');
				(this.doc.head || this.doc.documentElement).append(this.style);
			}
			if (s === this.applied && this.style.textContent === css(s)) return false;
			this.style.textContent = css(s);
			this.applied = s;
			return true;
		}

		start() {
			// from the page's load: the remembered ratio, clamped by the window until a battle room can be measured
			this.put(this.on ? scaleFor(this.want(), largest({ roomRight: this.win.innerWidth, battleLeft: 0, battleTop: 56, winH: this.win.innerHeight, more: this.more() })) : 1);
			this.size = `${this.win.innerWidth}x${this.win.innerHeight}`;
			this.win.setInterval(() => this.look(false), 200);
			this.win.addEventListener?.('resize', () => this.look(true));
		}

		/** The battle room on screen, measured: null when there is none (or more than one). */
		read() {
			const rooms = [...this.doc.querySelectorAll('.ps-room[id^="room-battle-"]')].filter((e) => e.getClientRects().length && e.offsetParent !== null);
			if (rooms.length !== 1) return null;
			const room = rooms[0];
			const kid = (sel) => room.querySelector(`:scope > ${sel}`);
			const box = (e) => {
				if (!e || !e.getClientRects().length) return null;
				const b = e.getBoundingClientRect();
				return { left: b.left, top: b.top, width: b.width, height: b.height, right: b.right, bottom: b.bottom };
			};
			const older = !!kid('.battle');
			const holder = older ? null : kid('.scrollable-battle-container');
			const battle = older ? kid('.battle') : holder?.querySelector('.battle');
			const controls = older ? kid('.battle-controls') : holder?.querySelector('.battle-controls');
			const structure = older ? room.matches('.ps-room:not(.small-layout):not(.tiny-layout)') && !!kid('.battle-log') && !!kid('.battle-controls')
				: !!holder && holder.getAttribute('style') === 'width: 640px;' && !!kid('.battle-log');
			const m = { s: this.applied, structure, battle: box(battle), picture: box(battle?.querySelector('.innerbattle')) || box(battle), controls: box(controls), log: box(kid('.battle-log')), room: box(room) };
			// (a choice is open: one of its move or switch buttons can be pressed)
			const can = (b) => b.getClientRects().length && !b.disabled && !/\bdisabled\b/.test(b.className || '') && b.getAttribute('aria-disabled') !== 'true';
			const open = !!controls && [...controls.querySelectorAll('.movemenu button, .switchmenu button')].some(can);
			return { el: room, id: room.id, m, fits: fits(m), open };
		}

		/** Look at the page (every 200 ms, and at once when the window or the setting changed). */
		look(windowChanged) {
			const size = `${this.win.innerWidth}x${this.win.innerHeight}`;
			if (size !== this.size) {
				this.size = size;
				windowChanged = true;
			}
			if (windowChanged) this.broken = false;
			const r = this.read();
			const fresh = !!r && (r.el !== this.room || r.id !== this.was);
			const most = r?.fits ? largest({ roomRight: r.m.room.right, battleLeft: r.m.battle.left, battleTop: r.m.battle.top, winH: this.win.innerHeight, more: this.more() }) : 1;
			const d = decide({ on: this.on, page: r && { structure: r.m.structure, fits: r.fits, open: r.open, fresh }, applied: this.applied, target: scaleFor(this.want(), most), windowChanged, dragging: this.dragging, broken: this.broken });
			this.broken = d.broken;
			if (r) {
				this.room = r.el;
				this.was = r.id;
			}
			if (d.set !== null && this.put(d.set)) this.onChange();
			this.draw(d.line ? this.read() : null);
		}

		/** The line, at the battle side's right edge from the room's top to its bottom; or nothing. */
		draw(r) {
			if (!r?.fits) {
				if (this.line && !this.dragging) this.line.style.display = 'none';
				return;
			}
			this.mount();
			const { battle, room } = r.m;
			const x = battle.left + battle.width;
			// (from just below the user list at the top: the line starts 2 px inside the battle side, clear of its buttons,
			// which end 4 px short of its edge at any scale from 0.8)
			Object.assign(this.line.style, { display: 'block', left: `${x - 2}px`, top: `${room.top + 26}px`, height: `${Math.max(0, room.bottom - room.top - 26)}px` });
		}

		mount() {
			if (this.host?.isConnected) return;
			this.host = this.doc.createElement('div');
			this.host.id = 'gen3ai-split';
			this.host.style.cssText = `position:fixed;left:0;top:0;width:0;height:0;z-index:${LEVEL};pointer-events:none`;
			const shadow = this.host.attachShadow({ mode: 'open' });
			const style = this.doc.createElement('style');
			style.textContent = CSS;
			this.line = this.doc.createElement('div');
			this.line.className = 'line';
			this.line.title = 'gen3ai: drag to make the battle bigger or smaller beside its log. Double-click: Showdown\'s own size.';
			this.line.addEventListener('pointerdown', (e) => this.drag(e));
			this.line.addEventListener('dblclick', (e) => {
				e.preventDefault();
				this.keep(1);
				if (this.put(1)) this.onChange();
				this.look(false);
			});
			shadow.append(style, this.line);
			this.shadow = shadow;
			this.doc.documentElement.append(this.host);
		}

		/** The line is dragged: the battle side follows the pointer; a sheet of the add-on's own lies under it meanwhile. */
		drag(e) {
			if (e.button > 0) return;
			e.preventDefault();
			e.stopPropagation();
			const r = this.read();
			if (!r?.fits) return;
			const left = r.m.battle.left;
			const [lo, hi] = range(largest({ roomRight: r.m.room.right, battleLeft: left, battleTop: r.m.battle.top, winH: this.win.innerHeight, more: this.more() }));
			let sheet = null;
			let moved = false;
			let frame = 0;
			let s = this.applied;
			const move = (m) => {
				if (!moved) {
					// (only once it really moves: a click, and the double click that puts Showdown's own size back, stay the line's)
					moved = true;
					sheet = this.doc.createElement('div');
					sheet.className = 'shield';
					this.shadow.append(sheet);
					this.host.style.zIndex = '2147483600';
					this.line.classList.add('on');
					this.dragging = true;
				}
				s = r2(Math.min(hi, Math.max(lo, (m.clientX - left) / W)));
				if (frame) return;
				frame = this.win.requestAnimationFrame(() => {
					frame = 0;
					if (this.put(s)) this.onChange();
					this.draw(this.read());
				});
			};
			const up = () => {
				this.win.removeEventListener('pointermove', move, true);
				this.win.removeEventListener('pointerup', up, true);
				this.win.removeEventListener('pointercancel', up, true);
				if (frame) this.win.cancelAnimationFrame(frame);
				sheet?.remove();
				this.host.style.zIndex = String(LEVEL);
				this.line.classList.remove('on');
				this.dragging = false;
				if (!moved) return;
				this.keep(s);
				if (this.put(s)) this.onChange();
				this.look(false);
			};
			this.win.addEventListener('pointermove', move, true);
			this.win.addEventListener('pointerup', up, true);
			this.win.addEventListener('pointercancel', up, true);
		}
	};
	Object.assign(globalThis.Gen3Split, { classOf, largest, scaleFor, range, css, fits, decide, MIN, LOG, TALL, KEY_ON, KEY });
})();
