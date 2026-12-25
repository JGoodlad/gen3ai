// The panel beside the battle. Everything is built with textContent: names and nicknames come from strangers.
(() => {
	const CSS = `
:host { all: initial; }
.p { position: fixed; z-index: 2147483000; top: 56px; right: 12px; width: 348px; max-height: calc(100vh - 72px); display: flex; flex-direction: column;
	background: #14171c; color: #e8eaed; border: 1px solid #353b45; border-radius: 10px; box-shadow: 0 8px 28px rgba(0,0,0,.45);
	font: 13px/1.38 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
.p.min .body, .p.min .now, .p.min .foot, .p.min .pub { display: none; }
.bar { display: flex; align-items: center; gap: 8px; padding: 8px 8px 8px 12px; cursor: move; user-select: none; border-bottom: 1px solid #2a2f38; }
.bar b { font-size: 14px; }
.bar .turn { color: #9aa3b0; flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
button { font: inherit; color: #e8eaed; background: #272d37; border: 1px solid #3c4452; border-radius: 6px; padding: 3px 9px; cursor: pointer; }
button:hover { background: #333b48; }
button:focus-visible { outline: 2px solid #7db4ff; outline-offset: 1px; }
button.stop { background: #b3261e; border-color: #e0554b; color: #fff; font-weight: 600; }
.pub { padding: 5px 12px; font-size: 11.5px; color: #c9b27a; border-bottom: 1px solid #2a2f38; }
/* .now: our pick and their expected action, with this matchup's numbers. Above the scrolling part and sized to the
   window, so that it is on screen whatever is open below and wherever that is scrolled to. */
.now { flex: 0 0 auto; overflow-y: auto; padding: 0 12px; border-bottom: 1px solid #353b45; }
.now section:last-child { border-bottom: 0; }
.body { flex: 0 1 auto; min-height: 0; overflow-y: auto; padding: 2px 12px 10px; }
.now, .body { scrollbar-width: thin; scrollbar-color: #4a5463 #14171c; }
.fold { background: none; border: 0; border-radius: 0; color: #8ab8ff; padding: 1px 0; font-size: 11.5px; }
.fold:hover { background: none; text-decoration: underline; }
.sub.tight .more { flex-basis: auto; }
.lt { font-size: 11.5px; color: #c3cad4; padding: 6px 0 5px; border-bottom: 1px solid #262b33; }
.lt div { overflow: hidden; display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; }
.names { padding: 1px 0; } .names .dim { display: inline-block; min-width: 54px; }
section { padding: 9px 0 8px; border-bottom: 1px solid #262b33; }
section:last-child { border-bottom: 0; }
h3 { margin: 0 0 5px; font-size: 12px; font-weight: 600; color: #aab3c0; display: flex; justify-content: space-between; gap: 8px; }
h3 span { font-weight: 400; color: #848d9b; text-align: right; }
.row { display: grid; grid-template-columns: 1fr 64px 38px; gap: 8px; align-items: center; padding: 1.5px 0; }
.row .n { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.row .t { height: 7px; border-radius: 4px; background: #262c35; overflow: hidden; }
.row .t i { display: block; height: 100%; background: #6ea8fe; border-radius: 4px; }
.row .v { text-align: right; font-variant-numeric: tabular-nums; color: #c3cad4; }
.row.top .n, .row.top .v { font-weight: 650; color: #fff; }
.guess .t i { background: #b48ef0; }
.mine .t i { background: #58c08a; }
.tag { font-size: 10.5px; color: #97a1af; border: 1px solid #3a414d; border-radius: 4px; padding: 0 4px; margin-left: 5px; }
.dim { color: #97a1af; }
.big { font-size: 15px; font-weight: 650; color: #fff; }
.msg { padding: 12px 0; color: #ccd3dc; }
.msg.bad { color: #ffb4a9; }
.mon { padding: 6px 0; border-top: 1px dashed #2b313b; }
.mon:first-of-type { border-top: 0; padding-top: 0; }
.mon > div:first-child { cursor: pointer; display: flex; gap: 6px; align-items: baseline; }
.mon .who { font-weight: 600; color: #fff; }
.mon .brief { flex: 1; color: #97a1af; font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.kv { display: grid; grid-template-columns: 58px 1fr; gap: 1px 8px; margin: 3px 0 0; }
.kv dt { color: #8b95a3; } .kv dd { margin: 0; }
.seen { color: #fff; } .maybe, .grid .h.maybe { color: #c5adf0; }
.opts { display: flex; flex-wrap: wrap; gap: 5px; padding-top: 3px; }
.opts button { padding: 2px 8px; font-size: 12.5px; }
.opts button.unseen { border-style: dashed; }
.last { font-size: 12px; margin-top: 4px; color: #b7c0cc; }
.note { font-size: 11.5px; color: #848d9b; padding: 2px 0 6px; }
a { color: #8ab8ff; }
.msg p { margin: 8px 0; }
.hit { color: #6fd39b; } .miss { color: #ef9a8f; }
label.sw { display: inline-flex; gap: 6px; align-items: center; cursor: pointer; color: #aab3c0; }

.why { color: #97a1af; font-size: 12.5px; margin: -1px 0 6px; }
.one { padding: 4px 0; } .one > div { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
.one b { font-size: 16px; color: #fff; } .one span { color: #aab3c0; font-size: 12.5px; white-space: nowrap; }
.one i { display: block; height: 9px; border-radius: 5px; background: #262c35; overflow: hidden; margin-top: 3px; } .one u { display: block; height: 100%; border-radius: 5px; }
.theirs u { background: #b48ef0; } .one.mine u { background: #58c08a; }
.win { height: 16px; border-radius: 8px; background: #a8615a; overflow: hidden; margin: 2px 0 5px; } .win div { height: 100%; background: #58c08a; }
.winl { display: flex; justify-content: space-between; gap: 8px; font-size: 12.5px; color: #c3cad4; } .winl b { color: #fff; white-space: nowrap; }
.foot { padding: 7px 12px; border-top: 1px solid #2a2f38; font-size: 11.5px; color: #8b95a3; display: flex; gap: 10px; align-items: center; }
.foot .m { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.foot .sv { color: #6f7a88; white-space: nowrap; } .foot .sv.paused, .foot .sv.stuck, .foot .sv.failed { color: #d9a45a; }
.tabs { display: flex; gap: 5px; padding: 6px 0 0; } .tabs button.on { background: #3a5a8c; }
.sub { font-size: 11.5px; color: #c9d1db; padding: 0 0 3px; margin-top: -1px; display: flex; gap: 0 6px; flex-wrap: wrap; align-items: baseline; }
.sub b { color: #fff; font-weight: 650; font-variant-numeric: tabular-nums; }
.sub.none b, .sub.unknown b { color: #97a1af; font-weight: 400; }
.sub .ko { color: #ffb86b; font-weight: 650; } .sub .ko.sure { color: #ff8f7d; }
.sub .more { color: #8b95a3; flex-basis: 100%; font-size: 11px; }
.spd { font-size: 12px; color: #d5dbe3; padding: 0 0 6px; } .spd small { display: block; color: #8b95a3; font-size: 11px; }
.spd.st { color: #e3c58a; margin-top: -3px; }
.grid { display: grid; gap: 2px 8px; font-size: 11.5px; margin-top: 3px; font-variant-numeric: tabular-nums; }
.grid .h { color: #8b95a3; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.grid .h.r, .grid .c { text-align: right; white-space: nowrap; overflow: hidden; } .grid .c.hot, .cap .hot { color: #ffb86b; } .grid .c.ko, .cap .ko { color: #ff8f7d; font-weight: 650; }
.cap { color: #8b95a3; font-size: 11.5px; padding: 6px 0 0; }
.known { color: #fff; } .assumed { color: #c5adf0; } .edited { color: #7fd6a4; }
`;
	const N = globalThis.Gen3Numbers;
	/** How many rows the part that never scrolls shows before "show more", by how much window there is. */
	const ROWS = { roomy: { pick: 5, theirs: 5 }, normal: { pick: 3, theirs: 3 }, tight: { pick: 2, theirs: 2 }, tiny: { pick: 2, theirs: 1 } };
	const sameMove = (a, b) => a === b || (a.startsWith('hiddenpower') && b.startsWith('hiddenpower'));
	const most = (m) => (m.kind === 'ohko' ? 1000 : Math.max(N.leading(m)?.[1] ?? 0, m.types_range?.pct[1] ?? 0));
	const damaging = (m) => ['damage', 'fixed', 'fixed_range', 'ohko'].includes(m.kind) || (m.kind === 'immune' && N.unsure(m));
	const worst = (moves) => moves.filter(damaging).sort((a, b) => most(b) - most(a))[0];
	const h = (tag, props, ...kids) => {
		const e = document.createElement(tag);
		for (const [k, v] of Object.entries(props || {})) {
			if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
			else if (k === 'class') e.className = v;
			else if (k === 'style') e.style.cssText = v || '';
			else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? '' : v);
		}
		for (const c of kids.flat(4)) if (c !== null && c !== undefined && c !== false) e.append(c);
		return e;
	};
	const pct = (p) => (p >= 0.995 && p < 1 ? '>99%' : p > 0 && p < 0.005 ? '<1%' : `${Math.round(p * 100)}%`);
	const bar = (cls, label, p, extra, top) => h('div', { class: `row ${cls}${top ? ' top' : ''}`, title: `${label}: ${(p * 100).toFixed(1)}%` },
		h('div', { class: 'n' }, label, extra), h('div', { class: 't' }, h('i', { style: `width:${Math.max(1, p * 100).toFixed(1)}%` })), h('div', { class: 'v' }, pct(p)));
	const tag = (t) => h('span', { class: 'tag' }, t);
	const section = (title, note, ...kids) => h('section', {}, h('h3', {}, title, note && h('span', {}, note)), ...kids);

	globalThis.Gen3Panel = class {
		constructor(on) {
			this.on = on;
			this.views = new Map();
			this.open = new Set();
			this.autoOn = false;
			this.autoWhy = null;
			this.host = null;
			this.min = false;
			this.more = { pick: false, intent: false, grid: false };      // which folded lists the player opened
			this.dense = 'normal';
		}

		mount() {
			if (this.host?.isConnected) return;
			this.host = h('div', { id: 'gen3ai-panel' });
			this.shadow = this.host.attachShadow({ mode: 'open' });
			this.shadow.append(h('style', {}, CSS));
			this.el = h('div', { class: 'p', role: 'complementary', 'aria-label': 'gen3ai advice' });
			this.shadow.append(this.el);
			document.documentElement.append(this.host);
			addEventListener('resize', () => this.views.size && this.draw());       // a zoom is a resize too: `.now` is sized to the window
			try {
				const at = JSON.parse(localStorage.getItem('gen3ai-panel') || 'null');
				if (at) this.place(at.x, at.y);
			} catch { /* no storage */ }
		}

		place(x, y) {
			const W = 348;
			const nx = Math.min(Math.max(0, x), Math.max(0, innerWidth - W));
			const ny = Math.min(Math.max(0, y), Math.max(0, innerHeight - 60));
			Object.assign(this.el.style, { left: `${nx}px`, top: `${ny}px`, right: 'auto', maxHeight: `calc(100vh - ${ny + 12}px)` });
			return { x: nx, y: ny };
		}

		drag(e) {
			if (e.target.closest('button')) return;
			const r = this.el.getBoundingClientRect();
			const dx = e.clientX - r.left;
			const dy = e.clientY - r.top;
			let at = null;
			const move = (m) => {
				at = this.place(m.clientX - dx, m.clientY - dy);
			};
			const up = () => {
				removeEventListener('pointermove', move, true);
				removeEventListener('pointerup', up, true);
				try {
					if (at) localStorage.setItem('gen3ai-panel', JSON.stringify(at));
				} catch { /* no storage */ }
			};
			addEventListener('pointermove', move, true);
			addEventListener('pointerup', up, true);
		}

		view(v) {
			this.views.set(v.room, v);
			this.latest = v.room;
			this.draw();
		}

		auto(on, why) {
			this.autoOn = on;
			this.autoWhy = why;
			this.draw();
		}

		fatal(text) {
			this.gone = text;
			this.autoOn = false;
			if (this.views.size) this.draw();
		}

		/** The battle on screen; with none on screen, the one that spoke last. */
		current() {
			const shown = [...document.querySelectorAll('[id^="room-battle-"]')].filter((e) => e.offsetParent !== null || getComputedStyle(e).display !== 'none')
				.map((e) => e.id.slice('room-'.length));
			const at = /battle-[a-z0-9-]+/.exec(location.pathname + location.hash)?.[0];
			const room = shown.length ? (shown.includes(at) ? at : shown[0]) : null;
			// never another battle's advice beside the one on screen
			if (room) return this.views.get(room) || (this.views.size ? { ...this.views.get(this.latest), room, status: 'reading', reason: null, turn: 0, opponent: null, model: null, last: null } : null);
			return this.views.get(at) || this.views.get(this.latest);
		}

		draw() {
			const v = this.current();
			const home = document.getElementById('gd');       // the demo's three buttons: nothing to say over them
			if (this.host) this.host.style.display = home && !home.hidden ? 'none' : '';
			if (!v) return;
			this.mount();
			this.watchRoom();
			const was = this.el.querySelector('.body');
			const scroll = was?.scrollTop || 0;
			// while a new turn is read the panel keeps its size (and shows nothing old): it does not jump every turn
			if (was && v.status !== 'reading') this.height = null;
			else if (was) this.height ??= was.offsetHeight + (this.el.querySelector('.now')?.offsetHeight || 0);
			// how much room `.now` has: the window (a zoom shrinks it), less the bar, the foot and the public-server line
			const room = innerHeight - (this.el.getBoundingClientRect().top || 56) - 16 - 40 - 34 - (v.public ? 40 : 0);
			// roomy and normal leave the scrolling part below a fair share; a short window gets the few-line form, and a very
			// short one (under about 450px of window) the fewest rows
			const fits = room >= 900 ? 'roomy' : room >= 600 ? 'normal' : room >= 330 ? 'tight' : 'tiny';
			// ... and what has to go in it: a turn with more to say (a Substitute, moves that can KO, a Hidden Power's types) is
			// drawn again one step more compact until it fits, so that it never needs scrolling
			const steps = ['roomy', 'normal', 'tight', 'tiny'];
			for (let at = steps.indexOf(fits); ; at++) {
				this.dense = steps[at];
				if (this.paint(v, room, scroll) || at === steps.length - 1) break;
			}
		}

		/** Draw the panel at the density set; true when the part that never scrolls fits its room. */
		paint(v, room, scroll) {
			this.pinned = [];
			const below = this.body(v);
			this.el.classList.toggle('min', this.min);
			this.el.dataset.room = v.room;
			this.el.dataset.decision = v.id || '';
			// only the demo page's Watch scene has it (`v.autoplay`); in a battle of your own the add-on informs and never acts
			const autoBtn = !v.autoplay ? null : this.autoOn
				? h('button', { class: 'stop', onclick: () => this.on.auto(false) || this.auto(false, 'Autoplay is off.') }, 'Stop autoplay')
				: h('button', { title: 'The network chooses the moves until you stop it. Off again on every page load.',
					onclick: () => this.on.auto(true) || this.auto(true, null) }, 'Autoplay');
			this.el.replaceChildren(...[
				h('div', { class: 'bar', onpointerdown: (e) => this.drag(e) }, h('b', {}, 'gen3ai'),
					h('span', { class: 'turn' }, v.turn ? `Turn ${v.turn}` : '', v.opponent ? ` against ${v.opponent}` : ''), autoBtn,
					h('button', { 'aria-label': this.min ? 'Open the panel' : 'Shrink the panel', onclick: () => {
						this.min = !this.min;
						this.draw();
					} }, this.min ? '+' : '–')),
				v.public && h('div', { class: 'pub' }, 'Public server: following Showdown\'s rules on outside help and bots is your responsibility.'),
				this.pinned.length > 0 && h('div', { class: 'now', style: `max-height:${Math.max(200, room - { roomy: 140, normal: 140, tight: 50, tiny: 12 }[this.dense])}px` }, this.pinned),
				h('div', { class: 'body', style: this.height ? `min-height:${this.height}px` : null }, below),
				h('div', { class: 'foot' }, h('span', { class: 'm', title: v.model ? `sha256 ${v.model.sha256 || ''}` : '' },
					v.model ? `${v.model.name}, ${v.backend === 'box' ? 'on the box' : 'in this browser'}, ${v.ms} ms` : ''),
				v.saving && h('span', { class: `sv ${v.saving.state}`, title: `${v.saving.text}. Your games are saved to your box, the other player's name replaced; the switch is in the add-on's settings.` },
					{ saving: 'saving', saved: 'saved', waiting: 'saving here', paused: 'saving paused', stuck: 'saved here only', failed: 'not saving' }[v.saving.state]),
				this.sw('Simple view', 'simple', v.simple), this.sw('Guess first', 'guess', v.guessFirst)),
			].filter(Boolean));
			this.el.querySelector('.body').scrollTop = scroll;
			const now = this.el.querySelector('.now');
			return !now || now.scrollHeight <= now.clientHeight + 1;
		}

		sw(label, key, on) {
			return h('label', { class: 'sw' }, h('input', { type: 'checkbox', checked: on, 'data-key': key, onchange: (e) => this.on.set(key, e.target.checked) }), label);
		}

		watchRoom() {
			if (this.timer) return;
			// against what is DRAWN, not what was on screen at the last look: the player may go away and back in between
			this.timer = setInterval(() => {
				const home = document.getElementById('gd');
				if (this.current()?.room !== this.el.dataset.room || (home && !home.hidden) !== (this.host.style.display === 'none' && !!home)) this.draw();
			}, 300);
		}

		body(v) {
			const out = [];
			if (this.gone) return [h('div', { class: 'msg bad' }, this.gone)];
			if (v.halt) out.push(h('div', { class: 'msg bad' }, `All advice is off: the reader met a line it could not read, and wrong advice is worse than none. It comes back when that is fixed. (${v.halt.battle}, ${v.halt.time}: ${v.halt.reason})`));
			if (this.autoWhy) out.push(h('div', { class: 'msg bad' }, this.autoWhy));
			if (v.rules) {
				out.push(this.rules());
				return out;
			}
			if (v.status !== 'ready') {
				const bad = ['refused', 'dead', 'offline', 'note'].includes(v.status);
				if (!(v.halt && v.status === 'refused')) out.push(h('div', { class: `msg${bad ? ' bad' : ''}` }, v.reason || 'Thinking about this turn…'));
				if (v.status !== 'reading' && (!v.simple || v.guessFirst)) out.push(this.versus(v));
				return out;
			}
			if (v.simple) return [...out, ...this.simple(v)];
			this.pinned = [this.lastTurn(v), this.ours(v), this.expected(v)];
			out.push(this.team(v), this.sets(v), this.versus(v),
				h('div', { class: 'note' }, 'Damage, KO chances and speed are arithmetic for the set shown. Everything else is the model\'s belief, not fact: it is surest, and most often wrong, about teams unlike the ones it trained on.'));
			return out;
		}

		/** Three questions in plain words, for someone who has never played. */
		simple(v) {
			const why = (t) => h('div', { class: 'why' }, t);
			const word = (p) => (p >= 0.9 ? 'almost certain' : p >= 0.6 ? 'fairly sure' : p >= 0.35 ? 'leaning this way' : 'just a hunch');
			const big = (label, p, cls) => h('div', { class: `one ${cls}` }, h('div', {}, h('b', {}, label), h('span', {}, `${pct(p)}, ${word(p)}`)), h('i', {}, h('u', { style: `width:${Math.max(2, p * 100).toFixed(1)}%` })));
			const named = (rows) => rows.filter((r) => !r.kind.startsWith('other'));
			const out = [];
			if (v.forced) out.push(section('What we think they\'ll do', null, why('One of our Pokémon is out, so we only choose who comes in next. They have nothing to choose right now.')));
			else if (v.hidden) out.push(this.expected(v));
			else {
				out.push(section('What we think they\'ll do', null, why('Both players choose in secret at the same moment. This is our best guess at their choice.'),
					named(v.intent).slice(0, 3).map((r) => big(r.label, r.p, 'theirs')),
					v.guess && h('div', { class: 'last' }, `Your guess: ${v.options.find((o) => o.key === v.guess)?.label}`)));
			}
			out.push(v.hidden ? section('What we\'d do', null, why('Shown after your guess.'))
				: section('What we\'d do', null, why('The move the computer would make now, and how sure it is.'), v.pick.slice(0, 2).filter((r, i) => !i || r.p >= 0.05).map((r) => big(r.label, r.p, 'mine')),
					v.chosen && h('div', { class: 'last' }, 'You have chosen. Waiting for them.')));
			const w = v.win;
			out.push(section('Who\'s winning', null, why('The computer\'s estimate of who will win from here. It is often unsure, and sometimes wrong.'),
				h('div', { class: 'win' }, h('div', { style: `width:${(w * 100).toFixed(1)}%` })),
				h('div', { class: 'winl' }, h('span', {}, `Us ${pct(w)}`), h('b', {}, w > 0.65 ? 'We are ahead' : w < 0.35 ? 'They are ahead' : 'Too close to call'), h('span', {}, `Them ${pct(1 - w)}`))));
			if (v.guessFirst) out.push(this.versus(v));
			return out;
		}

		/** Shown once, the first time the panel opens on the public site. */
		rules() {
			const q = (t) => h('span', { class: 'seen' }, `\u201c${t}\u201d`);
			return h('div', { class: 'msg' }, h('div', { class: 'big' }, 'Before you use this on the public server'),
				h('p', {}, 'Smogon\'s ', h('a', { href: 'https://www.smogon.com/forums/threads/initial-policy-on-bots.3789528/', target: '_blank', rel: 'noopener noreferrer' }, 'policy on bots'),
					' of 9 October 2026 says:'),
				h('p', {}, 'In tournaments: ', q('using AI tools to assist during tournaments is ghosting, and would result in an immediate ban'), '.'),
				h('p', {}, 'On the ladder, help is not forbidden by name, but it is unwelcome: ', q('We don\'t think bot assisted play being the default online is a good outcome'), '.'),
				h('p', {}, 'Whether to use it is your decision, and your account\'s risk.'),
				h('button', { onclick: () => this.on.rulesSeen() }, 'I have read this'));
		}

		expected(v) {
			const title = 'What they will do this turn';
			if (v.forced) return section(title, null, h('div', { class: 'dim' }, 'You are replacing a Pokémon, so they have no move to choose now.'));
			if (v.hidden) {
				return section('What do you expect them to do?', null, h('div', { class: 'opts' },
					v.options.map((o) => h('button', { class: o.seen ? '' : 'unseen', title: o.seen ? 'They have shown this' : 'Not shown yet',
						onclick: () => this.on.guess(v.room, v.id, o.key) }, o.label)),
					h('button', { onclick: () => this.on.guess(v.room, v.id, null) }, 'Skip')));
			}
			const all = this.more.intent ? 7 : ROWS[this.dense].theirs;
			const rows = v.intent.slice(0, all);
			const rest = v.intent.slice(all).reduce((s, r) => s + r.p, 0);
			const hidden = Math.min(7, v.intent.length) - rows.length;
			const sw = v.intent.filter((r) => r.kind === 'switch' || r.kind === 'other_species').reduce((s, r) => s + r.p, 0);
			const mine = v.guess && v.options.find((o) => o.key === v.guess)?.label;
			const c = this.numbers(v);
			const me = c?.us.find((m) => m.active && !m.fainted);
			const hitsMe = c?.in.find((x) => x.active);
			const under = (r) => {
				if (!c) return null;
				if (r.kind === 'move' && me && hitsMe) {
					const m = hitsMe.moves.find((x) => sameMove(x.id, r.id));
					return m && this.line(m, `your ${me.species}`);
				}
				if (r.kind === 'switch') {
					const best = worst(c.out.find((x) => x.to === r.id)?.moves || []);
					return best && this.line(best, r.label.replace(/^Switch to /, ''), `your ${best.name}:`);
				}
				return null;
			};
			// A move of theirs that can KO what is out now (or is an Explosion) is shown whatever its rank: never behind "show more"
			const listed = (m) => rows.some((r) => r.kind === 'move' && sameMove(m.id, r.id));
			const risks = !c || !hitsMe || !me ? [] : hitsMe.moves.filter((m) => N.danger(m) && !listed(m)).sort((a, b) => most(b) - most(a));
			const chance = (m) => v.intent.find((r) => r.kind === 'move' && sameMove(m.id, r.id))?.p;
			return section(title, `${pct(1 - sw)} a move, ${pct(sw)} a switch`,
				rows.map((r, i) => [bar(r.seen ? '' : 'guess', r.label, r.p, r.kind.startsWith('other') ? null : r.seen ? null : tag('guess'), i === 0), under(r)]),
				risks.slice(0, { roomy: 3, normal: 3, tight: 2, tiny: 1 }[this.dense]).map((m) => [bar(m.src === 'seen' ? '' : 'guess', m.name.replace(/^(Hidden Power) .*/, '$1'), chance(m) ?? 0, tag(chance(m) === undefined ? 'not expected, can KO' : 'can KO')),
					this.line(m, `your ${me.species}`)]),
				(rest > 0.005 || hidden > 0 || this.more.intent) && h('div', { class: 'dim' }, rest > 0.005 ? `everything else ${pct(rest)} ` : null,
					(hidden > 0 || this.more.intent) && this.fold('intent', hidden > 0 ? `show ${hidden} more` : 'show fewer')),
				mine && h('div', { class: 'last' }, `You expect: ${mine}`),
				c && this.switchIns(c, v.intent));
		}

		/** A folded list's switch: `.now` shows the first few of a list, and the player opens the rest. */
		fold(key, label) {
			return h('button', { class: 'fold', onclick: () => {
				this.more[key] = !this.more[key];
				this.draw();
			} }, label);
		}

		/**
		 * The turn before, in two lines: what they did against what the network expected, and what you chose against our
		 * pick. It states what happened; it does not say which choice was better.
		 */
		lastTurn(v) {
			const l = v.last;
			if (!l || (!l.theirs && !l.ours)) return null;
			const t = l.theirs;
			const o = l.ours;
			// short, and allowed a second line: the half that matters is the second one ("expected …")
			const theirs = t && [`They ${t.text}`, t.modelHit ? `as expected (${pct(t.modelP)})` : `expected: ${t.model} (gave this ${pct(t.modelP)})`];
			const how = o?.inferred ? ' (read from the battle: the click was not seen)' : '';
			const ours = o && (o.chose ? [`You chose ${o.chose}`, `${o.same ? 'our pick too' : `our pick: ${o.pick} (${pct(o.pickP)})`}${how}`] : [`Our pick: ${o.pick} (${pct(o.pickP)})`, 'your choice was not seen']);
			// (a second line where there is room for one; in a short window one line, the rest a hover away)
			const one = this.dense === 'tiny' || this.dense === 'tight' ? 'display:block;white-space:nowrap;text-overflow:ellipsis' : null;
			const row = (x, cls) => x && h('div', { title: x.join(': '), style: one }, x[0], h('span', { class: 'dim' }, ' · '), h('span', { class: cls }, x[1]));
			// a very short window: one line (the other is one hover away)
			const lines = this.dense === 'tiny' ? [row(ours || theirs, ours ? '' : t.modelHit ? 'hit' : 'miss')] : [row(theirs, t?.modelHit ? 'hit' : 'miss'), row(ours, '')];
			return h('div', { class: 'lt', title: `Turn ${l.turn}. ${[theirs, ours].filter(Boolean).map((x) => x.join(': ')).join('. ')}.` },
				h('span', { class: 'dim', style: 'float:right;padding-left:8px' }, `turn ${l.turn}`), lines);
		}

		/** The battle's damage numbers, when there are any this turn. */
		numbers(v) {
			return v.calc && !v.calc.error ? v.calc : null;
		}

		/** One move's numbers under its row: the damage, a KO, and what the number leans on. `lead` names the move when the row does not. */
		line(m, who, lead) {
			const top = N.headline(m);
			if (top.tone === 'status') return null;
			const tight = this.dense === 'tight' || this.dense === 'tiny';
			// in a short window: one line, with the range over the sets and the chance to hit; the rest is in the tooltip
			const more = tight ? N.brief(m) : N.detail(m);
			return h('div', { class: `sub ${top.tone}${tight ? ' tight' : ''}`, title: N.full(m, who) },
				lead && h('span', { class: 'dim' }, lead), h('b', {}, top.text), top.tone === 'dmg' && !tight && !m.sub && h('span', { class: 'dim' }, `to ${who}`),
				top.over && !tight && h('span', { class: 'dim' }, top.over),
				// (a short window gets the short form: "KO up to 69%"; the full words are a hover away)
				top.ko && h('span', { class: `ko${top.ko === 'KO' ? ' sure' : ''}`, title: top.ko }, tight ? top.ko.replace('KO: depends on their set, ', 'KO ') : top.ko),
				more.length > 0 && h('span', { class: 'more' }, more.join(' · ')));
		}

		/** Their active's moves into each of ours that could come in: one row a Pokemon, one column a move. */
		switchIns(c, intent) {
			const rows = c.in.filter((x) => !x.active);
			if (!rows.length) return null;
			// the columns: their damaging moves, the ones the network expects first
			const rank = (id) => {
				const at = (intent || []).findIndex((r) => r.kind === 'move' && sameMove(r.id, id));
				return at < 0 ? 99 : at;
			};
			const cols = rows[0].moves.map((m, i) => ({ i, m })).filter(({ i }) => rows.some((x) => damaging(x.moves[i])))
				.sort((a, b) => (b.m.src === 'seen') - (a.m.src === 'seen') || rank(a.m.id) - rank(b.m.id)).slice(0, 4);
			if (!cols.length) return null;
			const short = (name) => name.replace(/^Hidden Power/, 'HP');
			const cell = (x, { i }) => {
				const m = x.moves[i];
				const top = N.headline(m);
				// a cell is narrow: whole percents, and colour for what matters (the tooltip has every figure)
				const lead = m.types_range && m.types?.length > 1 ? [N.leading(m)[0], Math.max(N.leading(m)[1], m.types_range.pct[1])] : N.leading(m);
				const cls = top.tone !== 'dmg' ? 'dim' : N.danger(m) ? 'ko' : m.ko?.two >= 0.5 || (lead?.[1] ?? 0) >= 50 ? 'hot' : '';
				const whole = ([lo, hi]) => (Math.round(lo) === Math.round(hi) ? `${Math.round(lo)}` : `${Math.round(lo)}–${Math.round(hi)}`);
				const text = top.tone === 'dmg' ? (m.kind === 'ohko' ? 'OHKO' : whole(lead)) : top.tone === 'none' ? '0' : top.tone === 'unknown' ? '?' : '–';
				return h('div', { class: `c ${cls}`, title: N.full(m, x.to.replace(/^p[12]: /, '')) }, text);
			};
			const who = (x) => c.us.find((m) => m.key === x.to)?.species || x.to;
			const open = this.more.grid !== (this.dense === 'roomy');          // open by default only where there is room
			if (!open && this.dense === 'tiny') return null;                   // a very short window: one click on "show more" brings it
			if (!open) return h('div', { class: 'cap' }, this.fold('grid', `${c.them.find((m) => m.active)?.species || 'Their'} moves into your switch-ins`));
			return [h('div', { class: 'cap', title: 'Percent of your Pokémon\'s full HP, without a crit. A switch-in takes Spikes first. Purple columns are moves they have not shown. Hover a number for the rest.' },
				this.fold('grid', `${c.them.find((m) => m.active)?.species || 'Their'} moves into your switch-ins`), ', % of full HP over the likely sets (', h('span', { class: 'hot' }, 'half or a 2HKO'), ', ', h('span', { class: 'ko' }, 'can KO'), ')'),
			h('div', { class: 'grid', style: `grid-template-columns: minmax(0, 1.25fr) repeat(${cols.length}, minmax(0, 1fr))` },
				h('div', { class: 'h' }), cols.map(({ m }) => h('div', { class: `h r${m.src === 'seen' ? '' : ' maybe'}`, title: `${m.name}${m.src === 'seen' ? '' : ' (not shown yet)'}` }, short(m.name))),
				rows.map((x) => [h('div', { class: 'h', title: x.spikes ? `takes ${x.spikes} HP from Spikes coming in` : '' }, who(x)), cols.map((col) => cell(x, col))]))];
		}

		team(v) {
			const t = v.team;
			const seen = v.mons.map((m) => m.species + (m.fainted ? ' (fainted)' : '')).join(', ');
			// The unseen part is the network's guess. On teams unlike its own it is often wrong and far too sure, so its
			// percentages are not printed: the names, in its order, in two words.
			const names = (rows) => rows.flatMap((r, i) => (i ? [', ', h('span', { class: 'maybe' }, r.species)] : [h('span', { class: 'maybe' }, r.species)]));
			const likely = t.rows.filter((r) => r.p >= 0.5);
			const possible = t.rows.filter((r) => r.p < 0.5 && r.p >= 0.15).slice(0, 6);
			return section('Their team', t.hidden ? `${6 - t.hidden} seen, ${t.hidden} unseen` : 'all six seen',
				h('div', {}, h('span', { class: 'dim' }, 'Seen: '), seen || 'none yet'),
				t.hidden > 0 && likely.length > 0 && h('div', { class: 'names' }, h('span', { class: 'dim' }, 'Likely'), names(likely)),
				t.hidden > 0 && possible.length > 0 && h('div', { class: 'names' }, h('span', { class: 'dim' }, 'Possible'), names(possible)),
				t.hidden > 0 && !likely.length && !possible.length && h('div', { class: 'dim' }, 'No clear guess at the unseen ones.'),
				t.hidden > 0 && h('div', { class: 'note', style: 'padding:3px 0 0' }, 'The network\'s guess at the unseen ones, in its order. A ranking, not odds: on teams unlike its own it is often wrong, and far too sure.'));
		}

		sets(v) {
			return section('Their sets', 'white = shown, purple = guess', v.mons.map((m) => this.mon(v, m)));
		}

		mon(v, m) {
			const key = `${v.room}/${m.id}`;
			const open = this.open.has(key) || (m.active && !this.open.has(`-${key}`));
			const flip = () => {
				if (m.active) this.open.has(`-${key}`) ? this.open.delete(`-${key}`) : this.open.add(`-${key}`);
				else this.open.has(key) ? this.open.delete(key) : this.open.add(key);
				this.draw();
			};
			const join = (els) => els.flatMap((e, i) => (i ? [', ', e] : [e]));
			const seen = m.seen.map((x) => h('span', { class: 'seen' }, x.name));
			const maybe = m.guesses.map((x) => h('span', { class: 'maybe' }, `${x.name} ${pct(x.p)}`));
			const item = m.item.seen ? [h('span', { class: 'seen' }, m.item.name === 'No item' ? 'none left' : m.item.name + (m.item.used ? ' (used up)' : ''))]
				: join(m.item.guesses.filter((x) => x.p >= 0.05).map((x) => h('span', { class: 'maybe' }, `${x.name} ${pct(x.p)}`)));
			const likely = m.guesses.filter((x) => x.p >= 0.5).slice(0, 4 - m.seen.length);
			const brief = m.fainted ? ['fainted'] : join([...m.seen.map((x) => h('span', { class: 'seen' }, x.name)), ...likely.map((x) => h('span', { class: 'maybe' }, x.name))]);
			const spe = Math.round(m.stats.spe);
			const c = this.numbers(v);
			const set = c?.them.find((x) => x.id === m.id);
			// an item the battle showed that the network is not told about (one its item list does not hold: an e-Reader berry):
			// the reading knows it, so it is printed as shown, never a guess in its place
			const held = !m.item.seen && set?.item.src === 'known' && set.item.id
				? [h('span', { class: 'seen', title: 'Shown in the battle. The network is not told what this item is.' },
					set.item.name === set.item.id ? set.item.id.replace(/^(.)(.*?)(berry)?$/, (_, a, b, berry) => a.toUpperCase() + b + (berry ? ' Berry' : '')) : set.item.name)] : null;
			const mine = c?.us.find((x) => x.active && !x.fainted);
			const hits = !m.active && !m.fainted && mine ? (c.out.find((x) => x.to === m.id)?.moves || []).filter(damaging) : [];
			const sp = m.active && c?.speed ? N.speed(c.speed, 'they', set?.spread.src === 'edited') : null;
			const part = (text, src) => h('span', { class: src, title: src === 'known' ? 'shown in this battle' : src === 'edited' ? 'set by you' : 'assumed, not shown' }, text);
			const evs = (e) => ['HP', 'Atk', 'Def', 'SpA', 'SpD', 'Spe'].map((k, i) => (e[i] ? `${e[i]} ${k}` : null)).filter(Boolean).join(' / ') || 'no EVs';
			return h('div', { class: 'mon' },
				h('div', { onclick: flip, role: 'button', tabindex: 0, onkeydown: (e) => (e.key === 'Enter' ? flip() : null) },
					h('span', { class: 'who' }, m.species), m.active && tag('active'), h('span', { class: 'brief' }, open ? null : brief), h('span', { class: 'dim' }, open ? '–' : '+')),
				open && h('dl', { class: 'kv' },
					h('dt', {}, 'Moves'), h('dd', {}, join([...seen, ...maybe]), !seen.length && !maybe.length && 'no guess above 10%'),
					h('dt', {}, 'Item'), h('dd', {}, held || (item.length ? item : 'no guess above 5%')),
					h('dt', {}, 'Nature'), h('dd', {}, join(m.nature.filter((x) => x.p >= 0.1).map((x) => h('span', { class: 'maybe' }, `${x.name} ${pct(x.p)}`)))),
					h('dt', {}, 'Speed'), h('dd', { title: `believed at level 100: Atk ${Math.round(m.stats.atk)}, Def ${Math.round(m.stats.def)}, SpA ${Math.round(m.stats.spa)}, SpD ${Math.round(m.stats.spd)}, Spe ${spe}` },
						h('span', { class: 'maybe' }, `about ${spe}`), m.range && h('span', { class: 'dim' }, ` (can be ${m.range.spe[0]} to ${m.range.spe[1]})`)),
					set && h('dt', { title: 'The set the damage numbers use for what it has not shown. White: shown. Purple: assumed. Green: set by you.' }, 'Numbers'),
					set && h('dd', {}, part(`${set.spread.nature}, ${evs(set.spread.evs)}`, set.spread.src), ' · ', part(set.item.id ? set.item.name : 'no item', set.item.src), ' · ',
						part(set.ability.id ? set.ability.name : 'no ability', set.ability.src),
						h('div', { class: 'dim' }, set.assumed?.noData ? 'Smogon lists no set for it: an even spread is assumed.'
							: set.spread.src === 'assumed' ? `the usual spread that best fits the network's belief about its nature and stats (${pct(set.assumed?.weight ?? 0)} of Smogon's); ranges are over ${set.sets} sets` : `ranges are over ${set.sets} sets`)),
					sp && h('dt', {}, 'First'), sp && h('dd', { title: sp.detail.join('\n') }, sp.text),
					hits.length > 0 && h('dt', {}, 'You hit'), hits.length > 0 && h('dd', {}, hits.map((x) => this.line(x, m.species, `${x.name}:`)))));
		}

		ours(v) {
			if (v.hidden) return section('Our pick', null, h('div', { class: 'dim' }, 'Shown after your guess.'));
			const c = this.numbers(v);
			const foe = c?.them.find((m) => m.active && !m.fainted);
			const hit = c?.out.find((x) => x.active);
			const under = (r) => {
				if (!c) return null;
				if (r.kind === 'move' && foe && hit) {
					const m = hit.moves.find((x) => sameMove(x.id, r.id));
					return m && this.line(m, foe.species);
				}
				if (r.kind === 'switch') {
					const x = c.in.find((e) => e.to.replace(/^p[12]: /, '') === r.nick);
					const m = x && worst(x.moves);
					if (m) return this.line(m, 'it', `their ${m.name}:`);
					return x && foe ? h('div', { class: 'sub none' }, h('span', { class: 'more' }, `no move ${foe.species} has shown, or is likely to have, damages it`)) : null;
				}
				return null;
			};
			const sp = c?.speed && foe ? N.speed(c.speed, 'they', foe.spread.src === 'edited') : null;
			const most = Math.min(5, v.pick.length);
			const shown = this.more.pick || v.forced ? most : Math.min(most, ROWS[this.dense].pick);
			// what stands between a move and its target right now, or stops a Pokemon moving: said in words (`states.rs`)
			const me = c?.us.find((m) => m.active && !m.fainted);
			const state = (who, m) => m && [m.sub && `${who} Substitute up${m.sub[0] === m.sub[2] ? ', untouched' : ''} (${m.sub[0] === m.sub[1] ? m.sub[0] : `${m.sub[0]} to ${m.sub[1]}`} of ${m.sub[2]} HP)`,
				...(m.said || []).map((t) => `${who === 'their' ? 'They' : 'You'}: ${t}`)].filter(Boolean);
			const states = [...(state('their', foe) || []), ...(state('your', me) || [])];
			return section('Our pick', `we win ${pct(v.win)} (estimate)`,
				// (in the shortest window the speed keeps to one line; the whole of it is a hover away)
				sp && h('div', { class: 'spd', title: [sp.text, ...sp.detail].join('\n'), style: this.dense === 'tiny' ? 'white-space:nowrap;overflow:hidden;text-overflow:ellipsis' : null }, sp.short),
				states.length > 0 && h('div', { class: 'spd st', title: states.join('\n') }, states.join(' · ')),
				v.pick.slice(0, shown).map((r, i) => {
					const row = bar('mine', r.label, r.p, null, i === 0);
					row.dataset.token = r.token;         // which choice this row is (the test bench plays it by hand)
					return [row, under(r)];
				}),
				(most > shown || (this.more.pick && !v.forced && most > ROWS[this.dense].pick))
					&& h('div', {}, this.fold('pick', most > shown ? `show ${most - shown} more` : 'show fewer')),
				v.calc?.error && h('div', { class: 'dim' }, v.calc.error),
				v.chosen && h('div', { class: 'last' }, 'You have chosen for this turn.'));
		}

		versus(v) {
			const t = v.tally;
			const l = v.last?.theirs && { ...v.last.theirs, turn: v.last.turn };
			if (!t.turns && !v.guessFirst) return null;
			if (v.simple) {
				return section('Who guesses better', null, h('div', { class: 'why' }, t.guessed ? `After ${t.guessed} guesses in this ${v.ours ? 'game' : 'browser'}:` : 'Counted after each turn you guess.'),
					t.guessed > 0 && h('div', { class: 'winl' }, h('b', {}, `You: ${t.you} right`), h('b', {}, `Computer: ${t.modelOnGuessed} right`)),
					l && h('div', { class: 'last' }, `Last turn they ${l.text}. `, l.guess && h('span', { class: l.guessHit ? 'hit' : 'miss' }, `You said ${l.guess}. `),
						h('span', { class: l.modelHit ? 'hit' : 'miss' }, `The computer said ${l.model}.`)));
			}
			return section('You versus the model', t.guessed ? `you ${t.you} of ${t.guessed}, model ${t.modelOnGuessed} of ${t.guessed}` : 'no guesses yet',
				l && h('div', { class: 'last' }, `Turn ${l.turn}: they ${l.text}. `,
					l.guess && h('span', { class: l.guessHit ? 'hit' : 'miss' }, `You: ${l.guess}. `),
					h('span', { class: l.modelHit ? 'hit' : 'miss' }, `Model: ${l.model} (gave this ${pct(l.modelP)}).`)),
				h('div', { class: 'last' }, `Over all ${t.turns} scored turns the model's first choice was right ${t.turns ? pct(t.model / t.turns) : '-'} of the time.`));
		}
	};
})();
