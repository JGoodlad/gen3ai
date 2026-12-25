// The panel beside the battle. Everything is built with textContent: names and nicknames come from strangers.
(() => {
	const CSS = `
:host { all: initial; }
.p { position: fixed; z-index: 2147483000; top: 56px; right: 12px; width: 348px; max-height: calc(100vh - 72px); display: flex; flex-direction: column;
	background: #14171c; color: #e8eaed; border: 1px solid #353b45; border-radius: 10px; box-shadow: 0 8px 28px rgba(0,0,0,.45);
	font: 13px/1.38 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
.p.min .body, .p.min .foot, .p.min .pub { display: none; }
.bar { display: flex; align-items: center; gap: 8px; padding: 8px 8px 8px 12px; cursor: move; user-select: none; border-bottom: 1px solid #2a2f38; }
.bar b { font-size: 14px; }
.bar .turn { color: #9aa3b0; flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
button { font: inherit; color: #e8eaed; background: #272d37; border: 1px solid #3c4452; border-radius: 6px; padding: 3px 9px; cursor: pointer; }
button:hover { background: #333b48; }
button:focus-visible { outline: 2px solid #7db4ff; outline-offset: 1px; }
button.stop { background: #b3261e; border-color: #e0554b; color: #fff; font-weight: 600; }
.pub { padding: 5px 12px; font-size: 11.5px; color: #c9b27a; border-bottom: 1px solid #2a2f38; }
.body { overflow-y: auto; padding: 2px 12px 10px; }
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
.seen { color: #fff; } .maybe { color: #c5adf0; }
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
.tabs { display: flex; gap: 5px; padding: 6px 0 0; } .tabs button.on { background: #3a5a8c; }
`;
	const h = (tag, props, ...kids) => {
		const e = document.createElement(tag);
		for (const [k, v] of Object.entries(props || {})) {
			if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
			else if (k === 'class') e.className = v;
			else if (k === 'style') e.style.cssText = v || '';
			else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? '' : v);
		}
		for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) e.append(c);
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
		}

		mount() {
			if (this.host?.isConnected) return;
			this.host = h('div', { id: 'gen3ai-panel' });
			this.shadow = this.host.attachShadow({ mode: 'open' });
			this.shadow.append(h('style', {}, CSS));
			this.el = h('div', { class: 'p', role: 'complementary', 'aria-label': 'gen3ai advice' });
			this.shadow.append(this.el);
			document.documentElement.append(this.host);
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
			else if (was) this.height ??= was.offsetHeight;
			this.el.classList.toggle('min', this.min);
			this.el.dataset.room = v.room;
			this.el.dataset.decision = v.id || '';
			const autoBtn = this.autoOn
				? h('button', { class: 'stop', onclick: () => this.on.auto(false) || this.auto(false, 'Autoplay is off.') }, 'Stop autoplay')
				: h('button', { title: 'The network chooses your moves until you stop it. Off again on every page load.',
					onclick: () => this.on.auto(true) || this.auto(true, null) }, 'Autoplay');
			this.el.replaceChildren(...[
				h('div', { class: 'bar', onpointerdown: (e) => this.drag(e) }, h('b', {}, 'gen3ai'),
					h('span', { class: 'turn' }, v.turn ? `Turn ${v.turn}` : '', v.opponent ? ` against ${v.opponent}` : ''), autoBtn,
					h('button', { 'aria-label': this.min ? 'Open the panel' : 'Shrink the panel', onclick: () => {
						this.min = !this.min;
						this.draw();
					} }, this.min ? '+' : '–')),
				v.public && h('div', { class: 'pub' }, 'Public server: following Showdown\'s rules on outside help and bots is your responsibility.'),
				h('div', { class: 'body', style: this.height ? `min-height:${this.height}px` : null }, this.body(v)),
				h('div', { class: 'foot' }, h('span', { class: 'm', title: v.model ? `sha256 ${v.model.sha256 || ''}` : '' },
					v.model ? `${v.model.name}, ${v.backend === 'box' ? 'on the box' : 'in this browser'}, ${v.ms} ms` : ''),
				this.sw('Simple view', 'simple', v.simple), this.sw('Guess first', 'guess', v.guessFirst)),
			].filter(Boolean));
			this.el.querySelector('.body').scrollTop = scroll;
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
			out.push(this.expected(v), this.team(v), this.sets(v), this.ours(v), this.versus(v),
				h('div', { class: 'note' }, 'These are the model\'s beliefs, not facts. It is surest, and most often wrong, about teams unlike the ones it trained on.'));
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
			const rows = v.intent.slice(0, 7);
			const rest = v.intent.slice(7).reduce((s, r) => s + r.p, 0);
			const sw = v.intent.filter((r) => r.kind === 'switch' || r.kind === 'other_species').reduce((s, r) => s + r.p, 0);
			const mine = v.guess && v.options.find((o) => o.key === v.guess)?.label;
			return section(title, `${pct(1 - sw)} a move, ${pct(sw)} a switch`,
				rows.map((r, i) => bar(r.seen ? '' : 'guess', r.label, r.p, r.kind.startsWith('other') ? null : r.seen ? null : tag('guess'), i === 0)),
				rest > 0.005 && h('div', { class: 'dim' }, `everything else ${pct(rest)}`),
				mine && h('div', { class: 'last' }, `You expect: ${mine}`));
		}

		team(v) {
			const t = v.team;
			const seen = v.mons.map((m) => m.species + (m.fainted ? ' (fainted)' : '')).join(', ');
			return section('Their team', t.hidden ? `${6 - t.hidden} seen, ${t.hidden} unseen` : 'all six seen',
				h('div', {}, h('span', { class: 'dim' }, 'Seen: '), seen || 'none yet'),
				t.hidden > 0 && h('div', { class: 'dim', style: 'padding:4px 0 2px' }, 'Chance each of these is one of the unseen:'),
				t.rows.slice(0, 8).map((r) => bar('guess', r.species, r.p)));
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
			return h('div', { class: 'mon' },
				h('div', { onclick: flip, role: 'button', tabindex: 0, onkeydown: (e) => (e.key === 'Enter' ? flip() : null) },
					h('span', { class: 'who' }, m.species), m.active && tag('active'), h('span', { class: 'brief' }, open ? null : brief), h('span', { class: 'dim' }, open ? '–' : '+')),
				open && h('dl', { class: 'kv' },
					h('dt', {}, 'Moves'), h('dd', {}, join([...seen, ...maybe]), !seen.length && !maybe.length && 'no guess above 10%'),
					h('dt', {}, 'Item'), h('dd', {}, item.length ? item : 'no guess above 5%'),
					h('dt', {}, 'Nature'), h('dd', {}, join(m.nature.filter((x) => x.p >= 0.1).map((x) => h('span', { class: 'maybe' }, `${x.name} ${pct(x.p)}`)))),
					h('dt', {}, 'Speed'), h('dd', { title: `believed at level 100: Atk ${Math.round(m.stats.atk)}, Def ${Math.round(m.stats.def)}, SpA ${Math.round(m.stats.spa)}, SpD ${Math.round(m.stats.spd)}, Spe ${spe}` },
						h('span', { class: 'maybe' }, `about ${spe}`), m.range && h('span', { class: 'dim' }, ` (can be ${m.range.spe[0]} to ${m.range.spe[1]})`))));
		}

		ours(v) {
			if (v.hidden) return section('Our pick', null, h('div', { class: 'dim' }, 'Shown after your guess.'));
			return section('Our pick', `we win ${pct(v.win)} (estimate)`,
				v.pick.slice(0, 5).map((r, i) => bar('mine', r.label, r.p, null, i === 0)),
				v.chosen && h('div', { class: 'last' }, 'You have chosen for this turn.'));
		}

		versus(v) {
			const t = v.tally;
			const l = v.last;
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
