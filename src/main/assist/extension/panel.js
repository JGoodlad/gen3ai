// The panel beside the battle. Everything is built with textContent: names and nicknames come from strangers.
(() => {
	const CSS = `
:host { all: initial; }
/* (19: below the client's own popups and overlays, which lie at 20, and above another add-on's page: Showdex's lies at 15) */
.p { position: fixed; z-index: 19; top: 56px; right: 12px; width: 348px; max-height: calc(100vh - 72px); display: flex; flex-direction: column;
	background: #14171c; color: #e8eaed; border: 1px solid #353b45; border-radius: 10px; box-shadow: 0 8px 28px rgba(0,0,0,.45);
	font: 13px/1.38 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
.p.min .cols, .p.min .foot, .p.min .rz { display: none; }
/* A size the person gave the panel: the reference takes what the decision leaves. */
.p.sized .body { flex: 1 1 auto; }
.p.sized.two .cols { flex: 1 1 auto; }
/* The edges and the lower corners resize the panel: a thin handle on each, shown on hover, half outside the border. */
.rz { position: absolute; z-index: 2; background: transparent; touch-action: none; }
.rz:hover, .rz.on { background: rgba(125, 180, 255, .55); }
.rz.l { left: -3px; top: 12px; bottom: 12px; width: 6px; cursor: ew-resize; border-radius: 3px; }
.rz.r { right: -3px; top: 12px; bottom: 12px; width: 6px; cursor: ew-resize; border-radius: 3px; }
.rz.b { bottom: -3px; left: 12px; right: 12px; height: 6px; cursor: ns-resize; border-radius: 3px; }
.rz.bl { left: -3px; bottom: -3px; width: 13px; height: 13px; cursor: nesw-resize; border-radius: 0 0 0 9px; }
.rz.br { right: -3px; bottom: -3px; width: 13px; height: 13px; cursor: nwse-resize; border-radius: 0 0 9px 0; }
/* While the panel is dragged or resized, everything under the pointer is this sheet of the add-on's own: nothing of
   the page can be pressed by letting go over it. */
.shield { position: fixed; inset: 0; z-index: 2147483600; background: transparent; }
/* The place a dragged panel would snap to: the battle log's column. */
.snap { position: fixed; z-index: 18; box-sizing: border-box; border: 2px dashed #7db4ff; border-radius: 10px; background: rgba(125, 180, 255, .12); pointer-events: none; }
/* .cols: the decision (.now) and the reference (.body). One column: .now above .body, as one stack. Two columns
   (.p.two, when there is room beside the battle): the decision at the left, the reference at the right, each scrolling
   by itself. */
.cols { display: contents; }
.p.two .cols { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); min-height: 0; }
.p.two .now { border-bottom: 0; border-right: 1px solid #353b45; }
.p.two .body { padding-top: 0; }
.bar { display: flex; align-items: center; gap: 8px; padding: 8px 8px 8px 12px; cursor: move; user-select: none; border-bottom: 1px solid #2a2f38; }
.bar b { font-size: 14px; }
.bar b span { font-weight: 400; font-size: 12px; color: #9aa3b0; }
.bar .turn { color: #9aa3b0; flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
button { font: inherit; color: #e8eaed; background: #272d37; border: 1px solid #3c4452; border-radius: 6px; padding: 3px 9px; cursor: pointer; }
button:hover { background: #333b48; }
button:focus-visible { outline: 2px solid #7db4ff; outline-offset: 1px; }
button.stop { background: #b3261e; border-color: #e0554b; color: #fff; font-weight: 600; }
/* .now: our pick and their expected action, with this matchup's numbers. Above the scrolling part and sized to the
   window, so that it is on screen whatever is open below and wherever that is scrolled to. */
.now { flex: 0 0 auto; overflow-y: auto; padding: 0 12px; border-bottom: 1px solid #353b45; }
.now section:last-child { border-bottom: 0; }
.body { flex: 0 1 auto; min-height: 0; overflow-y: auto; padding: 2px 12px 10px; }
.now, .body { scrollbar-width: thin; scrollbar-color: #4a5463 #14171c; }
.fold { background: none; border: 0; border-radius: 0; color: #8ab8ff; padding: 1px 0; font-size: 11.5px; }
.fold:hover { background: none; text-decoration: underline; }
.sub .more.in { flex-basis: auto; }
.lt { font-size: 11.5px; color: #c3cad4; padding: 6px 0 5px; border-bottom: 1px solid #262b33; }
.lt div { overflow: hidden; display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; }
.names { padding: 1px 0; } .names .dim { display: inline-block; min-width: 54px; }
section { padding: 9px 0 8px; border-bottom: 1px solid #262b33; }
section:last-child { border-bottom: 0; }
h3 { margin: 0 0 5px; font-size: 12px; font-weight: 600; color: #aab3c0; display: flex; justify-content: space-between; gap: 8px; white-space: nowrap; }
h3 span { font-weight: 400; color: #848d9b; text-align: right; overflow: hidden; text-overflow: ellipsis; }
.row { display: grid; grid-template-columns: 1fr 64px 38px; gap: 8px; align-items: center; padding: 1.5px 0; }
.row .n { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
/* (a name whose tag must be read whole takes a second line for it, instead of cutting it off; a long tag, .long, breaks into lines itself) */
.row .n.whole { white-space: normal; } .row .n.whole .tag { display: inline-block; white-space: nowrap; } .row .n.whole .tag.no { margin-left: 0; margin-right: 5px; } .row .n.whole.long .tag.no { white-space: normal; max-width: 100%; box-sizing: border-box; margin-right: 0; line-height: 1.25; } .row .n.whole.long { overflow-wrap: anywhere; }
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
.foot .sv { color: #6f7a88; white-space: nowrap; } .foot .sv.paused, .foot .sv.stuck, .foot .sv.failed { color: #d9a45a; } .foot .sv[data-kind=other] { color: #6f7a88; flex-basis: 100%; order: -1; } .foot:has(.sv[data-kind=other]) { flex-wrap: wrap; row-gap: 4px; }
.tabs { display: flex; gap: 5px; padding: 6px 0 0; } .tabs button.on { background: #3a5a8c; }
.sub { font-size: 11.5px; color: #c9d1db; padding: 0 0 3px; margin-top: -1px; display: flex; gap: 0 6px; flex-wrap: wrap; align-items: baseline; }
.sub b { color: #fff; font-weight: 650; font-variant-numeric: tabular-nums; }
.sub.none b, .sub.unknown b { color: #97a1af; font-weight: 400; }
.sub .ko { color: #ffb86b; font-weight: 650; } .sub .ko.sure { color: #ff8f7d; }
.sub .more { color: #8b95a3; flex-basis: 100%; font-size: 11px; }
.spd { font-size: 12px; color: #d5dbe3; padding: 0 0 6px; } .spd small { display: block; color: #8b95a3; font-size: 11px; }
.spd.st { color: #e3c58a; margin-top: -3px; }
.sub.for { color: #e3c58a; } .sub.effect b { color: #d5dbe3; font-weight: 400; }
.tag.no { color: #e3c58a; border-color: #6b5a34; }
/* .bare: the last step down, for a window so short that even the few-line form does not fit. One line for each thing,
   cut at the edge (the whole of it is a hover away): our first pick, their first expected action, each with its figure. */
.bare .sub, .bare .spd { display: block; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.bare .sub > * { margin-right: 6px; } .bare section { padding: 6px 0 5px; } .bare h3 { margin-bottom: 3px; }
.row.off .n, .row.off .v { color: #97a1af; font-weight: 400; } .row.off .t i { opacity: .45; }
.grid { display: grid; gap: 2px 8px; font-size: 11.5px; margin-top: 3px; font-variant-numeric: tabular-nums; }
.grid .h { color: #8b95a3; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.grid .h.r, .grid .c { text-align: right; white-space: nowrap; overflow: hidden; } .grid .c.hot, .cap .hot { color: #ffb86b; } .grid .c.ko, .cap .ko { color: #ff8f7d; font-weight: 650; }
.cap { color: #8b95a3; font-size: 11.5px; padding: 6px 0 0; }
section.ins .cap { padding-top: 0; }
.known { color: #fff; } .assumed { color: #c5adf0; } .edited { color: #7fd6a4; }
/* The home panel (no battle on screen): one line that says whether everything is good, and its details on a click. */
.p[data-home="1"] .bar { padding: 6px 8px 6px 12px; }
.p[data-home="1"].min .hm { display: none; }
.p[data-home="1"]:not(.min) .bar .turn { visibility: hidden; }
.p[data-forced="1"] .shrink { display: none; }
.hm { overflow-y: auto; min-height: 0; padding: 0 12px 8px; scrollbar-width: thin; scrollbar-color: #4a5463 #14171c; }
.dot { display: inline-block; flex: none; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; background: #7d8794; }
.dot.ok { background: #58c08a; } .dot.warn { background: #e0a94a; } .dot.bad { background: #ef6f61; }
.hl { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0; width: 100%; text-align: left; background: none; border: 0; border-radius: 0; padding: 8px 0 6px; font-size: 13.5px; color: #e8eaed; }
.hl:hover { background: none; } .hl .say { flex: 1; min-width: 0; } .hl .dim { font-size: 11.5px; white-space: nowrap; padding-left: 8px; } .hl .car { order: 1; }
/* (a line that says what is wrong has the whole width: its age stands under it) */
.hl:not(.ok) .age { order: 2; flex-basis: 100%; padding: 2px 0 0 16px; }
.hl.ok .say { color: #6fd39b; font-weight: 650; font-size: 15px; } .hl.warn .say { color: #f0c26e; } .hl.bad .say { color: #ffb4a9; }
.it { display: grid; grid-template-columns: 16px 1fr; gap: 0 4px; padding: 2.5px 0; font-size: 12px; color: #c9d1db; overflow-wrap: anywhere; }
.it .k { font-weight: 700; color: #7d8794; } .it.ok .k { color: #58c08a; } .it.warn .k { color: #e0a94a; } .it.bad .k { color: #ef6f61; }
.it.bad .w { color: #ffb4a9; } .it.warn .w { color: #f0c26e; } .it .dim { font-size: 11px; }
.lg { font-size: 12px; color: #c9d1db; padding: 6px 0 0; margin-top: 4px; border-top: 1px solid #262b33; overflow-wrap: anywhere; }
.lg .fold { font-size: 12px; }
/* THE LOOK-BACK after a game (the panel in another mode): a coloured band, so that it is never taken for live advice;
   the way through the choices; the win estimate over the game; one line about Showdown's own picture. */
.p:focus { outline: none; } .p[data-lookback="1"]:focus-visible { outline: 2px solid #7db4ff; outline-offset: -2px; }
.p.min .lbh { display: none; }
.lbh { flex: 0 0 auto; border-bottom: 1px solid #353b45; }
.band { display: flex; align-items: center; gap: 8px; padding: 4px 8px 4px 12px; background: #6b4f12; color: #fff3d6; font-weight: 650; font-size: 12.5px; }
.band span { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.band button { background: rgba(0, 0, 0, .28); border-color: rgba(255, 255, 255, .35); color: #fff; padding: 1px 9px; font-weight: 400; }
.band button:hover { background: rgba(0, 0, 0, .45); }
.nav { display: flex; align-items: center; gap: 4px 6px; padding: 6px 12px 3px; flex-wrap: wrap; }
.nav .at { flex: 1; min-width: 150px; text-align: center; font-weight: 650; color: #fff; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.nav button:disabled { opacity: .4; cursor: default; }
.nav .fold { font-size: 12px; } .nav .gap { flex: 1; }
.wl { padding: 0 0 3px; } .wl svg { display: block; overflow: visible; } .wl .cap2 { padding: 0 12px; }
/* (the slider: the whole height of the line, and the panel's side margins beside it, are the grab area) */
.wl .sl { padding: 0 12px; cursor: grab; touch-action: none; user-select: none; -webkit-user-select: none; outline: none; } .wl .sl:focus-visible { box-shadow: inset 0 0 0 2px #7db4ff; border-radius: 4px; }
.wl text { font-size: 9.5px; fill: #7d8794; }
.p.scrub, .p.scrub * { cursor: grabbing !important; user-select: none !important; -webkit-user-select: none !important; }
.wl .cap2 { display: flex; justify-content: space-between; gap: 8px; font-size: 11px; color: #8b95a3; } .wl .cap2 b { color: #c3cad4; font-weight: 400; }
.picl { padding: 3px 12px 6px; font-size: 11.5px; color: #97a1af; } .picl.warn { color: #e3c58a; }
.three { font-size: 12px; color: #c9d1db; padding: 7px 0 7px; border-top: 1px solid #353b45; }
.body > .three { border-top: 0; border-bottom: 1px solid #262b33; }
.three > div { padding: 1.5px 0; } .three .k { color: #8b95a3; } .three h3 { margin-bottom: 3px; }
.three .wf { color: #aab3c0; font-size: 11.5px; padding: 0 0 0 10px; }
.why2 { display: flex; gap: 6px; align-items: center; padding: 3px 0 1px; }
.why2 input { flex: 1; min-width: 0; font: inherit; color: #e8eaed; background: #1c2027; border: 1px solid #3c4452; border-radius: 6px; padding: 3px 7px; }
.why2 input:focus { outline: 2px solid #7db4ff; outline-offset: 0; }
.three .q { color: #e3c58a; padding-top: 5px; }
.rv { font-size: 12.5px; color: #c9d1db; white-space: pre-wrap; overflow-wrap: anywhere; } .rv .gap { height: 7px; }
.rep { font-size: 12px; color: #c9d1db; padding: 6px 0; border-top: 1px solid #262b33; } .rep b { display: block; color: #aab3c0; font-weight: 600; margin-bottom: 2px; }
.crow { display: grid; grid-template-columns: 44px 14px 1fr; gap: 4px; width: 100%; text-align: left; background: none; border: 0; border-radius: 4px; padding: 2px 3px; font-size: 12px; color: #c9d1db; }
.crow:hover { background: #20252d; } .crow.on { background: #2a3442; color: #fff; } .crow .dim { font-variant-numeric: tabular-nums; }
.crow .x { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; } .crow .no { color: #e3c58a; }
.sm div { padding: 1.5px 0; } .sm .fold { font-size: 12.5px; text-align: left; }
`;
	const N = globalThis.Gen3Numbers;
	const R = globalThis.Gen3Rules;
	/** How many rows the part that never scrolls shows before "show more", by how much window there is. */
	const ROWS = { roomy: { pick: 5, theirs: 5 }, normal: { pick: 3, theirs: 3 }, tight: { pick: 2, theirs: 2 }, tiny: { pick: 2, theirs: 1 }, bare: { pick: 1, theirs: 1 } };
	const SHORT = ['tight', 'tiny', 'bare'];
	/** Where the panel goes (`Gen3Panel.place`), in CSS pixels: its width with one column and with two, the least a column
	 *  is worth opening at, the gap it keeps to the battle and to another add-on's panel, its distance from the window's
	 *  edge, its top (under Showdown's header), and its title bar alone. */
	const ONE = 350;
	const TWO = 700;
	const LEAST = 280;
	const GAP = 8;
	const EDGE = 12;
	const TOP = 56;
	const BAR = { width: 210, height: 44 };
	/** A size the person gives the panel: its least width and height, and the width from which it has two columns. */
	const MINW = 330;
	const MINH = 220;
	const TWO_FROM = 640;
	/** How near the log's column a dragged panel's left edge must be for the column to be offered. */
	const SNAP = 36;
	const KEY = 'gen3ai-panel-at';        // (1.2's 'gen3ai-panel' held a spot chosen for the one-column panel: it is dropped)
	/** The home panel: its width, where the person dragged it to, whether they shrank it, and what it must never cover:
	 *  the Battle button and the format and team pickers, as both public clients name them, wherever they stand. (The
	 *  older client gives its "Join lobby chat" button the Battle button's class: that one is kept clear too.) */
	const HOME = 300;
	const HOME_KEY = 'gen3ai-home-at';
	const HOME_MIN = 'gen3ai-home-min';
	const NEVER = 'button.mainmenu1, button.formatselect, button.teamselect';
	/** The rooms a team is made in (`room-teambuilder`; the newer client opens each team in a `room-team-...`), and how wide the
	 *  part is that one edits in: both clients lay the lists, the sets and the words of the search results out in the room's first 676 px. */
	const TEAMS = '.ps-room[id^="room-team"]';
	const TEAMS_W = 676;
	const H = globalThis.Gen3Health;
	const OTHERS = '[class*="showdex" i], [id*="showdex" i], [class*="calcdex" i], [id*="calcdex" i]';
	const box = (e) => {
		const r = e.getBoundingClientRect();
		return { left: Math.round(r.left), top: Math.round(r.top), right: Math.round(r.right), bottom: Math.round(r.bottom) };
	};
	const meet = (a, b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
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
	/** An element of a small drawing (the win estimate's line). */
	const svg = (name, props, ...kids) => {
		const e = document.createElementNS ? document.createElementNS('http://www.w3.org/2000/svg', name) : document.createElement(name);
		for (const [k, v] of Object.entries(props || {})) {
			if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
			else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v);
		}
		for (const c of kids.flat(4)) if (c !== null && c !== undefined && c !== false) e.append(c);
		return e;
	};
	const LB = globalThis.Gen3Lookback;
	/** The look-back: how long its opening and a question to the page are waited for; how many lines of "What followed"
	 *  stand open, by how much window there is; why a game cannot be looked back at, in plain words. */
	const LOOK_WAIT_MS = 12000;
	const PICTURE_WAIT_MS = 1500;
	/** How long the dot on the win estimate's line must rest, in a drag, before Showdown's picture is moved to its choice. */
	const REST_MS = 250;
	const FOLLOWED = { roomy: 6, normal: 4, tight: 2, tiny: 1, bare: 0 };
	const NO_LOOK = {
		'old-box': 'This game is on the box; looking back at it is available after the box\'s service is updated.',
		'no-game': 'This game is no longer kept in this browser, and the box does not hold it.',
		'box-away': 'This game is no longer kept in this browser, and the box does not answer right now. Try again when it does.',
		'no-box': 'This game is no longer kept in this browser, and no box is set up to read it from.',
		damaged: 'This game is no longer kept in this browser, and the box could not read its copy of it.',
		none: 'There is no finished game to look back at.',
		silent: 'The add-on does not answer: reload this page.',
	};

	globalThis.Gen3Panel = class {
		/** `version`: the add-on's, from its manifest (the content script reads it there; it is never typed here).
		 *  `home`: with no battle to show, the home panel is drawn (every page but the demo's, which has a start screen of its own). */
		constructor(on, version = null, { home = false } = {}) {
			this.on = on;
			this.version = version;
			this.homeOn = home;
			this.isHome = false;              // the home panel is what is drawn now (the content script reads it)
			this.checks = null;               // what the core last answered (`checks.js`), and when this page last asked
			this.asked = null;
			this.homeMin = false;             // shrunk to its bar by the person (kept)
			this.homeOpen = false;            // its details are open
			this.homeAt = null;               // where the person dragged it to (kept); null: by the rule
			this.homeNote = null;             // a mark that could not be saved
			this.views = new Map();
			this.open = new Set();
			this.autoOn = false;
			this.autoWhy = null;
			this.host = null;
			this.min = false;                 // drawn as its title bar alone (the content script reads it)
			this.minUser = null;              // the person's own choice of that; null: automatic (shrunk only where it has no room)
			this.at = null;                   // where the person put it: {x, y, w?, h?, keep?}; null: automatic
			this.pushed = false;              // the last drop lay over the battle's buttons and was moved off them
			this.two = false;                 // drawn in two columns
			this.more = { pick: false, intent: false, grid: false, followed: false };      // which folded lists the player opened
			this.dense = 'normal';
			this.lb = null;                   // THE LOOK-BACK, when the panel is in that mode (`openLook`); null: not
			this.lbN = 0;
			this.scrub = null;                // the dot on the win estimate's line is being dragged (`scrubStart`); null: not
			// (the look-back's keys: heard first of all on the page, so that none of them reaches Showdown)
			if (typeof addEventListener === 'function') for (const type of ['keydown', 'keyup', 'keypress']) addEventListener(type, (e) => this.keys(e), true);
		}

		mount() {
			if (this.host?.isConnected) return;
			this.host = h('div', { id: 'gen3ai-panel' });
			this.shadow = this.host.attachShadow({ mode: 'open' });
			this.shadow.append(h('style', {}, CSS));
			this.el = h('div', { class: 'p', role: 'complementary', 'aria-label': 'gen3ai advice' });
			// (a drag of the dot marks no text: the mouse event that would begin a selection comes after the press)
			this.el.addEventListener('mousedown', (e) => this.scrub && e.preventDefault());
			this.shadow.append(this.el);
			document.documentElement.append(this.host);
			addEventListener('resize', () => this.views.size && this.draw());       // a zoom is a resize too: `.now` is sized to the window
			try {
				localStorage.removeItem('gen3ai-panel');
				const at = JSON.parse(localStorage.getItem(KEY) || 'null');
				if (Number.isFinite(at?.x) && Number.isFinite(at?.y)) {
					this.at = { x: at.x, y: at.y, ...(Number.isFinite(at.w) && Number.isFinite(at.h) ? { w: at.w, h: at.h } : {}), ...(at.keep === true ? { keep: true } : {}) };
				}
				const home = JSON.parse(localStorage.getItem(HOME_KEY) || 'null');
				if (Number.isFinite(home?.x) && Number.isFinite(home?.y)) this.homeAt = { x: home.x, y: home.y };
				this.homeMin = localStorage.getItem(HOME_MIN) === '1';
			} catch { /* no storage */ }
		}

		/**
		 * THE HOME PANEL'S PLACE, as arithmetic on boxes (nothing here reads the page).
		 * win     [width, height] of the window
		 * blocks  what it must never cover: the Battle button, the format picker, the team picker, the part of the
		 *         teambuilder one edits in (and a battle on screen)
		 * size    the open panel as drawn: {width, height}
		 * Top right, where the battle panel stands; if it would meet a block there, bottom right; if there too, its bar
		 * alone (`shrunk`) at the first of a fixed list of spots where it meets none; and when even the bar fits nowhere,
		 * nothing is drawn (`hidden`).
		 * -> {left, top, shrunk, hidden}
		 */
		static placeHome({ win: [w, h], blocks = [], size: { width, height } }) {
			const free = (x, y, wd, ht) => x >= 0 && y >= 0 && !blocks.some((r) => meet(r, { left: x, top: y, right: x + wd, bottom: y + ht }));
			const left = Math.max(0, w - EDGE - width);
			for (const y of [TOP, Math.max(TOP, h - EDGE - height)]) if (free(left, y, width, height)) return { left, top: y, shrunk: false, hidden: false };
			const right = Math.max(0, w - EDGE - BAR.width);
			const low = h - EDGE - BAR.height;
			const down = [];
			for (let y = TOP; y <= low; y += BAR.height / 2) down.push(y);
			const spots = [[right, TOP], [right, low], [EDGE, low], [EDGE, TOP], ...down.map((y) => [right, y]), ...down.map((y) => [EDGE, y]), [right, 4]];
			const at = spots.find(([x, y]) => free(x, y, BAR.width, BAR.height));
			return at ? { left: at[0], top: at[1], shrunk: true, hidden: false } : { left: right, top: low, shrunk: true, hidden: true };
		}

		/** What the home panel must never cover, measured where the client put it: each cut to the part its room shows. */
		homeBlocks() {
			const out = [];
			for (const e of document.querySelectorAll(NEVER)) {
				if (e.closest('.ps-popup')) continue;          // (a popup of the client's lies above the panel)
				let r = box(e);
				const room = e.closest('.ps-room');
				if (room) {
					const c = box(room);
					r = { left: Math.max(r.left, c.left), top: Math.max(r.top, c.top), right: Math.min(r.right, c.right), bottom: Math.min(r.bottom, c.bottom) };
				}
				if (r.right > r.left && r.bottom > r.top) out.push(r);
			}
			// a team being made: the panel stays off all of the part one edits in, from top to bottom (beside it, or shrunk to its bar)
			for (const e of document.querySelectorAll(TEAMS)) {
				const r = e.getClientRects().length ? box(e) : null;
				if (r && r.right > r.left && r.bottom > r.top) out.push({ left: r.left, top: r.top, right: Math.min(r.right, r.left + TEAMS_W), bottom: r.bottom });
			}
			for (const room of this.shownRooms()) out.push(...this.blocks(room));
			return out;
		}

		/**
		 * THE PLACEMENT RULE, as arithmetic on boxes ({left, top, right, bottom} in CSS pixels; nothing here reads the page).
		 * win     [width, height] of the window
		 * blocks  the battle picture and its controls: never covered
		 * others  another add-on's panels (Showdex's Calcdex): never covered
		 * The panel stands right of the battle, right-aligned to the window's edge, in the widest free stretch beside the
		 * other add-on's panel when there is one: two columns when that stretch has room for them, one when it has not,
		 * and when not even a narrow column fits, the title bar alone where it covers nothing (`shrunk`; `bar` says where).
		 * With no battle on screen: one column at the window's edge.
		 * side    {left}: where a side room (the Lobby, another chat) begins, right of the battle's room; null: none.
		 *         The panel STARTS at the battle log's right edge, over the side room, and leaves the log free: in two
		 *         columns when they fit there, else in ONE column there (the person can widen it by hand). Only when not
		 *         even a narrow column fits over the side room does it stand at the window's edge, over the log.
		 * -> {cols, width, left, top, shrunk, bar, anchor}: the open panel (`width` is its whole box; `anchor`: the edge
		 *    a narrower drawing of it keeps), and the bar's place when shrunk
		 */
		static place({ win: [w, h], blocks = [], others = [], side = null }) {
			const least = blocks.length ? Math.max(...blocks.map((r) => r.right)) + GAP : 0;
			const most = w - EDGE;
			let [lo, hi] = [least, most];
			const beside = others.filter((r) => r.right > least && r.left < most);
			if (beside.length) {
				const [left, right] = [Math.min(...beside.map((r) => r.left)) - GAP, Math.max(...beside.map((r) => r.right)) + GAP];
				if (most - right >= left - least) lo = right;
				else hi = left;
			}
			const room = hi - lo;
			const from = side && blocks.length ? Math.max(lo, side.left + GAP) : null;
			const over = from === null ? 0 : hi - from;            // how much of the side room is free for the panel
			if (over >= TWO) return { cols: 2, width: TWO, left: from, anchor: 'left', top: TOP, shrunk: false, bar: null };
			if (over >= LEAST) return { cols: 1, width: Math.min(ONE, over), left: from, anchor: 'left', top: TOP, shrunk: false, bar: null };
			if (room >= TWO && blocks.length) return { cols: 2, width: TWO, left: hi - TWO, anchor: 'right', top: TOP, shrunk: false, bar: null };
			if (room >= LEAST) return { cols: 1, width: Math.min(ONE, room), left: hi - Math.min(ONE, room), anchor: 'right', top: TOP, shrunk: false, bar: null };
			// No room beside the battle. The title bar alone: right of the battle when that much is free, else at the bottom
			// of the window, else in Showdown's header; a click opens the panel at the window's edge, as the person's choice.
			const free = ([x, y]) => x >= 0 && y >= 0 && ![...blocks, ...others].some((r) => meet(r, { left: x, top: y, right: x + BAR.width, bottom: y + BAR.height }));
			const spots = [[hi - BAR.width, TOP], [most - BAR.width, h - EDGE - BAR.height], [most - BAR.width, 4]];
			const [x, y] = spots.find(free) || spots[1];
			const width = Math.max(BAR.width, Math.min(ONE, w - 2 * EDGE));
			return { cols: 1, width, left: Math.max(0, most - width), top: TOP, shrunk: true, bar: { left: Math.max(0, x), top: Math.max(0, y), width: BAR.width }, anchor: 'right' };
		}

		/**
		 * WHERE A PANEL THE PERSON LET GO OF MAY STAY, as arithmetic on boxes. A panel let go over the battle's move or
		 * switch buttons is moved to the nearest place that leaves them free, narrowed to fit if need be: onto the battle
		 * log's column when it was let go over the battle's own room, else right of the buttons or below them. Let go over
		 * the buttons a second time in a row, it stays: that is the person's choice (`keep`).
		 * box       {left, top, width, height} as let go;  win: [width, height]
		 * controls  the box of the battle's buttons, or null;  column: {left, right} of the log's column, or null
		 * pushed    the drop before this one was moved off the buttons
		 * -> {box, pushed, keep, moved}
		 */
		static settle({ box: b, win: [w, h], controls = null, column = null, pushed = false }) {
			const edges = (x) => ({ left: x.left, top: x.top, right: x.left + x.width, bottom: x.top + x.height });
			if (!controls || !meet(edges(b), controls)) return { box: b, pushed: false, keep: false, moved: false };
			if (pushed) return { box: b, pushed: true, keep: true, moved: false };
			const spots = [];
			if (column && column.right - column.left >= MINW && b.left + b.width / 2 < column.right) spots.push({ ...b, left: column.left, width: Math.min(b.width, column.right - column.left) });
			else {
				const left = controls.right + GAP;
				if (w - EDGE - left >= MINW) spots.push({ ...b, left, width: Math.min(b.width, w - EDGE - left) });
				const top = controls.bottom + GAP;
				if (h - EDGE - top >= MINH) spots.push({ ...b, top, height: Math.min(b.height, h - EDGE - top) });
			}
			const far = (x) => Math.abs(x.left - b.left) + Math.abs(x.top - b.top);
			const best = spots.sort((x, y) => far(x) - far(y))[0];
			return best ? { box: best, pushed: true, keep: false, moved: true } : { box: b, pushed: true, keep: true, moved: false };
		}

		/** Where a side room begins, right of the battle's own room: {left}, or null with none on screen. */
		side(room) {
			const el = room && document.getElementById(`room-${room}`);
			if (!el) return null;
			const mine = box(el);
			const beside = [...document.querySelectorAll('.ps-room')].filter((e) => e !== el && !e.contains(el) && !el.contains(e) && e.offsetParent !== null).map(box)
				.filter((r) => r.right - r.left >= 100 && r.left >= mine.right - 2 && r.top < innerHeight && r.bottom > TOP);
			return beside.length && mine.right < innerWidth - 100 ? { left: mine.right } : null;
		}

		/** The battle log's column: from the battle's right edge to its room's, the height of the window. Or null. */
		column(room) {
			const el = room && document.getElementById(`room-${room}`);
			const blocks = this.blocks(room);
			if (!el || !blocks.length) return null;
			const left = Math.max(...blocks.map((r) => r.right)) + GAP;
			const right = Math.min(box(el).right, innerWidth - EDGE);
			return right - left >= MINW ? { left, right, top: TOP, bottom: innerHeight - EDGE } : null;
		}

		/** The battle's own buttons, as one box (both public clients name it so); null with none on screen. */
		controls(room) {
			const el = room && document.getElementById(`room-${room}`)?.querySelector('.battle-controls');
			const r = el && box(el);
			return r && r.right > r.left && r.bottom > r.top ? r : null;
		}

		/** The rule's answer for the page as it is now. */
		ruled(room) {
			return Gen3Panel.place({ win: [innerWidth, innerHeight], blocks: this.blocks(room), others: this.others(room), side: this.side(room) });
		}

		/** The battle picture and its controls of the battle on screen, as boxes (both public clients name them so). */
		blocks(room) {
			const el = room && document.getElementById(`room-${room}`);
			return el ? [...el.querySelectorAll('.battle, .battle-controls')].map(box).filter((r) => r.right > r.left && r.right > 0) : [];
		}

		/** Another add-on's panels on the page (Showdex): what it names so, visible and large, and not a parent of the battle. */
		others(room) {
			const el = room && document.getElementById(`room-${room}`);
			return [...document.querySelectorAll(OTHERS)].filter((e) => !(el && e.contains(el)) && e !== this.host && getComputedStyle(e).visibility !== 'hidden').map(box)
				.filter((r) => r.right - r.left >= 200 && r.bottom - r.top >= 200 && r.right > 0 && r.left < innerWidth && r.bottom > TOP && r.top < innerHeight);
		}

		/**
		 * Where the panel is drawn now: {cols, width, left, top, dragged}. A spot the person dragged it to wins over the rule
		 * (until a double click on the title bar); so does their own choice to open or shrink it.
		 */
		layout(room, v = null) {
			const lay = this.ruled(room);
			this.rule = JSON.stringify(lay);
			this.min = this.minUser ?? (this.at ? false : lay.shrunk);
			if (this.at) {
				// a size of the person's own: its width says how many columns; without one, the rule's columns, and the width
				// the panel is REALLY drawn with (one column wherever there is no decision to show: a game that is over, the
				// simple view, the notice about the rules, the panel shrunk to its bar). The place is limited by that width:
				// limited by the two-column width, a one-column panel could not be put at the window's right edge and
				// jumped back by the difference when let go.
				const sized = this.at.w !== undefined;
				const drawn = sized ? null : this.twoFor(v, lay.cols) ? lay.width : Math.min(lay.width, ONE);
				let b = this.own(lay, drawn);
				// the page's layout changed under a remembered place, which now lies over the battle's buttons: moved off
				// them once, as on letting go (unless the person put it there twice: `keep`)
				if (!this.at.keep && !this.moving) {
					const s = Gen3Panel.settle({ box: b, win: [innerWidth, innerHeight], controls: this.controls(room), column: this.column(room) });
					if (s.moved) {
						this.put(s.box, true);
						b = this.own(lay, drawn);
					}
				}
				return { cols: sized ? (b.width >= TWO_FROM ? 2 : 1) : lay.cols, width: b.width, left: b.left, top: b.top, height: sized ? b.height : null, dragged: true, sized };
			}
			if (this.min && lay.shrunk) return { cols: 1, ...lay.bar };
			return lay;
		}

		/** Whether a view is drawn in two columns where the rule (or the person's width) gives two: only with a decision to
		 *  show; a turn being read keeps the shape of the turn before. */
		twoFor(v, cols) {
			if (!v || cols !== 2 || this.min) return false;
			if (v.lookback) return true;         // (the look-back: two columns wherever the rule or the person's width gives two)
			return (v.status === 'reading' && this.two) || (v.status === 'ready' && !v.simple && !v.rules && !this.gone);
		}

		/** The person's own box for the panel, kept inside the window: {left, top, width, height}. */
		own(lay, drawn = null) {
			const width = this.at.w !== undefined ? Math.min(Math.max(MINW, this.at.w), Math.max(MINW, innerWidth)) : drawn ?? lay.width;
			const at = this.clamp(this.at, width);
			const height = this.at.h !== undefined ? Math.min(Math.max(MINH, this.at.h), Math.max(MINH, innerHeight - at.top - 4)) : Math.max(MINH, innerHeight - at.top - 16);
			return { ...at, width, height };
		}

		/** Keep a box as the person's own place (and size, when `sized`), for this page and the next load. */
		put(b, sized, keep = false) {
			this.at = { x: Math.round(b.left), y: Math.round(b.top), ...(sized ? { w: Math.round(b.width), h: Math.round(b.height) } : {}), ...(keep ? { keep: true } : {}) };
			try {
				localStorage.setItem(KEY, JSON.stringify(this.at));
			} catch { /* no storage */ }
		}

		/** A sheet of the add-on's own under the pointer while the panel is dragged or resized (`.shield`). */
		shield(cursor) {
			const s = h('div', { class: 'shield', style: `cursor:${cursor}` });
			this.shadow.append(s);
			return s;
		}

		/**
		 * The panel was let go at `b` after a drag or a resize. Near the log's column a dragged panel takes the column
		 * (`snap`); over the battle's buttons it is moved off them, unless that happens twice in a row (`settle`).
		 */
		letGo(b, sized, snap = false) {
			const room = this.current()?.room;
			const col = this.column(room);
			let keep = false;
			if (snap && col) {
				b = { left: col.left, top: col.top, width: col.right - col.left, height: col.bottom - col.top };
				sized = true;
				this.pushed = false;
			} else {
				const s = Gen3Panel.settle({ box: b, win: [innerWidth, innerHeight], controls: this.controls(room), column: col, pushed: this.pushed });
				({ box: b, keep } = s);
				this.pushed = s.pushed && !s.keep;
				sized = sized || s.moved;
			}
			this.put(b, sized, keep);
			this.draw();
		}

		clamp({ x, y }, width) {
			return { left: Math.min(Math.max(0, x), Math.max(0, innerWidth - width)), top: Math.min(Math.max(0, y), Math.max(0, innerHeight - 60)) };
		}

		drag(e) {
			if (e.target.closest('button') || e.button > 0) return;
			const r = this.el.getBoundingClientRect();
			const dx = e.clientX - r.left;
			const dy = e.clientY - r.top;
			const home = this.isHome;         // (the home panel keeps a spot of its own, and no size)
			const sized = !home && this.at?.w !== undefined;
			const col = home || this.min ? null : this.column(this.current()?.room);
			let moved = false;
			let sheet = null;
			let ghost = null;
			let near = false;
			let last = null;
			const move = (m) => {
				if (!moved) {
					moved = true;
					this.moving = true;
					this.dragging = true;            // (nothing draws the panel anew under the hand: `draw`)
					sheet = this.shield('move');
					if (!home) this.minUser = this.min;         // (a shrunk panel that is moved stays shrunk)
				}
				const at = this.clamp({ x: m.clientX - dx, y: m.clientY - dy }, r.width);
				last = at;
				Object.assign(this.el.style, { left: `${at.left}px`, top: `${at.top}px`, right: 'auto' });
				// near the battle log's column: offered as the place to let go
				near = !!col && Math.abs(at.left - col.left) <= SNAP && at.top < col.bottom - 60;
				if (near && !ghost) {
					ghost = h('div', { class: 'snap', style: `left:${col.left}px;top:${col.top}px;width:${col.right - col.left}px;height:${col.bottom - col.top}px` });
					this.shadow.append(ghost);
				} else if (!near && ghost) {
					ghost.remove();
					ghost = null;
				}
			};
			const up = () => {
				removeEventListener('pointermove', move, true);
				removeEventListener('pointerup', up, true);
				removeEventListener('pointercancel', up, true);
				sheet?.remove();
				ghost?.remove();
				this.moving = false;
				this.dragging = false;
				if (!moved || !last) return;
				if (home) {
					// (the home panel dropped on the Battle button or a picker is not left there: it goes back to its rule)
					const on = this.homeBlocks().some((b) => meet(b, { left: last.left, top: last.top, right: last.left + r.width, bottom: last.top + r.height }));
					this.homeAt = on ? null : { x: last.left, y: last.top };
					try {
						if (this.homeAt) localStorage.setItem(HOME_KEY, JSON.stringify(this.homeAt));
						else localStorage.removeItem(HOME_KEY);
					} catch { /* no storage */ }
					this.draw();
					return;
				}
				this.letGo({ left: last.left, top: last.top, width: r.width, height: r.height }, sized, near);
			};
			addEventListener('pointermove', move, true);
			addEventListener('pointerup', up, true);
			addEventListener('pointercancel', up, true);
		}

		/** An edge or a lower corner is dragged: the panel's width and height follow, never under the least that keeps it readable. */
		resize(e, edge) {
			if (e.button > 0) return;
			e.preventDefault();
			e.stopPropagation();
			const r = this.el.getBoundingClientRect();
			const start = { left: r.left, top: r.top, width: r.width, height: r.height };
			const sheet = this.shield(getComputedStyle(e.currentTarget).cursor);
			let b = start;
			let frame = 0;
			this.moving = true;
			const move = (m) => {
				const x = Math.min(Math.max(0, m.clientX), innerWidth);
				const y = Math.min(Math.max(0, m.clientY), innerHeight);
				b = { ...start };
				if (edge.includes('l')) {
					b.left = Math.min(x, start.left + start.width - MINW);
					b.width = start.left + start.width - b.left;
				}
				if (edge.includes('r')) b.width = Math.max(MINW, x - start.left);
				if (edge.includes('b')) b.height = Math.max(MINH, y - start.top);
				// (drawn anew at most once a frame: the columns and the density follow the size as it is dragged)
				if (!frame) {
					frame = requestAnimationFrame(() => {
						frame = 0;
						this.put(b, true, this.at?.keep === true);
						this.draw();
					});
				}
			};
			const up = () => {
				removeEventListener('pointermove', move, true);
				removeEventListener('pointerup', up, true);
				removeEventListener('pointercancel', up, true);
				if (frame) cancelAnimationFrame(frame);
				sheet.remove();
				this.moving = false;
				this.letGo(b, true);
			};
			addEventListener('pointermove', move, true);
			addEventListener('pointerup', up, true);
			addEventListener('pointercancel', up, true);
		}

		/** A double click on the title bar: back to the automatic place, and to opening and shrinking by itself. */
		home(e) {
			if (e.target.closest('button')) return;
			if (this.isHome) this.homeAt = null;
			else {
				this.at = null;
				this.pushed = false;
				this.minUser = null;
			}
			try {
				localStorage.removeItem(this.isHome ? HOME_KEY : KEY);
			} catch { /* no storage */ }
			this.draw();
		}

		/** The core's answer to the home panel's question (`checks.js`); `asking`: this page has just asked again. */
		health(data) {
			this.checks = data;
			if (this.isHome) this.draw();
		}

		asking(at) {
			this.asked = at;
		}

		/** The last game alone changed (a mark was set or removed), or could not be. */
		lastGame(last, note) {
			if (this.checks) this.checks = { ...this.checks, last };
			this.homeNote = note || null;
			// (the look-back's first page sets and removes the same mark: it says what the store now holds)
			const lb = this.lb;
			if (lb?.copy && last?.game === lb.game) {
				if (LB.inconclusive(lb.copy) !== (last.mark === true)) lb.copy.marks.push({ k: 'mark', on: 'game', mark: 'inconclusive', set: last.mark === true });
				lb.markNote = note || null;
			}
			if (this.isHome || lb) this.draw();
		}

		/** Start showing the home panel before any battle has spoken (the content script calls it once the page has a root). */
		start() {
			if (this.homeOn) this.draw();
		}

		view(v) {
			this.views.set(v.room, v);
			this.latest = v.room;
			// (a battle of your own has started, or is being played: the look-back closes by itself)
			if (this.lb && v.mine) this.closeLook();
			else this.draw();
		}

		auto(on, why) {
			this.autoOn = on;
			this.autoWhy = why;
			this.draw();
		}

		fatal(text) {
			this.gone = text;
			this.autoOn = false;
			if (this.views.size || this.homeOn) this.draw();
		}

		/** The battle rooms on screen. */
		shownRooms() {
			return [...document.querySelectorAll('[id^="room-battle-"]')].filter((e) => e.offsetParent !== null || getComputedStyle(e).display !== 'none')
				.map((e) => e.id.slice('room-'.length));
		}

		/**
		 * The battle the panel is about: the one on screen. With none on screen, a battle of this page that is being
		 * PLAYED (in another tab of the client) keeps the panel; with none of those either there is no battle to show
		 * (null), and the home panel is drawn. (A panel made with no home panel shows the battle that spoke last: no page
		 * makes one so any more; the demo's page did at first, and kept a finished game on screen.)
		 */
		current() {
			const shown = this.shownRooms();
			const at = /battle-[a-z0-9-]+/.exec(location.pathname + location.hash)?.[0];
			const room = shown.length ? (shown.includes(at) ? at : shown[0]) : null;
			// never another battle's advice beside the one on screen
			if (room) return this.views.get(room) || (this.views.size ? { ...this.views.get(this.latest), room, status: 'reading', reason: null, turn: 0, opponent: null, model: null, last: null } : null);
			if (!this.homeOn) return this.views.get(at) || this.views.get(this.latest);
			const played = [...this.views.values()].filter((v) => v.mine);
			return played.find((v) => v.room === at) || played.find((v) => v.room === this.latest) || played.at(-1) || null;
		}

		draw() {
			// (while the panel is dragged it is where the hand has it: a new view from the add-on's core waits for the letting go)
			if (this.dragging) return;
			const v = this.current();
			const home = document.getElementById('gd');       // the demo's three buttons: nothing to say over them
			if (this.host) this.host.style.display = home && !home.hidden ? 'none' : '';
			if (this.lb) {
				this.drawLook();
				return;
			}
			if (!v) {
				if (this.homeOn) this.drawHome();
				return;
			}
			this.isHome = false;
			this.mount();
			this.watchRoom();
			const lay = this.layout(v.room, v);
			const was = this.el.querySelector('.body');
			const scroll = was?.scrollTop || 0;
			// while a new turn is read the panel keeps its size (and shows nothing old): it does not jump every turn
			if (was && v.status !== 'reading') this.height = null;
			else if (was) this.height ??= this.two ? this.el.querySelector('.cols').offsetHeight : was.offsetHeight + (this.el.querySelector('.now')?.offsetHeight || 0);
			// how much room `.now` has: the window (a zoom shrinks it), less the bar and the foot
			const room = (lay.height ?? innerHeight - lay.top - 16) - 40 - 34;
			// One column: roomy and normal leave the scrolling part below a fair share; a short window gets the few-line form,
			// and a very short one (under about 450px of window) the fewest rows. Two columns: the decision has the whole
			// height of its own column, so it starts with everything
			const fits = lay.cols === 2 ? 'roomy' : room >= 900 ? 'roomy' : room >= 600 ? 'normal' : room >= 330 ? 'tight' : 'tiny';
			// ... and what has to go in it: a turn with more to say (a Substitute, moves that can KO, a Hidden Power's types) is
			// drawn again one step more compact until it fits, so that it never needs scrolling
			const steps = ['roomy', 'normal', 'tight', 'tiny', 'bare'];
			let fit = false;
			for (let at = steps.indexOf(fits); ; at++) {
				this.dense = steps[at];
				fit = this.paint(v, room, scroll, lay);
				if (fit || at === steps.length - 1) break;
			}
			// a height of the person's own that the decision does not fit even at its barest: the decision wins, and the
			// panel is as tall as the window allows for this turn
			if (!fit && lay.height) this.paint(v, innerHeight - lay.top - 16 - 40 - 34, scroll, { ...lay, height: null });
		}

		/** Draw the panel at the density set, where `lay` says; true when the part that never scrolls fits its room. */
		paint(v, room, scroll, lay = { cols: 1, width: ONE, left: 0, top: TOP }) {
			this.pinned = [];
			// (two columns are worth it when there is a decision to show; a turn being read keeps the shape of the turn before)
			const reading = v.status === 'reading' && this.two && !this.min && lay.cols === 2;
			this.two = this.twoFor(v, lay.cols);
			const below = this.body(v);
			// (a place of the person's own comes with the width it was limited by: `layout`)
			const width = lay.sized || lay.dragged || this.two ? lay.width : Math.min(lay.width, ONE);
			// (one column where two would fit, and a panel shrunk by hand: at the same edge, the one the rule anchors it to)
			Object.assign(this.el.style, { left: `${lay.dragged || lay.anchor === 'left' ? lay.left : lay.left + lay.width - width}px`, top: `${lay.top}px`, right: 'auto', width: `${width - 2}px`,
				height: lay.height && !this.min ? `${lay.height}px` : '', maxHeight: lay.height && !this.min ? 'none' : `calc(100vh - ${lay.top + 12}px)`, display: '' });
			this.el.classList.toggle('sized', !!lay.height && !this.min);
			this.el.classList.toggle('min', this.min);
			this.el.classList.toggle('two', this.two);
			this.el.dataset.cols = this.two ? 2 : 1;
			this.el.dataset.home = '';
			this.el.dataset.forced = '';
			this.el.dataset.lookback = '';
			this.el.tabIndex = -1;
			this.el.dataset.room = v.room;
			this.el.dataset.decision = v.id || '';
			// only the demo page's Watch scene has it (`v.autoplay`); in a battle of your own the add-on informs and never acts
			const autoBtn = !v.autoplay ? null : this.autoOn
				? h('button', { class: 'stop', onclick: () => this.on.auto(false) || this.auto(false, 'Autoplay is off.') }, 'Stop autoplay')
				: h('button', { title: 'The network chooses the moves until you stop it. Off again on every page load.',
					onclick: () => this.on.auto(true) || this.auto(true, null) }, 'Autoplay');
			this.el.replaceChildren(...[
				// the edges and the lower corners resize it (never the top: that is the bar, which moves it)
				...['l', 'r', 'b', 'bl', 'br'].map((edge) => h('div', { class: `rz ${edge}`, title: 'Drag to resize the panel. A double click on its title bar puts place and size back.', onpointerdown: (ev) => this.resize(ev, edge) })),
				h('div', { class: 'bar', title: 'Drag to move the panel; drag an edge or a lower corner to resize it. Double-click here to put place and size back beside the battle.', onpointerdown: (e) => this.drag(e), ondblclick: (e) => this.home(e) },
					h('b', {}, 'gen3ai', this.version && h('span', {}, ` ${this.version}`)),
					h('span', { class: 'turn' }, v.turn ? `Turn ${v.turn}` : '', v.opponent ? ` against ${v.opponent}` : ''), autoBtn,
					h('button', { 'aria-label': this.min ? 'Open the panel' : 'Shrink the panel', onclick: () => {
						this.minUser = !this.min;
						this.draw();
					} }, this.min ? '+' : '–')),
				// (two columns: each has the whole height and scrolls by itself; one: the decision leaves the reference a share)
				h('div', { class: 'cols', style: this.two && this.height ? `min-height:${this.height}px` : null },
					reading ? h('div', { class: 'now' }, below)
						: this.pinned.length > 0 && h('div', { class: `now${this.dense === 'bare' ? ' bare' : ''}`,
							style: `max-height:${this.two ? Math.max(200, room) : Math.max(200, room - { roomy: 140, normal: 140, tight: 50, tiny: 12, bare: 12 }[this.dense])}px` }, this.pinned),
					h('div', { class: 'body', style: this.two ? `max-height:${Math.max(200, room)}px` : this.height ? `min-height:${this.height}px` : null }, reading ? null : below)),
				h('div', { class: 'foot' }, h('span', { class: 'm', title: v.model ? `sha256 ${v.model.sha256 || ''}` : '' },
					v.model ? `${v.model.name}, ${v.backend === 'box' ? 'on the box' : 'in this browser'}, ${v.ms} ms` : ''),
				v.saving && this.saving(v.saving),
				this.sw('Simple view', 'simple', v.simple), this.sw('Guess first', 'guess', v.guessFirst)),
			].filter(Boolean));
			this.el.querySelector('.body').scrollTop = scroll;
			const now = this.el.querySelector('.now');
			return !now || now.scrollHeight <= now.clientHeight + 1;
		}

		/** The foot's word on saving. A game that is not on Showdown, or a test game, is said in grey: never as a fault. */
		saving(sv) {
			const test = sv.kind === 'other';
			const label = sv.state === 'notsaved' ? sv.text
				: test ? { saving: 'saving as a test game', saved: 'saved as a test game', waiting: 'test game waits here', paused: 'test games paused', stuck: 'test game here only', failed: 'test game not saving' }[sv.state]
					: { saving: 'saving', saved: 'saved', waiting: 'saving here', paused: 'saving paused', stuck: 'saved here only', failed: 'not saving' }[sv.state];
			const why = sv.state === 'notsaved' ? 'Only your games on Showdown (play.pokemonshowdown.com) are saved to your box; the add-on\'s settings can save other games too, as test games, apart from yours.'
				: test ? 'Test games are saved apart from your games, into the box\'s folder for test games; the switch is in the add-on\'s settings.'
					: 'Your games are saved to your box, the other player\'s name replaced; the switch is in the add-on\'s settings.';
			return h('span', { class: `sv ${sv.state}`, 'data-kind': test ? 'other' : null, title: `${sv.text.replace(/^not saved/, 'Not saved')}. ${why}` }, label);
		}

		sw(label, key, on) {
			return h('label', { class: 'sw' }, h('input', { type: 'checkbox', checked: on, 'data-key': key, onchange: (e) => this.on.set(key, e.target.checked) }), label);
		}

		watchRoom() {
			if (this.timer) return;
			// against what is DRAWN, not what was on screen at the last look: the player may go away and back in between
			this.timer = setInterval(() => {
				const home = document.getElementById('gd');
				const v = this.current();
				// (the look-back: drawn again when its place would change, or when an answer it waits for is overdue)
				if (this.lb) {
					if (!this.dragging && (this.lookRoom() !== this.lb.layRoom || this.rule !== JSON.stringify(this.ruled(this.lb.layRoom)) || this.lookOverdue())) this.draw();
					return;
				}
				// (the home panel: drawn again only when what it says has changed, and moved when its rule says so)
				if (!v && this.homeOn) {
					if (!this.dragging) this.draw();
					return;
				}
				const room = v?.room;
				// (and when the rule would now put it elsewhere: the window, the battle's own size, another add-on's panel opened or closed)
				const moved = () => this.host.style.display !== 'none' && this.rule !== JSON.stringify(this.ruled(room));
				if (room !== this.el.dataset.room || (home && !home.hidden) !== (this.host.style.display === 'none' && !!home) || moved()) this.draw();
			}, 300);
		}

		/**
		 * THE HOME PANEL: no battle on screen and none being played. One line that says whether everything is good
		 * (`health.js` words what the core checked), its items and the last game on a click.
		 */
		drawHome() {
			this.mount();
			// (the demo's own start screen: nothing to say over it, as for the battle panel)
			const start = document.getElementById('gd');
			this.host.style.display = start && !start.hidden ? 'none' : '';
			this.watchRoom();
			const first = !this.isHome;
			this.isHome = true;
			if (first) this.on.home?.();                   // (the panel has just become the home panel: the page asks the core)
			const m = H.line(this.checks, Date.now(), { version: this.version, gone: !!this.gone, asked: this.asked });
			const blocks = this.homeBlocks();
			const clear = (at, width, height) => !blocks.some((r) => meet(r, { left: at.left, top: at.top, right: at.left + width, bottom: at.top + height }));
			const width = Math.min(HOME, innerWidth - 2 * EDGE);
			/** Paint it (only when what it says has changed), at its width, and say how large it is. */
			const paint = (details, bar) => {
				const key = JSON.stringify([m, bar, details, this.homeNote]);
				if (key !== this.homeDrawn || this.el.dataset.home !== '1') this.paintHome(m, details);
				this.homeDrawn = key;
				this.el.classList.toggle('min', bar);
				Object.assign(this.el.style, { display: '', right: 'auto', width: `${(bar ? BAR.width : width) - 2}px` });
				const r = this.el.getBoundingClientRect();
				return { width: Math.round(r.width), height: Math.round(r.height) };
			};
			/** Where the open panel goes: the spot the person dragged it to while it covers nothing there, else the rule. */
			const open = (details) => {
				const size = paint(details, false);
				const at = this.homeAt && this.clamp(this.homeAt, size.width);
				return at && clear(at, size.width, size.height) ? { ...at, shrunk: false, hidden: false } : Gen3Panel.placeHome({ win: [innerWidth, innerHeight], blocks, size });
			};
			let lay = this.homeMin ? { shrunk: true } : open(this.homeOpen);
			if (lay.shrunk && !this.homeMin && this.homeOpen) lay = open(false);       // (no room for the details: the one line alone)
			// its bar alone: by the person's choice, or because the open panel would cover what it must not
			if (lay.shrunk) {
				paint(false, true);
				const at = this.homeMin && this.homeAt && this.clamp(this.homeAt, BAR.width);
				lay = at && clear(at, BAR.width, BAR.height) ? { ...at, shrunk: true, hidden: false } : { ...Gen3Panel.placeHome({ win: [innerWidth, innerHeight], blocks, size: BAR }), shrunk: true };
			}
			this.el.dataset.forced = lay.shrunk && !this.homeMin ? '1' : '';
			Object.assign(this.el.style, { left: `${lay.left}px`, top: `${lay.top}px`, maxHeight: `calc(100vh - ${lay.top + 12}px)`, display: lay.hidden ? 'none' : '' });
		}

		/** The home panel's contents from `health.js`'s answer. `details`: its items and the last game are open. */
		paintHome(m, details) {
			const mark = { ok: '✓', bad: '✗', warn: '!', off: '–', old: '…' };
			const act = (label, set) => h('button', { class: 'fold', onclick: () => this.on.lastMark?.(m.last.game, set) }, label);
			const l = m.last;
			// the last game: its result, whether it is on the box, and the mark "inconclusive" (the rule is `health.js` `offers`)
			const last = l && h('div', { class: 'lg', 'data-game': l.game, title: 'An inconclusive game counts as neither a win nor a loss in anything that reads your saved games; its turns stay fully usable.' },
				h('div', {}, l.text, h('span', { class: 'dim' }, ` · ${l.age}`)),
				h('div', { class: l.saved.tone === 'ok' ? 'dim' : 'miss' }, `${l.saved.text}.`),
				l.marked ? h('div', {}, 'Marked inconclusive: neither a win nor a loss. ', l.canMark && act('Remove the mark', false))
					: l.offer && l.canMark ? h('div', {}, `${l.why} If you left for an outside reason, `, act('mark it inconclusive', true), '.') : null,
				// (the look-back: every choice of this game, with what the panel showed at it)
				h('div', {}, h('button', { class: 'fold', 'data-look': l.game, title: 'Step through the choices of this game, with what the panel showed at each.', onclick: () => this.openLook({ game: l.game }) }, 'Look back at it')),
				this.homeNote && h('div', { class: 'miss' }, this.homeNote));
			const min = () => {
				this.homeMin = !this.homeMin;
				try {
					localStorage.setItem(HOME_MIN, this.homeMin ? '1' : '0');
				} catch { /* no storage */ }
				this.draw();
			};
			this.el.dataset.home = '1';
			this.el.dataset.lookback = '';
			this.el.tabIndex = -1;
			this.el.dataset.room = '';
			this.el.dataset.decision = '';
			this.el.dataset.cols = 1;
			this.el.dataset.tone = m.tone;
			this.el.replaceChildren(
				h('div', { class: 'bar', title: `${m.line} Drag to move the panel. Double-click to put it back.`, onpointerdown: (e) => this.drag(e), ondblclick: (e) => this.home(e) },
					h('b', {}, 'gen3ai', this.version && h('span', {}, ` ${this.version}`)),
					h('span', { class: 'turn' }, h('span', { class: `dot ${m.tone}` }), m.short),
					h('button', { class: 'shrink', 'aria-label': this.homeMin ? 'Open the panel' : 'Shrink the panel', onclick: min }, this.homeMin ? '+' : '–')),
				h('div', { class: 'hm' },
					h('button', { class: `hl ${m.tone}`, 'aria-expanded': details ? 'true' : 'false', title: details ? 'Hide the details' : 'Show what was checked', onclick: () => {
						this.homeOpen = !this.homeOpen;
						this.draw();
					} }, h('span', { class: `dot ${m.tone}` }), h('span', { class: 'say' }, m.line), m.age && h('span', { class: 'dim age' }, `checked ${m.age}`), h('span', { class: 'dim car' }, details ? '▾' : '▸')),
					details && m.items.map((it) => h('div', { class: `it ${it.tone}`, 'data-key': it.key },
						h('span', { class: 'k' }, mark[it.tone] || '·'), h('span', { class: 'w' }, it.text, it.age && it.tone === 'ok' && h('span', { class: 'dim' }, ` · checked ${it.age}`),
							it.age && it.tone === 'old' && h('span', { class: 'dim' }, ` · last checked ${it.age}`)))),
					// (a game that has just ended stays under the one line for a while; later it is among the details)
					(details || l?.recent) && last));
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
				// (`detail`: what exactly did not fit, on hover, for whoever looks into it)
				if (!(v.halt && v.status === 'refused')) out.push(h('div', { class: `msg${bad ? ' bad' : ''}`, ...(v.detail ? { title: v.detail, 'data-detail': '1' } : {}) }, v.reason || 'Thinking about this turn…'));
				if (v.status === 'ended') out.push(this.afterGame(v));
				if (v.status !== 'reading' && (!v.simple || v.guessFirst)) out.push(this.versus(v));
				return out;
			}
			if (v.simple) return [...out, ...this.simple(v)];
			// LEFT (or above), never scrolling: this turn's decision. RIGHT (or below), scrolling: reference
			this.pinned = [this.lastTurn(v), this.ours(v), this.expected(v)];
			const c = this.numbers(v);
			out.push(!v.forced && !v.hidden && c && this.switchIns(c, v.intent), this.team(v), this.sets(v), this.versus(v),
				h('div', { class: 'note' }, 'Damage, KO chances and speed are arithmetic for the set shown. Everything else is the model\'s belief, not fact: it is surest, and most often wrong, about teams unlike the ones it trained on.'));
			return out;
		}

		/**
		 * After a game of your own: the mark "inconclusive", for a game left for an outside reason. Offered quietly here (a
		 * line, never a popup), only when the game ended by your own forfeit, timer or disconnect. Set and removed here.
		 */
		afterGame(v) {
			// THE RULE (`health.js` `offers`): the mark is offered only when the game ended by your own forfeit, timer or
			// disconnect. Never after a win however it came, a loss played to the end or a tie, nor when how it ended or by
			// whom is not known. A mark that is on can always be removed.
			const offer = v.canMark && !v.inconclusive ? H.offers(v.end) : null;
			// THE LOOK-BACK is offered here, quietly, for a game of yours that was saved (`v.game`), while no battle is being played
			const look = v.game && ![...this.views.values()].some((x) => x.mine)
				&& h('div', { class: 'look' }, h('button', { class: 'fold', title: 'Step through the choices of this game, with what the panel showed at each.', onclick: () => this.openLook({ game: v.game, room: v.room }) }, 'Look back at this game'));
			if (!offer && !v.inconclusive && !v.markNote && !look) return null;
			const act = (label, set) => h('button', { class: 'fold', onclick: () => this.on.gameMark(v.room, set) }, label);
			const left = offer === 'forfeit' ? 'You forfeited this game.' : 'You lost this game on the timer.';
			return h('div', { class: 'note after' },
				(offer || v.inconclusive) && h('div', { title: 'An inconclusive game counts as neither a win nor a loss in anything that reads your saved games; its turns stay fully usable. The number of such games is shown beside your record.' },
					v.inconclusive ? ['Marked inconclusive: neither a win nor a loss. ', v.canMark && act('Remove the mark', false)]
						: [`${left} If you left for an outside reason, `, act('mark it inconclusive', true), ': it then counts as neither a win nor a loss.']),
				v.markNote && h('div', { class: 'miss' }, v.markNote), look);
		}

		// ---------------------------------------------------------------------------------------- THE LOOK-BACK
		// After a game the panel can step back through its CHOICES (`lookback.js` holds the copy it reads and every
		// sentence). It is the panel in another mode: the same place, size and resize rules, the same drawing code for a
		// step (from the data the panel was drawn from at that choice, as saved: nothing is calculated, decoded or asked of
		// the box while looking back), under a coloured band. Nothing of it is a view of a battle: it is never in
		// `this.views`, so nothing of it reaches Showdown's own buttons.

		/** Open the look-back at a finished game: by its id (the home panel's last game), or the battle's room (after a game).
		 *  Not while a battle of your own is being played. */
		openLook({ game = null, room = null }) {
			if ([...this.views.values()].some((v) => v.mine)) return false;
			this.scrubEnd('gone');
			this.lb = { n: ++this.lbN, game, room: null, state: 'opening', since: Date.now(), at: -1, copy: null, steps: [], more: {}, pic: null, asked: null, drafts: {}, said: {}, noting: {}, focus: true };
			this.more.followed = false;
			this.on.look?.({ n: this.lb.n, game, room });
			this.draw();
			return true;
		}

		/** Close it (its own button; by itself when a battle starts): the panel is the battle's or the home panel again. */
		closeLook() {
			const lb = this.lb;
			if (!lb) return;
			this.scrubEnd('gone');
			this.lb = null;
			this.homeDrawn = null;
			if (lb.room) this.on.picture?.({ t: 'unwatch', room: lb.room });
			this.draw();
		}

		/**
		 * The core's answer (it may come twice: this browser's copy at once, then what the box adds): {n, game, copy, room:
		 * the battle room of this game on this page or null, last: it is the last game, canMark, canNote, why: why there
		 * is no copy, more: {ask, luck, turns, review} as far as the box sent them}.
		 */
		look(m) {
			const lb = this.lb;
			if (!lb || m.n !== lb.n) return;
			if (m.more && typeof m.more === 'object') {
				for (const k of ['luck', 'turns', 'review']) if (Object.hasOwn(m.more, k)) lb.more[k] = m.more[k];
				if (LB.ask(m.more.ask)) lb.more.ask = LB.ask(m.more.ask);
			}
			if (m.copy !== undefined && !lb.copy) {
				if (LB.sound(m.copy)) {
					Object.assign(lb, { copy: m.copy, game: m.game, steps: LB.steps(m.copy), state: 'open', room: m.room || null, isLast: !!m.last, canMark: !!m.canMark, canNote: !!m.canNote });
					if (lb.room) {
						// Showdown's own picture of this game: where it is now, and word of every move the person makes with its controls
						this.on.picture?.({ t: 'watch', room: lb.room });
						this.askPicture('where');
					}
				} else Object.assign(lb, { state: 'none', why: NO_LOOK[m.why] ? m.why : 'none' });
			}
			this.draw();
		}

		/** Go to a choice (-1: the first page). `move`: also put Showdown's picture at that choice's turn. */
		lookGo(i, move = true) {
			const lb = this.lb;
			if (!lb?.copy) return;
			const to = Math.max(-1, Math.min(lb.copy.steps.length - 1, i));
			if (to === lb.at) return;
			this.more.followed = false;
			lb.at = to;
			if (move && to >= 0 && lb.room) this.askPicture('goto', lb.copy.steps[to].turn);
			this.draw();
		}

		/**
		 * THE DOT ON THE WIN ESTIMATE'S LINE IS A SLIDER: a press anywhere in the line's whole height puts it at the nearest
		 * choice, and dragged it steps from choice to choice, the panel's text with it. Showdown's own picture is asked to
		 * follow only when the dot has rested (`REST_MS`), and when it is let go.
		 *
		 * Every step draws the panel's inside anew, the line with it, so the pointer is captured by the panel's own box,
		 * which stays: the drag goes on wherever the pointer is, also outside the window, and nothing of the page can be
		 * pressed by letting go over it. (`moving` and `dragging` belong to a drag of the PANEL: this one never sets them,
		 * and never touches the panel's place.)
		 */
		scrubStart(e) {
			const lb = this.lb;
			if (this.scrub || e.button > 0 || e.isPrimary === false || lb?.state !== 'open') return;
			const mine = (f) => (m) => m.pointerId === e.pointerId && f(m);
			const s = this.scrub = { lb, from: lb.at, to: lb.at, sent: null, frame: 0, rest: 0, height: lb.chart, off: [] };
			const hear = (target, type, f) => {
				target.addEventListener(type, f, true);
				s.off.push(() => target.removeEventListener(type, f, true));
			};
			// (a mouse whose button is up again without a word of it, let go while the browser was not listening, ends the drag)
			hear(globalThis, 'pointermove', mine((m) => (m.pointerType === 'mouse' && m.buttons === 0 ? this.scrubEnd('let go') : this.scrubTo(m.clientX))));
			hear(globalThis, 'pointerup', mine((m) => {
				this.scrubTo(m.clientX);
				this.scrubEnd('let go');
			}));
			// (a pointer taken away, by the system or by the browser for a gesture of its own: the dot stays where it is)
			hear(globalThis, 'pointercancel', mine(() => this.scrubEnd('let go')));
			hear(this.el, 'lostpointercapture', mine((m) => m.target === this.el && this.scrubEnd('let go')));
			try {
				this.el.setPointerCapture(e.pointerId);
				s.off.push(() => this.el.hasPointerCapture(e.pointerId) && this.el.releasePointerCapture(e.pointerId));
			} catch { /* no such pointer any more: the listeners above still end it */ }
			this.el.classList.toggle('scrub', true);
			this.el.focus?.({ preventScroll: true });         // (the arrow keys go on from here)
			this.scrubTo(e.clientX);
		}

		/** The pointer is at `x`: the choice nearest to it, drawn at most once a frame. */
		scrubTo(x) {
			const s = this.scrub;
			const r = this.el.querySelector('.line')?.getBoundingClientRect();
			if (!s || !r?.width) return;
			const to = LB.chart(r.width, r.height, s.lb.copy.steps.length).at(x - r.left);
			if (to === s.to) return;
			s.to = to;
			clearTimeout(s.rest);
			s.frame ||= requestAnimationFrame(() => {
				s.frame = 0;
				this.lookGo(s.to, false);
				// (counted from the drawing, not from the pointer: the picture never moves sooner after a step than this)
				clearTimeout(s.rest);
				s.rest = setTimeout(() => this.scrubPicture(s), REST_MS);
			});
		}

		/** Put Showdown's picture where the dot is, unless it was already asked to go there (or was never moved from there). */
		scrubPicture(s) {
			const at = this.lb.at;
			if (at < 0 || !s.lb.room || at === (s.sent ?? s.from)) return;
			s.sent = at;
			this.askPicture('goto', s.lb.copy.steps[at].turn);
			this.draw();
		}

		/** The drag is over. 'let go': the dot stays at its choice, and the picture goes there; 'back' (Escape): both go back
		 *  to where the drag began; 'gone': the look-back itself closes, and nothing is asked any more. */
		scrubEnd(how) {
			const s = this.scrub;
			if (!s) return;
			this.scrub = null;
			clearTimeout(s.rest);
			if (s.frame) cancelAnimationFrame(s.frame);
			for (const off of s.off) off();
			this.el.classList.toggle('scrub', false);
			if (how === 'gone') return;
			this.lookGo(how === 'back' ? s.from : s.to, false);
			this.scrubPicture(s);
			this.draw();                  // (the line has its own height again, where the drag had kept it)
		}

		/** Ask `picture.js` (through the page's own script) where the picture is, or to go to the start of a turn. */
		askPicture(t, turn = null) {
			const lb = this.lb;
			lb.asked = { n: ++this.lbN, t, at: Date.now() };
			lb.pic = null;
			this.on.picture?.({ t, n: lb.asked.n, room: lb.room, ...(t === 'goto' ? { turn } : {}) });
		}

		/** Its answer: where the picture is now. The panel says so, whatever it is. */
		pictureAt(m) {
			const lb = this.lb;
			if (!lb?.room || m.room !== lb.room || m.n !== lb.asked?.n) return;
			const asked = lb.asked.t;
			lb.asked = null;
			// (the room must hold THIS game: a battle with another number of turns is not it)
			if (asked === 'where' && m.ok && Number.isInteger(lb.copy.end?.turns) && m.last !== lb.copy.end.turns) {
				this.on.picture?.({ t: 'unwatch', room: lb.room });
				lb.room = null;
			} else {
				lb.pic = { ...m, by: asked === 'goto' ? 'goto' : 'moved' };
				// (what the picture is known to show: a later word that it "moved" is followed only when this has changed)
				lb.picKey = m.ok ? (asked === 'goto' ? `${m.turn}:true:false` : `${m.turn}:${!!m.atStart}:${!!m.atEnd}`) : null;
			}
			this.draw();
		}

		/** The person used Showdown's own replay controls: the panel follows, to the first choice of the turn the picture
		 *  shows (turn by turn while it plays). It never moves the picture in answer. */
		pictureMoved(m) {
			const lb = this.lb;
			if (!lb?.copy || !lb.room || m.room !== lb.room || lb.asked || m.moving) return;
			const key = m.ok ? `${m.turn}:${!!m.atStart}:${!!m.atEnd}` : null;
			const known = lb.picKey !== null && lb.picKey !== undefined;
			const changed = key !== lb.picKey;
			lb.picKey = key;
			if (!changed) return;
			lb.pic = { ...m, by: 'moved' };
			// (after a step the picture did not take, the first word only says where it is: the person's step is not undone;
			// and while the dot is in the hand, the hand says which choice it is)
			if (!this.scrub && m.ok && known && Number.isInteger(m.turn) && lb.copy.steps[lb.at]?.turn !== m.turn) {
				lb.at = LB.follow(lb.copy, m.turn);
				this.more.followed = false;
			}
			this.draw();
		}

		/** Whether a note was saved (`{n, ok, why}`), for the line under its field. */
		noted(m) {
			const lb = this.lb;
			const p = lb?.noting[m.n];
			if (!p) return;
			delete lb.noting[m.n];
			if (m.ok) {
				LB.fold(lb.copy, { k: 'note', ...p.event });
				delete lb.drafts[p.key];
				lb.said[p.key] = p.event.text ? 'Saved.' : 'Taken back.';
			} else lb.said[p.key] = m.why || 'It could not be saved.';
			this.draw();
		}

		/** Save what is typed in a note's field (Enter, or its button): a reason at a choice, or an answer to the box's question. */
		saveNote(key) {
			const lb = this.lb;
			const [why, id] = key.split(':');
			const s = lb?.copy?.steps.find((x) => String(x.rqid) === id);
			if (!s || !lb.canNote) return;
			const asked = why === 'answer' ? lb.more.ask : null;
			const stored = LB.noteOf(s, why, asked?.id);
			const typed = lb.drafts[key] ?? stored;
			const event = LB.noteEvent({ rqid: s.rqid, turn: s.turn, text: typed.trim() ? typed : '', why, asked });
			if (!event || event.text === stored) return;
			const n = ++this.lbN;
			lb.noting[n] = { key, event };
			lb.said[key] = 'Saving…';
			this.on.note?.({ n, game: lb.game, ...event });
			setTimeout(() => this.lb === lb && lb.noting[n] && this.noted({ n, ok: false, why: 'It could not be saved: the add-on did not answer.' }), 4000);
			this.draw();
		}

		/**
		 * THE LOOK-BACK'S KEYS, heard before anything else on the page: while the panel has focus, the left and right
		 * arrows step back and forward (Home: the first page; End: the last choice; with the slider itself focused the up and
		 * down arrows too, as on any slider), Enter in a field saves it, and no key pressed in the panel reaches Showdown (its
		 * own shortcuts, and its habit of putting what is typed into its chat). While the dot is dragged no key steps;
		 * Escape, wherever the focus is, puts the dot back where the drag began.
		 */
		keys(e) {
			if (this.scrub && e.key === 'Escape') {
				e.stopImmediatePropagation();
				e.preventDefault();
				if (e.type === 'keydown') this.scrubEnd('back');
				return;
			}
			if (!this.lb || !this.el || !e.composedPath?.().includes(this.el)) return;
			e.stopImmediatePropagation();
			if (e.type !== 'keydown') return;
			const on = e.composedPath()[0];
			if (on?.tagName === 'INPUT') {
				if (e.key === 'Enter' && on.dataset?.note) {
					e.preventDefault();
					this.saveNote(on.dataset.note);
				}
				return;
			}
			if (e.altKey || e.ctrlKey || e.metaKey || !this.lb.copy || this.scrub) return;
			const slider = on?.dataset?.slider !== undefined;
			const to = { ArrowLeft: this.lb.at - 1, ArrowRight: this.lb.at + 1, Home: -1, End: this.lb.copy.steps.length - 1, ...(slider ? { ArrowDown: this.lb.at - 1, ArrowUp: this.lb.at + 1 } : {}) }[e.key];
			if (to === undefined) return;
			e.preventDefault();
			this.lookGo(to);
		}

		/** The battle room the look-back stands beside: its own game's when that is on screen, else whichever battle is. */
		lookRoom() {
			const shown = this.shownRooms();
			return this.lb.room && shown.includes(this.lb.room) ? this.lb.room : shown[0] ?? null;
		}

		/** An answer the look-back waits for is overdue, and the panel has not said so yet. */
		lookOverdue() {
			const lb = this.lb;
			const late = (lb.state === 'opening' && Date.now() - lb.since > LOOK_WAIT_MS) || (!!lb.asked && Date.now() - lb.asked.at > PICTURE_WAIT_MS);
			return late && !lb.late;
		}

		/** Draw the look-back where the battle panel stands, by the same rule, as dense as its window needs. */
		drawLook() {
			const lb = this.lb;
			this.isHome = false;
			this.mount();
			this.watchRoom();
			lb.late = (lb.state === 'opening' && Date.now() - lb.since > LOOK_WAIT_MS) || (!!lb.asked && Date.now() - lb.asked.at > PICTURE_WAIT_MS);
			if (lb.state === 'opening' && lb.late) Object.assign(lb, { state: 'none', why: 'silent' });
			lb.layRoom = this.lookRoom();
			const lay = this.layout(lb.layRoom, { lookback: true });
			const was = this.el.dataset.lookback === '1' && this.el.dataset.step === String(lb.at) ? this.el.querySelector('.body') : null;
			const scroll = was?.scrollTop || 0;
			// (what is typed stays under the hand through a redraw: the field that had the focus has it again, the caret where it was)
			const held = this.shadow?.activeElement;
			const typing = held?.dataset?.note ? { key: held.dataset.note, from: held.selectionStart, to: held.selectionEnd } : null;
			const slid = held?.dataset?.slider !== undefined;
			const inside = !!held || lb.focus;
			lb.focus = false;
			const steps = ['roomy', 'normal', 'tight', 'tiny', 'bare'];
			const whole = lay.height ?? innerHeight - lay.top - 16;
			const line = !!lb.copy && LB.winLine(lb.copy).length > 1;
			for (let round = 0; round < 2; round++) {
				// how much room the decision has: the window, less the bar, the foot and the look-back's own head (`room`: without
				// the line). How compactly it is drawn at first is said with the line at its lowest, and in the few-line forms with
				// none: a taller line never makes the decision more compact
				const room = whole - 40 - 34 - (lb.headH ?? 78);
				const least = room - (lb.lineH ?? 53);
				const fits = lay.cols === 2 ? 'roomy' : least >= 900 ? 'roomy' : least >= 600 ? 'normal' : room >= 330 ? 'tight' : 'tiny';
				let done = false;
				for (let at = steps.indexOf(fits); !done; at++) {
					this.dense = steps[at];
					// (while the dot is dragged the line keeps the height it was taken at: it never changes under the hand)
					const heights = !line ? [0] : this.scrub ? [this.scrub.height] : LB.chartHeights(whole, { short: SHORT.includes(this.dense), first: lb.at < 0 });
					const takes = (height) => (height ? (lb.lineH ?? 53) - 36 + height : 0);
					// (painted at the lowest first: what the decision then leaves says which height there is room for)
					lb.chart = heights.at(-1);
					const spare = this.paintLook(room - takes(lb.chart), scroll, lay);
					done = spare >= 0 || at === steps.length - 1;
					const best = heights.find((x) => takes(x) - takes(lb.chart) <= spare);
					if (spare >= 0 && best > lb.chart) {
						lb.chart = best;
						this.paintLook(room - takes(best), scroll, lay);
					}
				}
				// (the head's own height without the line, and what the line takes at its lowest, its words included)
				const head = this.el.querySelector('.lbh')?.offsetHeight;
				if (!head) break;
				const taken = this.el.querySelector('.wl')?.offsetHeight ?? 0;
				const before = [lb.headH ?? 78, lb.lineH ?? 53];
				lb.headH = head - taken;
				if (taken) lb.lineH = taken - lb.chart + 36;
				if (Math.abs(lb.headH - before[0]) <= 2 && Math.abs((lb.lineH ?? 53) - before[1]) <= 2) break;
			}
			if (typing) {
				const field = [...this.el.querySelectorAll('input')].find((x) => x.dataset.note === typing.key);
				field?.focus({ preventScroll: true });
				field?.setSelectionRange?.(typing.from, typing.to);
			} else if (inside) ((slid && this.el.querySelector('.sl')) || this.el).focus?.({ preventScroll: true });
		}

		/** Paint the look-back at the density set; how many px the part that never scrolls leaves of its room (under 0: it scrolls). */
		paintLook(room, scroll, lay) {
			const lb = this.lb;
			this.pinned = [];
			this.two = lb.state === 'open' && this.twoFor({ lookback: true }, lay.cols);
			const width = lay.sized || lay.dragged || this.two ? lay.width : Math.min(lay.width, ONE);
			Object.assign(this.el.style, { left: `${lay.dragged || lay.anchor === 'left' ? lay.left : lay.left + lay.width - width}px`, top: `${lay.top}px`, right: 'auto', width: `${width - 2}px`,
				height: lay.height && !this.min ? `${lay.height}px` : '', maxHeight: lay.height && !this.min ? 'none' : `calc(100vh - ${lay.top + 12}px)`, display: '' });
			this.el.classList.toggle('sized', !!lay.height && !this.min);
			this.el.classList.toggle('min', this.min);
			this.el.classList.toggle('two', this.two);
			Object.assign(this.el.dataset, { cols: this.two ? 2 : 1, home: '', forced: '', room: lb.room || '', decision: '', lookback: '1', step: String(lb.at) });
			this.el.tabIndex = 0;
			const { now, body, foot } = this.lookParts();
			// (the look-back's head takes room the live panel has: in the shortest windows the decision's part is no taller than
			// what is left, and scrolls, so that nothing is pushed out of the panel)
			const most = Math.max(90, this.two ? room : room - { roomy: 140, normal: 140, tight: 50, tiny: 12, bare: 12 }[this.dense]);
			this.el.replaceChildren(
				...['l', 'r', 'b', 'bl', 'br'].map((edge) => h('div', { class: `rz ${edge}`, title: 'Drag to resize the panel. A double click on its title bar puts place and size back.', onpointerdown: (ev) => this.resize(ev, edge) })),
				h('div', { class: 'bar', title: 'Drag to move the panel; drag an edge or a lower corner to resize it. Double-click here to put place and size back beside the battle.', onpointerdown: (e) => this.drag(e), ondblclick: (e) => this.home(e) },
					h('b', {}, 'gen3ai', this.version && h('span', {}, ` ${this.version}`)), h('span', { class: 'turn' }, 'Looking back'),
					h('button', { 'aria-label': this.min ? 'Open the panel' : 'Shrink the panel', onclick: () => {
						this.minUser = !this.min;
						this.draw();
					} }, this.min ? '+' : '–')),
				this.lookHead(width),
				h('div', { class: 'cols' },
					now.length > 0 && h('div', { class: `now${this.dense === 'bare' ? ' bare' : ''}`, style: `max-height:${most}px` }, now),
					h('div', { class: 'body', style: this.two ? `max-height:${Math.max(90, room)}px` : null }, body)),
				h('div', { class: 'foot' }, h('span', { class: 'm' }, foot)));
			this.el.querySelector('.body').scrollTop = scroll;
			// (its own height, read from its last part: beside a taller reference the box itself is stretched)
			const pinned = this.el.querySelector('.now');
			const last = pinned?.lastElementChild;
			return last ? Math.floor(most - (last.getBoundingClientRect().bottom - pinned.getBoundingClientRect().top)) : Infinity;
		}

		/** The look-back's head, across the panel: the band, the way through the choices, the win estimate, the picture's line. */
		lookHead(width) {
			const lb = this.lb;
			const band = h('div', { class: 'band' }, h('span', {}, lb.state !== 'open' ? 'Looking back' : lb.isLast ? 'Looking back: your last game' : 'Looking back: an earlier game of yours'),
				h('button', { 'data-nav': 'close', title: 'Close the look-back', onclick: () => this.closeLook() }, 'Close'));
			if (lb.state !== 'open') return h('div', { class: 'lbh' }, band);
			const n = lb.copy.steps.length;
			const st = lb.steps[lb.at] || null;
			const next = LB.nextDisagreement(lb.copy, lb.at);
			const go = (label, to, nav, title) => h('button', { 'data-nav': nav, title, disabled: to < -1 || to >= n || to === lb.at, onclick: () => this.lookGo(to) }, label);
			const pic = LB.pictureLine({ st, room: lb.room, pic: lb.pic, late: lb.late });
			return h('div', { class: 'lbh' }, band,
				h('div', { class: 'nav' }, go('‹ Back', lb.at - 1, 'back', 'The choice before (the left arrow key)'),
					h('span', { class: 'at', 'data-at': lb.at }, st ? st.label : `Summary (${n} choice${n === 1 ? '' : 's'})`),
					go('Forward ›', lb.at + 1, 'forward', 'The next choice (the right arrow key)')),
				h('div', { class: 'nav' }, h('button', { class: 'fold', 'data-nav': 'summary', disabled: lb.at === -1, onclick: () => this.lookGo(-1) }, 'Summary'), h('span', { class: 'gap' }),
					next >= 0 ? h('button', { class: 'fold', 'data-nav': 'disagreement', title: 'The next choice of yours that was seen and was not our pick', onclick: () => this.lookGo(next) }, 'Next disagreement')
						: h('span', { class: 'dim', style: 'font-size:12px' }, 'no later disagreement')),
				// (in a short window the win estimate's line gives its room to the decision; the first page keeps it: `chartHeights`)
				lb.chart > 0 && this.winLine(width - 2 - 24, lb.chart),
				pic && h('div', { class: `picl ${pic.tone}`, 'data-picture': pic.tone }, pic.text));
		}

		/**
		 * The win estimate over the game, 0 to 100 %, `H2` px tall: a point for each choice that has one, the choice on screen
		 * marked. It is the look-back's slider (`scrubStart`): a click goes to the nearest choice, a drag steps through them.
		 */
		winLine(width, H2) {
			const lb = this.lb;
			const pts = LB.winLine(lb.copy);
			if (pts.length < 2) return null;
			const W = Math.max(120, Math.round(width));
			const n = lb.copy.steps.length;
			const { named, x0, x1, x, y } = LB.chart(W, H2, n);
			const here = pts.find((p) => p.i === lb.at);
			const f = (v) => v.toFixed(1);
			const across = (win, stroke, dash) => svg('line', { x1: x0, x2: x1, y1: f(y(win)), y2: f(y(win)), stroke, 'stroke-width': 1, 'stroke-dasharray': dash });
			const said = lb.at < 0 ? 'Summary, before the first choice' : `${lb.steps[lb.at].label}: ${here ? `we win ${LB.pct(here.win)}` : 'no win estimate'}`;
			return h('div', { class: 'wl' },
				h('div', { class: 'cap2' }, h('span', {}, 'We win (estimate), choice by choice'),
					h('b', {}, here ? `${LB.pct(here.win)} here` : lb.at < 0 ? `${LB.pct(pts[0].win)} → ${LB.pct(pts.at(-1).win)}` : 'no estimate here')),
				h('div', { class: 'sl', 'data-slider': '', role: 'slider', tabindex: 0, 'aria-label': 'The choices of this game, with the win estimate', 'aria-valuemin': 0, 'aria-valuemax': n, 'aria-valuenow': lb.at + 1, 'aria-valuetext': said,
					onpointerdown: (e) => this.scrubStart(e) },
				svg('svg', { class: 'line', width: W, height: H2, viewBox: `0 0 ${W} ${H2}`, 'aria-hidden': 'true' },
					named && [[1, '100'], [0.5, '50'], [0, '0']].map(([win, t]) => svg('text', { x: x0 - 6, y: f(y(win) + 3.4), 'text-anchor': 'end' }, t)),
					named && [across(1, '#262b33'), across(0, '#262b33')],
					across(0.5, '#3c4452', '3 3'),
					// (where the dot stands, through the whole height: also at a choice with no estimate, where there is no dot)
					lb.at >= 0 && svg('line', { 'data-at-choice': lb.at, x1: f(x(lb.at)), x2: f(x(lb.at)), y1: 1, y2: H2 - 1, stroke: '#5b6675', 'stroke-width': 1 }),
					svg('polyline', { points: pts.map((p) => `${f(x(p.i))},${f(y(p.win))}`).join(' '), fill: 'none', stroke: '#58c08a', 'stroke-width': 1.5, 'stroke-linejoin': 'round' }),
					pts.map((p) => svg('circle', { cx: f(x(p.i)), cy: f(y(p.win)), r: 2.2, fill: '#58c08a' })),
					here && svg('circle', { 'data-here': here.i, cx: f(x(here.i)), cy: f(y(here.win)), r: named ? 6 : 4.5, fill: '#fff', stroke: '#58c08a', 'stroke-width': 2 }),
					// (an unseen circle over each point: the words a mouse resting there reads)
					pts.map((p) => svg('circle', { class: 'hit', 'data-choice': p.i, cx: f(x(p.i)), cy: f(y(p.win)), r: Math.max(4, Math.min(9, (x1 - x0) / Math.max(1, n - 1) / 2)), fill: 'transparent' },
						svg('title', {}, `${lb.steps[p.i].label}: we win ${LB.pct(p.win)}`))))));
		}

		/** What the look-back shows: {now: the part that never scrolls, body: the reference, foot}. */
		lookParts() {
			const lb = this.lb;
			if (lb.state === 'opening') return { now: [], body: [h('div', { class: 'msg' }, 'Opening this game…')], foot: '' };
			if (lb.state === 'none') return { now: [], body: [h('div', { class: 'msg', 'data-nolook': lb.why }, NO_LOOK[lb.why])], foot: '' };
			const c = lb.copy;
			if (lb.at < 0) return { now: this.lookSummary(), body: [this.lookChoices()], foot: c.head ? `saved by add-on ${c.head.addon ?? '?'}${c.head.model?.name ? `; advice from ${c.head.model.name}` : ''}` : '' };
			const s = c.steps[lb.at];
			const v = LB.view(s);
			// THE PANEL AS IT WAS: today's drawing code over the data saved at that choice, and nothing else
			const decision = !v ? [h('div', { class: 'msg', 'data-noadvice': '1' }, LB.noAdvice(s).replace(/^./, (x) => x.toUpperCase()), '.')] : v.simple ? this.simple(v) : [this.ours(v), this.expected(v)];
			// (not the live panel's "last turn" line: it is about the choice BEFORE, which the step before shows, and above this
			// choice's own three lines it read as a second answer to the same question)
			const numbers = v && !v.simple ? this.numbers(v) : null;
			const reference = v && !v.simple ? [!v.forced && !v.hidden && numbers && this.switchIns(numbers, v.intent), this.team(v), this.sets(v),
				h('div', { class: 'note' }, 'As the panel showed it at this choice. Damage, KO chances and speed are arithmetic for the set shown; everything else was the model\'s belief, not fact.')] : [this.lookChoices()];
			// Two columns: the three lines stand under the decision, in its column. One column: the decision alone is the part
			// that never scrolls and stays complete, as beside a live battle, and the three lines head what scrolls below it.
			const three = this.lookThree(lb.at);
			return { now: this.two ? [...decision, three] : decision, body: this.two ? reference : [three, ...reference], foot: v?.model ? `${v.model.name}, ${v.backend === 'box' ? 'on the box' : 'in this browser'}, at this choice` : '' };
		}

		/**
		 * Under the decision, three plain lines from the saved game: what you chose against our pick, what they did against
		 * what was expected, and what followed. They state what happened; they do not say which choice was better. Then
		 * the box's report on this choice (only when the game's data carries one), your reason, and the box's question.
		 */
		lookThree(i) {
			const lb = this.lb;
			const s = lb.copy.steps[i];
			const mine = LB.chose(lb.copy, i);
			const theirs = LB.they(lb.copy, i);
			const lines = LB.followed(lb.copy, i);
			const open = this.more.followed ? lines.length : Math.min(lines.length, FOLLOWED[this.dense]);
			const pair = (x, cls) => [x[0], x[1] && [h('span', { class: 'dim' }, ' · '), h('span', { class: cls }, x[1])]];
			const rep = LB.stepReport(lb.more.turns, s.rqid);
			const ask = lb.more.ask?.rqid === s.rqid ? lb.more.ask : null;
			return h('div', { class: 'three' },
				// (said to be THIS choice's: the lines at the top of the panel as it was are about the turn before it)
				h('h3', {}, 'This choice', h('span', {}, 'from the saved game')),
				h('div', { 'data-line': 'chose', 'data-kind': mine.kind }, pair(mine.said, '')),
				h('div', { 'data-line': 'they' }, pair(theirs.said, theirs.hit === true ? 'hit' : theirs.hit === false ? 'miss' : '')),
				h('div', { 'data-line': 'followed' }, h('span', { class: 'k' }, lines.length ? 'What followed: ' : 'What followed: the battle\'s lines show nothing more before the next choice.'),
					lines.length > open || (this.more.followed && lines.length > FOLLOWED[this.dense]) ? this.fold('followed', this.more.followed ? 'show fewer' : open ? `show ${lines.length - open} more` : `show ${lines.length} lines`) : null),
				lines.slice(0, open).map((t) => h('div', { class: 'wf' }, t)),
				rep && this.lookReport(rep),
				LB.disagreed(s) && this.noteField(s, 'reason', null, 'Why? (optional)', 'Your reason for this choice, in your own words'),
				ask && [h('div', { class: 'q', 'data-ask': ask.id }, 'A question from the box about this choice: ', ask.text), this.noteField(s, 'answer', ask, 'Your answer (optional)', 'Your answer, in your own words')]);
		}

		/** One optional line of the owner's own words, saved as typed: a reason, or an answer. */
		noteField(s, why, asked, label, hint) {
			const lb = this.lb;
			const key = `${why}:${s.rqid}`;
			const stored = LB.noteOf(s, why, asked?.id);
			if (!lb.canNote) return h('div', { class: 'dim' }, stored ? `${label.replace(' (optional)', '')} ${stored}` : 'A note cannot be saved for this game from this browser (saving is off, or its record here is gone).');
			// (the field has the row: its label stands in it while it is empty, and before it, short, once it holds words)
			const value = lb.drafts[key] ?? stored;
			return [h('div', { class: 'why2' }, value && h('span', { class: 'k' }, label.replace(' (optional)', '')),
				h('input', { type: 'text', maxlength: LB.NOTE_MAX, value, placeholder: label, 'data-note': key, 'aria-label': hint, title: `${hint}. Saved as typed with this game, on your box; Enter saves, and an empty line takes it back.`,
					oninput: (e) => {
						lb.drafts[key] = e.target.value;
						lb.said[key] = null;
					} }),
				h('button', { 'data-save': key, onclick: () => this.saveNote(key) }, 'Save')),
			lb.said[key] && h('div', { class: /^(Saved|Taken back|Saving)/.test(lb.said[key]) ? 'dim' : 'miss', 'data-said': key }, lb.said[key])];
		}

		/** A report of the box's, as plain text (`lookback.js` `report`): drawn only when the game's data carries it. */
		lookReport(rep) {
			return h('div', { class: 'rep' }, rep.title && h('b', {}, rep.title), rep.lines.map((t) => h('div', {}, t)));
		}

		/** THE FIRST PAGE, before choice 1: how the game ended, the mark, how often you chose our pick, where the win estimate moved most. */
		lookSummary() {
			const lb = this.lb;
			const c = lb.copy;
			const m = LB.summary(c);
			const offer = !m.marked && lb.canMark ? H.offers(c.end) : null;
			const act = (label, set) => h('button', { class: 'fold', onclick: () => this.on.lastMark?.(lb.game, set) }, label);
			const to = (i, label) => h('button', { class: 'fold', 'data-choice': i, onclick: () => this.lookGo(i) }, label);
			const result = c.end ? H.ended(c.end).replace(/^./, (x) => x.toUpperCase()) : 'How this game ended was not saved';
			const luck = Object.hasOwn(lb.more, 'luck') ? LB.report(lb.more.luck) : null;
			const review = LB.review(lb.more.review);
			const ask = lb.more.ask;
			const at = ask ? c.steps.findIndex((s) => s.rqid === ask.rqid) : -1;
			const open = at >= 0 && !LB.noteOf(c.steps[at], 'answer', ask.id);
			return [h('section', { class: 'sm', 'data-summary': '1' }, h('h3', {}, 'This game', h('span', {}, `${m.turns} turn${m.turns === 1 ? '' : 's'}, ${m.choices} choice${m.choices === 1 ? '' : 's'}`)),
				h('div', { class: 'big', 'data-result': '1' }, result, '.'),
				m.marked ? h('div', { 'data-mark': 'on' }, 'Marked inconclusive: neither a win nor a loss. ', lb.canMark && act('Remove the mark', false))
					: offer ? h('div', { 'data-mark': 'offer' }, `${offer === 'forfeit' ? 'You forfeited it.' : 'You lost it on the timer.'} If you left for an outside reason, `, act('mark it inconclusive', true), '.') : null,
				lb.markNote && h('div', { class: 'miss' }, lb.markNote),
				LB.countsInWords(m).map((t) => h('div', { 'data-counts': '1' }, t)),
				at >= 0 && h('div', { class: 'q', 'data-waiting': ask.id }, open ? 'One question from the box is waiting: ' : 'You answered the box\'s question: ', to(at, lb.steps[at].label), '.')),
			m.moves.length > 0 && section('Where the win estimate moved most', 'from one choice to the next',
				m.moves.map((x) => h('div', { 'data-move': x.i }, to(x.i, `After ${lb.steps[x.i].label.replace(/^T/, 't')}`), `: ${LB.pct(x.from)} → ${LB.pct(x.to)}`))),
			luck && this.lookReport(luck),
			// (the box's review of the whole game: its own words, read on a click, as plain text)
			review && h('section', { class: 'rv', 'data-review': lb.reviewOpen ? 'open' : 'closed' },
				h('button', { class: 'fold', 'aria-expanded': lb.reviewOpen ? 'true' : 'false', onclick: () => {
					lb.reviewOpen = !lb.reviewOpen;
					this.draw();
				} }, lb.reviewOpen ? 'Hide the box\'s review of this game' : 'Read the box\'s review of this game'),
				lb.reviewOpen && review.map((t) => (t ? h('div', {}, t) : h('div', { class: 'gap' })))),
			h('div', { class: 'note' }, 'Forward, the right arrow key, or a drag along the line above steps through your choices, each with the panel as it was. Nothing here is live advice.')];
		}

		/** Every choice of the game in a line each: a click goes to it. */
		lookChoices() {
			const lb = this.lb;
			const m = LB.summary(lb.copy);
			return section('The choices', m.disagreements ? `${m.disagreements} not our pick` : 'none differed from our pick', lb.copy.steps.map((s, i) => {
				const said = LB.chose(lb.copy, i);
				return h('button', { class: `crow${i === lb.at ? ' on' : ''}`, 'data-choice': i, title: `${lb.steps[i].label}. ${said.said.filter(Boolean).join(': ')}`, onclick: () => this.lookGo(i) },
					h('span', { class: 'dim' }, `T${s.turn}`), h('span', { class: said.kind === 'differed' ? 'no' : 'dim' }, { agreed: '=', differed: '≠', read: '·', unseen: '·', noadvice: '–' }[said.kind]),
					h('span', { class: 'x' }, said.said[0].replace(/^You chose /, ''), said.kind === 'differed' && h('span', { class: 'dim' }, ` · ${said.said[1]}`)));
			}));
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

		/** Shown the first time the panel opens on the public site, and again only when its text has changed (`rules.js`
		 *  holds the text; the settings page shows it too). Once it is accepted nothing about the rules is drawn here. */
		rules() {
			const part = (x) => (typeof x === 'string' ? x : x.q ? h('span', { class: 'seen' }, `\u201c${x.q}\u201d`)
				: h('a', { href: x.href, target: '_blank', rel: 'noopener noreferrer' }, x.a));
			return h('div', { class: 'msg' }, h('div', { class: 'big' }, R.text.title), R.text.paragraphs.map((p) => h('p', {}, p.map(part))),
				h('button', { onclick: () => this.on.rulesSeen() }, R.button));
		}

		expected(v) {
			const title = 'What they will do this turn';
			if (v.forced) return section(title, null, h('div', { class: 'dim' }, 'You are replacing a Pokémon, so they have no move to choose now.'));
			if (v.hidden && v.lookback) return section(title, null, h('div', { class: 'dim' }, 'Hidden at this choice: Guess first was on, and you had not guessed.'));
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
			const tightNow = SHORT.includes(this.dense);
			const heldIn = N.held(v.held?.theirs, 'theirs', me?.species);
			const under = (r) => {
				if (!c) return null;
				if (r.kind === 'move' && me && hitsMe) {
					const m = hitsMe.moves.find((x) => sameMove(x.id, r.id));
					// (Protect, Detect, Endure used again: the chance it works, which halves with each success in a row)
					const again = r.chance !== undefined && h('div', { class: 'sub for', title: N.repeat(r.chance, true) }, h('span', { class: 'more' }, tightNow ? N.repeatBrief(r.chance) : N.repeat(r.chance, true)));
					return [m && this.line(m, `your ${me.species}`), again];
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
			// How often strong players use the Explosion it may have (`advice.js` `explodes`): once, under the first row that names
			// it, beside the network's own figure, which is not changed. (In the shortest window of all it gives way. The look-back leaves
			// it out: it helps with a choice that is open, and the win line needs the room.)
			let told = !v.usual || this.dense === 'bare' || v.lookback;
			const usual = (id, p) => {
				if (told || !v.usual.ids.includes(id)) return null;
				told = true;
				return h('div', { class: 'sub for', title: N.usualFull(v.usual) }, h('span', { class: 'more' }, tightNow ? N.usualBrief(v.usual) : N.usual(v.usual, p)));
			};
			return section(title, `${pct(1 - sw)} a move, ${pct(sw)} a switch`,
				rows.map((r, i) => [this.marked(bar(r.seen ? '' : 'guess', r.label, r.p, [r.kind.startsWith('other') ? null : r.seen ? null : tag('guess'), this.markTag(r, me?.species),
					// (the ladder table finds the move rare on the set shown: a mark beside the network's figure, which is unchanged)
					r.rare && h('span', { class: 'tag rare', title: N.rareFull(r.rare) }, N.rare(r.rare))], i === 0 && !r.mark), r), under(r), r.kind === 'move' && usual(r.id, r.p),
					// (against a person, a call this sure: how often such calls came true; the figure itself is not changed)
					// (in the shortest window of all it gives way, like every second line)
					r.people && this.dense !== 'bare' && h('div', { class: 'sub for', title: N.peopleFull(r.people) }, h('span', { class: 'more' }, N.people(r.people)))]),
				risks.slice(0, { roomy: 3, normal: 3, tight: 2, tiny: 1, bare: 1 }[this.dense]).map((m) => [bar(m.src === 'seen' ? '' : 'guess', m.name.replace(/^(Hidden Power) .*/, '$1'), chance(m) ?? 0, tag(chance(m) === undefined ? 'not expected, can KO' : 'can KO')),
					this.line(m, `your ${me.species}`), usual(m.id, chance(m) ?? 0)]),
				(rest > 0.005 || hidden > 0 || this.more.intent) && h('div', { class: 'dim' }, rest > 0.005 ? `everything else ${pct(rest)} ` : null,
					(hidden > 0 || this.more.intent) && this.fold('intent', hidden > 0 ? `show ${hidden} more` : 'show fewer')),
				heldIn && h('div', { class: 'spd st', title: heldIn }, tightNow ? N.heldBrief(v.held.theirs, 'theirs', me?.species) : heldIn),
				mine && h('div', { class: 'last' }, `You expect: ${mine}`));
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
			// The half that matters is the second one ("expected …"), and it must never be cut off. With room: the whole
			// sentence, on a second line when it needs one. In a short window: the same without the percentages and the turn
			// number (both a hover away), which fits one line; it may still wrap rather than lose its end.
			if (this.dense === 'bare') return null;            // (the shortest window of all: this turn's decision only)
			const tight = SHORT.includes(this.dense);
			const how = o?.inferred ? ' (read from the battle: the click was not seen)' : '';
			// Each percentage stands next to the action it belongs to: what they did, with what the network gave THAT; and what
			// it expected most, with what it gave that. ("expected: X (gave this N%)" was read as the chance of X.)
			const did = t && `They ${t.text} (${pct(t.modelP)})`;
			const theirs = t && [did, t.modelHit ? 'as expected' : `expected ${t.model}${t.modelTopP === null || t.modelTopP === undefined ? '' : ` (${pct(t.modelTopP)})`}`];
			// (a choice the server turned down, a switch out of a trap, is said as that: it was tried, and it did not happen)
			const chose = o?.refused ? `The server refused ${o.chose}` : `You chose ${o?.chose}`;
			const ours = o && (o.chose ? [chose, `${o.same ? 'our pick too' : `our pick: ${o.pick} (${pct(o.pickP)})`}${how}`] : [`Our pick: ${o.pick} (${pct(o.pickP)})`, 'your choice was not seen']);
			const theirsShort = t && [`They ${t.text}`, t.modelHit ? 'as expected' : `expected ${t.model}`];
			const oursShort = o && (o.chose ? [chose, `${o.same ? 'our pick too' : `our pick ${o.pick}`}${o.inferred ? ' (read from the battle)' : ''}`] : [`Our pick ${o.pick}`, 'your choice was not seen']);
			const row = (x, whole, cls) => x && h('div', { title: whole.join(': ') }, x[0], h('span', { class: 'dim' }, ' · '), h('span', { class: cls }, x[1]));
			const mark = t?.modelHit ? 'hit' : 'miss';
			// a very short window: one line (the other is one hover away)
			const lines = this.dense === 'tiny' ? [ours ? row(oursShort, ours, '') : row(theirsShort, theirs, mark)]
				: tight ? [row(theirsShort, theirs, mark), row(oursShort, ours, '')] : [row(theirs, theirs, mark), row(ours, ours, '')];
			return h('div', { class: 'lt', title: `Turn ${l.turn}. ${[theirs, ours].filter(Boolean).map((x) => x.join(': ')).join('. ')}.` },
				!tight && h('span', { class: 'dim', style: 'float:right;padding-left:8px' }, `turn ${l.turn}`), lines);
		}

		/** The tag on a row that probably or certainly cannot happen (`advice.js` put the mark there; nothing is worked out here). */
		markTag(r, holder) {
			return r.mark ? h('span', { class: 'tag no', title: N.mark(r.mark, holder, true) }, N.mark(r.mark, holder)) : null;
		}

		/** Such a row is drawn quieter: its percentage is the network's own, unchanged. */
		marked(row, r) {
			if (r.mark) row.className += ' off';
			// (an "if" is read whole or it reads as a fact: "locked out if Choice Band (96%)" has a line of its own when it needs one)
			if (r.mark?.kind === 'cannot' && r.mark.p < 1) row.querySelector('.n').className += ' whole';
			// (whose ability may hold it in, and how likely, is read whole beside any name)
			if (r.mark?.kind === 'trapped') row.querySelector('.n').className += ' whole long';
			return row;
		}

		/** The battle's damage numbers, when there are any this turn. */
		numbers(v) {
			return v.calc && !v.calc.error ? v.calc : null;
		}

		/** One move's numbers under its row: the damage, a KO, and what the number leans on. `lead` names the move when the row does not. */
		line(m, who, lead) {
			const top = N.headline(m, who);
			if (top.tone === 'status') return null;
			const tight = SHORT.includes(this.dense);
			// (what a move that does no damage does when it works is no news in a short window: only that it fails is)
			if (top.tone === 'effect' && tight && !top.over) return null;
			// the grey part is short, and on the figure's own line when it fits: the likeliest set's figure and the chance to
			// hit (with room, also an opponent's Hidden Power by its likeliest type). A crit, the likeliest set's own KO
			// chance and the notes are one hover away (`N.full`)
			const more = tight ? N.brief(m) : N.shorter(m);
			return h('div', { class: `sub ${top.tone}`, title: N.full(m, who) },
				lead && h('span', { class: 'dim' }, lead), h('b', {}, top.text), top.tone === 'dmg' && !tight && !m.sub && h('span', { class: 'dim' }, `to ${who}`),
				top.over && !tight && h('span', { class: 'dim' }, top.over),
				// (a short window gets the short form: "KO up to 69%"; the full words are a hover away)
				top.ko && h('span', { class: `ko${top.ko === 'KO' ? ' sure' : ''}`, title: top.ko }, tight ? top.ko.replace('KO: depends on their set, ', 'KO ') : top.ko),
				more.length > 0 && h('span', { class: 'more in' }, more.join(' · ')));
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
			const open = this.more.grid !== (this.two || this.dense === 'roomy');          // open by default only where there is room: a column of its own, or a tall window
			if (!open) return h('section', { class: 'ins' }, h('div', { class: 'cap' }, this.fold('grid', `${c.them.find((m) => m.active)?.species || 'Their'} moves into your switch-ins`)));
			return h('section', { class: 'ins' }, h('div', { class: 'cap', title: 'Percent of your Pokémon\'s full HP, without a crit. A switch-in takes Spikes first. Purple columns are moves they have not shown. Hover a number for the rest.' },
				this.fold('grid', `${c.them.find((m) => m.active)?.species || 'Their'} moves into your switch-ins`), ', % of full HP over the likely sets (', h('span', { class: 'hot' }, 'half or a 2HKO'), ', ', h('span', { class: 'ko' }, 'can KO'), ')'),
			h('div', { class: 'grid', style: `grid-template-columns: minmax(0, 1.25fr) repeat(${cols.length}, minmax(0, 1fr))` },
				h('div', { class: 'h' }), cols.map(({ m }) => h('div', { class: `h r${m.src === 'seen' ? '' : ' maybe'}`, title: `${m.name}${m.src === 'seen' ? '' : ' (not shown yet)'}` }, short(m.name))),
				rows.map((x) => [h('div', { class: 'h', title: x.spikes ? `takes ${x.spikes} HP from Spikes coming in` : '' }, who(x)), cols.map((col) => cell(x, col))])));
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
			// (what is shown of the moves it has not shown, and where it comes from, is decided in one place: `believed`)
			const guess = N.believed(m);
			const maybe = guess.guesses.map((x) => h('span', { class: 'maybe' }, `${x.name} ${pct(x.p)}`));
			const from = N.setSource(guess);
			const item = m.item.seen ? [h('span', { class: 'seen' }, m.item.name === 'No item' ? 'none left' : m.item.name + (m.item.used ? ' (used up)' : ''))]
				: join(m.item.guesses.filter((x) => x.p >= 0.05).map((x) => h('span', { class: 'maybe' }, `${x.name} ${pct(x.p)}`)));
			const likely = guess.guesses.filter((x) => x.p >= 0.5).slice(0, 4 - m.seen.length);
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
					h('dt', {}, 'Moves'), h('dd', {}, join([...seen, ...maybe]), !seen.length && !maybe.length && 'no guess above 10%',
						from && h('div', { class: 'dim src', title: N.setSourceFull(guess) }, from)),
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
			if (v.hidden) return section('Our pick', null, h('div', { class: 'dim' }, v.lookback ? 'Hidden at this choice: Guess first was on, and you had not guessed.' : 'Shown after your guess.'));
			const c = this.numbers(v);
			const foe = c?.them.find((m) => m.active && !m.fainted);
			const hit = c?.out.find((x) => x.active);
			const under = (r) => {
				if (!c) return null;
				if (r.kind === 'move' && foe && hit) {
					const m = hit.moves.find((x) => sameMove(x.id, r.id));
					if (!m) return null;
					// that their active Pokemon can lift the status the pick gives; what the pick is for when it does nothing to
					// their active Pokemon, or when a switch is expected; a protecting move's chance; and Endure against a KO figure
					const mt = r.swap && c.out.find((x) => x.to === r.swap.id)?.moves.find((x) => sameMove(x.id, r.id));
					const why = [r.cure && N.cure(r.cure), r.back && N.back(r.back), N.purpose(r, m, mt, foe.species), r.chance !== undefined && (tightNow ? N.repeatBrief(r.chance) : N.repeat(r.chance, false)), r.endure && N.endure(r.endure, foe.species)].filter(Boolean);
					// (the reason it does nothing is in the sentence: the bare "fails: …" line above it would say it twice)
					return [!(r.dead?.all && N.headline(m, foe.species).tone === 'none') && this.line(m, foe.species),
						why.length > 0 && h('div', { class: 'sub for', title: why.join('\n') }, h('span', { class: 'more' }, why.join(' · ')))];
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
			const tightNow = SHORT.includes(this.dense);
			const heldIn = N.held(v.held?.ours, 'ours', foe?.species);
			const most = Math.min(5, v.pick.length);
			// (replacing a fainted Pokemon every switch is listed; in the shortest window of all, the first two)
			const shown = this.more.pick ? most : v.forced ? (this.dense === 'bare' ? Math.min(most, 2) : most) : Math.min(most, ROWS[this.dense].pick);
			// what stands between a move and its target right now, or stops a Pokemon moving: said in words (`states.rs`)
			const me = c?.us.find((m) => m.active && !m.fainted);
			const state = (who, m) => m && [m.sub && `${who} Substitute up${m.sub[0] === m.sub[2] ? ', untouched' : ''} (${m.sub[0] === m.sub[1] ? m.sub[0] : `${m.sub[0]} to ${m.sub[1]}`} of ${m.sub[2]} HP)`,
				...(m.said || []).map((t) => `${who === 'their' ? 'They' : 'You'}: ${t}`)].filter(Boolean);
			const states = [...(state('their', foe) || []), ...(state('your', me) || [])];
			return section('Our pick', `we win ${pct(v.win)} (estimate)`,
				// (in the shortest window the speed keeps to one line; the whole of it is a hover away)
				sp && h('div', { class: 'spd', title: [sp.text, ...sp.detail].join('\n'), style: this.dense === 'tiny' ? 'white-space:nowrap;overflow:hidden;text-overflow:ellipsis' : null }, sp.short),
				states.length > 0 && this.dense !== 'bare' && h('div', { class: 'spd st', title: states.join('\n') }, states.join(' · ')),
				v.pick.slice(0, shown).map((r, i) => {
					const row = this.marked(bar('mine', r.label, r.p, this.markTag(r, foe?.species), i === 0 && !r.mark), r);
					row.dataset.token = r.token;         // which choice this row is (the test bench plays it by hand)
					return [row, under(r)];
				}),
				(most > shown || (this.more.pick && !v.forced && most > ROWS[this.dense].pick))
					&& h('div', {}, this.fold('pick', most > shown ? `show ${most - shown} more` : 'show fewer')),
				v.calc?.error && h('div', { class: 'dim' }, v.calc.error),
				heldIn && h('div', { class: 'spd st', title: heldIn }, tightNow ? N.heldBrief(v.held.ours, 'ours', foe?.species) : heldIn),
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
					h('span', { class: l.modelHit ? 'hit' : 'miss' }, l.modelHit ? `Model: ${l.model} (${pct(l.modelP)}).`
						: `Model: ${l.model}${l.modelTopP === null || l.modelTopP === undefined ? '' : ` (${pct(l.modelTopP)})`}; it gave what they did ${pct(l.modelP)}.`)),
				h('div', { class: 'last' }, `Over all ${t.turns} scored turns the model's first choice was right ${t.turns ? pct(t.model / t.turns) : '-'} of the time.`));
		}
	};
})();
