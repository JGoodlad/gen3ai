// Our pick on Showdown's OWN buttons (`extension/buttons.js`): the file's own code in a real Chromium (no add-on, no
// server), over the battle controls exactly as each public client writes them (their markup, copied from the page; the
// sizes are the ones measured there).
//   node buttons.mjs --shots=DIR [--ext=DIR]
// For each client: the ring is on the button the REQUEST names for our first pick and nowhere else; the ranks are the
// top three at 1 % or more; a pick that may not work is dashed; nothing is drawn while a turn is read, before a guess,
// after a choice, after a refused choice, with the setting off, for another request than the page has open, or when
// one button is not what the request says; the ring follows the client's redraws; a click on a ringed button reaches
// the button, once; nothing of the client's markup is changed; and the layer lies below the client's popups.
// Exit 1 with what failed.
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const o = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const require = createRequire(path.join(process.cwd(), 'x.js'));
const { chromium } = require('playwright');
const EXT = o.ext || process.env.ASSIST_EXT || path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../extension');
const code = fs.readFileSync(path.join(EXT, 'buttons.js'), 'utf8');
const ROOM = 'battle-gen3ou-1';
// (what `buttons.js` remembers a page by, once it has seen its buttons at the sizes its rule was made for)
const SEEN = '640:155/159:102/106';

const MOVES = ['Meteor Mash', 'Earthquake', 'Rock Slide', 'Explosion'];
const TEAM = ['Metagross', 'Swampert', 'Tyranitar', 'Celebi', 'Heracross', 'Salamence'];
const icon = '<span class="picon"></span>';
/** The controls as each client writes them, every form copied from the page itself, a move that cannot be chosen (a
 *  Choice lock) included (`disabledMove`: that move cannot be chosen; `forced`: a replacement). */
const WARN = 'You <strong>might</strong> be trapped, so you won\'t be able to cancel a switch!';
const controls = {
	older: ({ disabledMove = null, forced = false, warn = false } = {}) => `<div class="controls"><div class="whatdo">What will <strong>Metagross</strong> do? <small class="healthy">HP 348/348</small><button name="openTimer" class="button timerbutton"><i class="fa fa-hourglass-start"></i> Timer</button></div>${forced ? '' : `<div class="movecontrols"><div class="moveselect"><button name="selectMove">Attack</button></div><div class="movemenu">${
		MOVES.map((m, k) => (k + 1 === disabledMove ? `<button disabled="" class="movebutton has-tooltip" data-tooltip="move|${m}|0">${m}<br><small class="type">Steel <span class="effectiveness-icon"></span></small> <small class="pp">16/16</small>&nbsp;</button>`
			: `<button class="movebutton type-Steel has-tooltip" name="chooseMove" value="${k + 1}" data-move="${m}" data-target="normal" data-tooltip="move|${m}|0">${m}<br><small class="type">Steel <span class="effectiveness-icon"></span></small> <small class="pp">16/16</small>&nbsp;</button>`)).join(' ')
	} <div style="clear:left"></div></div></div>`}<div class="switchcontrols"><div class="switchselect"><button name="selectSwitch">Switch</button></div><div class="switchmenu">${
		TEAM.map((m, i) => (i === 0 ? `<button class="disabled has-tooltip" name="chooseDisabled" value="${m},active" data-tooltip="switchpokemon|0">${icon}${m}<span class="hpbar"><span style="width:92px"></span></span></button>`
			: `<button name="chooseSwitch" value="${i}" class="has-tooltip" data-tooltip="switchpokemon|${i}">${icon}${m}<span class="hpbar"><span style="width:92px"></span></span></button>`)).join(' ')
	} ${warn ? `<em class="movewarning">${WARN}</em>` : ''}</div></div></div>`,
	newer: ({ disabledMove = null, forced = false, warn = false } = {}) => `<button data-href="battletimer" class="button" role="timer" style="position: absolute; right: 10px; top: 0px;"><i class="fa fa-hourglass-start" aria-hidden="true"></i> Timer</button><div class="inline-controls"><div class="whatdo"><span>What will <strong>Metagross</strong> do?</span></div>${forced ? '' : `<div class="movecontrols"><h3 class="moveselect">Battle</h3><div class="movemenu">${
		MOVES.map((m, k) => `<button data-cmd="/move ${k + 1}" data-tooltip="move|${m}|0" class="movebutton has-tooltip type-Steel${k + 1 === disabledMove ? ' disabled' : ''}" aria-disabled="${k + 1 === disabledMove}">${m}<br><small class="type">Steel <span class="effectiveness-icon"></span></small> <small class="pp">16/16</small></button>`).join('')
	}<div class="megaevo-box"></div></div></div>`}<div class="switchcontrols"><h3 class="switchselect">Switch</h3><div class="switchmenu">${warn ? `<em class="movewarning"><span>${WARN}</span><br></em>` : ''}${
		TEAM.map((m, i) => `<button data-cmd="/switch ${i + 1}"${i === 0 ? ' class="disabled has-tooltip" aria-disabled="true"' : ' class="has-tooltip"'} data-tooltip="switchpokemon|${i}">${icon}${m}<span class="hpbar"><span style="width: 92px;"></span></span></button>`).join('')
	}</div></div></div>`,
};
const PAGE = `<!doctype html><meta charset="utf-8"><style>
body { margin: 0; font: 9pt Verdana, sans-serif; background: #e8ecf2; }
#room-${ROOM} { position: absolute; left: 0; top: 56px; width: 1069px; height: 700px; }
.battle { position: absolute; left: 0; top: 0; width: 640px; height: 361px; background: #9bc; }
.battle-controls { position: absolute; left: 0; top: 370px; width: 640px; }
.whatdo { padding: 4px; height: 14px; }
button { font: inherit; box-sizing: border-box; }
.moveselect, .switchselect { margin: 0; height: 31px; font-size: 9pt; }
.movemenu, .switchmenu { padding-left: 4px; }
.movemenu button { float: left; width: 155px; height: 40px; margin: 4px 4px 0 0; position: relative; }
.switchmenu button { float: left; width: 102px; height: 30px; margin: 4px 4px 0 0; position: relative; overflow: hidden; white-space: pre; }
.movemenu::after, .switchmenu::after { content: ''; display: block; clear: both; }
.switchcontrols { clear: both; }
.movewarning { display: block; clear: both; }
.ps-popup { position: absolute; z-index: 20; left: 100px; top: 480px; width: 300px; height: 120px; background: #fff; border: 1px solid #777; }
</style><div id="room-${ROOM}"><div class="battle"></div><div class="battle-controls"></div></div>`;

const request = { rqid: 5, moves: MOVES.map((name, k) => ({ n: k + 1, name, id: name.toLowerCase().replace(/ /g, ''), disabled: false })),
	switches: TEAM.map((name, i) => ({ i, name, species: name, active: i === 0 })) };
const row = (idx, name, p, x = {}) => (idx < 6 ? { idx, token: `switch ${name}`, label: `Switch to ${name}`, id: null, nick: name, kind: 'switch', p, ...x }
	: { idx, token: `move ${name.toLowerCase().replace(/ /g, '')}`, label: name, id: name.toLowerCase().replace(/ /g, ''), nick: null, kind: 'move', p, ...x });
/** A ready view: Earthquake first, then a switch to Celebi, then Rock Slide; Explosion under 1 %. */
const view = (x = {}) => ({ room: ROOM, status: 'ready', id: `${ROOM}#7`, hidden: false, chosen: null, turnedDown: false, onButtons: true, controls: request,
	pick: [row(7, 'Earthquake', 0.62), row(3, 'Celebi', 0.3), row(8, 'Rock Slide', 0.074), row(9, 'Explosion', 0.004)], ...x });

/**
 * ROOM FOR THE RING: the one stylesheet that sets Showdown's buttons apart. What must hold: it is only ever used on a
 * page whose buttons were first seen at the client's own sizes; it goes in and out only between turns; every button
 * keeps its left edge, its order and its row; the ring is round the button with it and inside the button's edge
 * without; a row that breaks takes it out at once; a short window gets no extra height.
 */
async function spaceOf(client, check) {
	const open = async (size, kept, extraCss = '') => {
		const p = await browser.newPage({ viewport: size });
		p.on('pageerror', (e) => errors.push(`${client} space: ${e}`));
		await p.setContent(PAGE + (extraCss ? `<style>${extraCss}</style>` : ''));
		await p.addScriptTag({ content: code });
		await p.evaluate(({ room, kept: k }) => {
			window.kept = { ...k };
			window.b = new Gen3Buttons({ store: { getItem: (x) => window.kept[x] ?? null, setItem: (x, v) => { window.kept[x] = v; } } });
			window.b.start();
			window.b.sawIn(`>${room}\n|request|{"rqid":5}`);
		}, { room: ROOM, kept });
		return p;
	};
	const set = (p, opts) => p.evaluate(({ html }) => { document.querySelector('.battle-controls').innerHTML = html; }, { html: controls[client](opts) });
	const wait = (p) => p.evaluate(() => { document.querySelector('.battle-controls').innerHTML = '<div class="controls"><p><em>Waiting for opponent...</em></p></div>'; });
	const look = async (p, v, ms = 260) => {
		if (v !== undefined) await p.evaluate((x) => { if (x) window.b.setRing(x.onButtons); window.b.show(x ? [x] : []); }, v);
		await new Promise((r) => setTimeout(r, ms));
		return p.evaluate(() => {
			const rect = (e) => { const b = e.getBoundingClientRect(); return { x: b.x, y: b.y, w: b.width, h: b.height }; };
			const root = document.getElementById('gen3ai-buttons')?.shadowRoot;
			const row = (sel) => [...document.querySelectorAll(`${sel} button`)].map((b) => ({ tip: b.getAttribute('data-tooltip'), rect: rect(b) }));
			return { space: !!document.querySelector('style[data-gen3ai=space]'), moves: row('.movemenu'), switches: row('.switchmenu'), own: [...row('.movemenu'), ...row('.switchmenu')],
				rings: [...(root?.querySelectorAll('.ring') || [])].map((e) => ({ token: e.dataset.token, rect: rect(e) })), ranks: [...(root?.querySelectorAll('.rank') || [])].map((e) => ({ ...rect(e), token: e.dataset.token })), kept: { ...window.kept }, h: innerHeight };
		});
	};
	const lefts = (x) => JSON.stringify([x.moves, x.switches].map((r) => r.map((q) => Math.round(q.rect.x))));
	const gaps = (r) => r.slice(1).map((q, i) => Math.round(q.rect.x - (r[i].rect.x + r[i].rect.w)));
	const oneRow = (r) => r.every((q) => Math.abs(q.rect.y - r[0].rect.y) < 0.6);
	const ringAt = (x, out) => x.rings.length === 1 && Math.abs(x.rings[0].rect.x - (x.moves[1].rect.x - out)) < 0.6 && Math.abs(x.rings[0].rect.w - (x.moves[1].rect.w + 2 * out)) < 0.6 && Math.abs(x.rings[0].rect.y - (x.moves[1].rect.y - out)) < 0.6;

	// ---- a page never seen before: looked at first, spaced from the next turn on
	let p = await open({ width: 1100, height: 760 }, {});
	let x = await look(p, null);
	check('space: nothing is in the page before its buttons have been seen', !x.space, x.space);
	await set(p);
	const plain = await look(p, view());
	check('space: on the first turn the client\'s buttons are its own (155 and 102 wide, 4 apart), and the ring is inside the button\'s edge', !plain.space && plain.moves.every((q) => q.rect.w === 155) && plain.switches.every((q) => q.rect.w === 102)
		&& gaps(plain.moves).every((g) => g === 4) && gaps(plain.switches).every((g) => g === 4) && ringAt(plain, 0), { gaps: gaps(plain.moves), ring: plain.rings });
	check('space: the page is remembered as seen', plain.kept['gen3ai-page'] === SEEN, plain.kept);
	await wait(p);
	x = await look(p);
	check('space: between turns the room is put in', x.space, x.space);
	await set(p);
	x = await look(p);
	check('space: 10 px between the move buttons and 8 between the switch buttons', JSON.stringify(gaps(x.moves)) === '[10,10,10]' && JSON.stringify(gaps(x.switches)) === '[8,8,8,8,8]', [gaps(x.moves), gaps(x.switches)]);
	check('space: every button keeps its left edge, its order and its row, inside the controls', lefts(x) === lefts(plain) && oneRow(x.moves) && oneRow(x.switches) && JSON.stringify(x.own.map((q) => q.tip)) === JSON.stringify(plain.own.map((q) => q.tip))
		&& x.own.every((q) => q.rect.x >= 0 && q.rect.x + q.rect.w <= 640), [lefts(plain), lefts(x)]);
	check('space: room above each row for a rank, in a tall window', Math.round(x.moves[0].rect.y - plain.moves[0].rect.y) === 14 && Math.round(x.switches[0].rect.y - plain.switches[0].rect.y) === 28, [x.moves[0].rect.y - plain.moves[0].rect.y, x.switches[0].rect.y - plain.switches[0].rect.y]);
	check('space: the ring is round the button, with air to its neighbours', ringAt(x, 3) && x.rings[0].rect.x + x.rings[0].rect.w < x.moves[2].rect.x - 3, x.rings);
	check('space: a rank is above its button and over no button', x.ranks.length === 3 && x.ranks.every((r) => !x.own.some((q) => r.x < q.rect.x + q.rect.w && r.x + r.w > q.rect.x && r.y < q.rect.y + q.rect.h && r.y + r.h > q.rect.y)), x.ranks);
	await p.screenshot({ path: `${o.shots}/space_${client}.png`, clip: { x: 0, y: 400, width: 660, height: 260 } });

	// ---- the setting: only between turns
	const spaced = lefts(x) + JSON.stringify(x.own.map((q) => [q.rect.y, q.rect.w]));
	x = await look(p, view({ onButtons: false }));
	check('space: switched off with a choice open, nothing moves', x.space && x.rings.length === 0 && lefts(x) + JSON.stringify(x.own.map((q) => [q.rect.y, q.rect.w])) === spaced, x.space);
	await wait(p);
	x = await look(p);
	check('space: and between turns the page is Showdown\'s own again', !x.space, x.space);
	await set(p);
	x = await look(p, view());
	check('space: switched on with a choice open, nothing moves either (the ring is inside the edge for this turn)', !x.space && ringAt(x, 0) && x.moves.every((q) => q.rect.w === 155), x.rings);
	await wait(p);
	await look(p);
	await set(p);
	x = await look(p);
	check('space: and it is back from the next turn', x.space && ringAt(x, 3), x.space);

	// ---- a row that breaks: taken out at once, until the window changes
	await p.evaluate(() => { document.querySelector('.battle-controls').style.width = '500px'; });
	x = await look(p);
	check('space: a controls box of another width takes it out at once, and the ring goes inside the edge', !x.space && ringAt(x, 0), { space: x.space, ring: x.rings });
	await wait(p);
	x = await look(p);
	check('space: and it stays out', !x.space, x.space);
	await p.close();

	// ---- a page known from before: in place from the load; a short window gets no extra height
	p = await open({ width: 1100, height: 600 }, { 'gen3ai-page': SEEN });
	x = await look(p, null);
	check('space: on a page seen before it is in place from the load', x.space, x.space);
	await set(p);
	x = await look(p, view());
	check('space: a short window gets the room sideways and no extra height, and every button is in view', x.space && JSON.stringify(gaps(x.moves)) === '[10,10,10]' && Math.round(x.moves[0].rect.y - plain.moves[0].rect.y) === 0 && x.own.every((q) => q.rect.y + q.rect.h <= x.h), x.moves[0]);
	// with no room above the row, a rank goes to the side of its button the client's trapped warning is not on
	await set(p, { warn: true });
	x = await look(p, view({ pick: [row(7, 'Earthquake', 0.62), row(2, 'Tyranitar', 0.3), row(8, 'Rock Slide', 0.074)] }));
	const ttar = x.switches[2].rect;
	const r2 = x.ranks.find((r) => r.token === 'switch Tyranitar');
	check('space: without room above, the switch\'s rank is on the side of its button the warning is not on', !!r2 && (client === 'newer' ? r2.y >= ttar.y + ttar.h : r2.y + r2.h <= ttar.y), r2);
	await p.close();

	// ---- a client that keeps its buttons in the page, hidden, while it waits: between turns all the same
	p = await open({ width: 1100, height: 760 }, {});
	await set(p);
	await look(p, view());
	await p.evaluate(() => { for (const e of document.querySelectorAll('.movecontrols, .switchcontrols')) e.style.display = 'none'; });
	x = await look(p);
	check('space: buttons kept in the page but hidden count as between turns', x.space, x.space);
	await p.close();
	// ---- the newer client while it waits for the other player: the team as a row of buttons that cannot be pressed (its
	// own markup, copied from the page). No choice is open, so this is between turns
	p = await open({ width: 1100, height: 760 }, {});
	await set(p);
	await look(p, view());
	await p.evaluate((team) => {
		document.querySelector('.battle-controls').innerHTML = `<div class="inline-controls"><div class="whatdo" style="padding-bottom: 0px;"><button data-cmd="/cancel" class="button">Cancel</button></div><div class="switchcontrols"><h3 class="switchselect">Team</h3><div class="switchmenu">${
			team.map((m, i) => `<button data-cmd="/switch ${i + 1}" class="disabled has-tooltip" aria-disabled="true" data-tooltip="switchpokemon|${i}"><span class="picon"></span>${m}<span class="hpbar"><span style="width: 92px;"></span></span></button>`).join('')}</div></div></div>`;
	}, TEAM);
	x = await look(p);
	check('space: a row of buttons none of which can be pressed (the team, while waiting) counts as between turns', x.space, x.space);
	await p.close();

	// ---- a page whose buttons are not the sizes the rule was made for: never
	p = await open({ width: 1100, height: 760 }, {}, '.movemenu button { width: 120px; }');
	await set(p);
	await look(p, view());
	await wait(p);
	x = await look(p);
	check('space: a page whose buttons are other sizes is never touched', !x.space && !x.kept['gen3ai-page'], x.kept);
	await set(p);
	x = await look(p);
	check('space: and its own sizes stand', !x.space && x.moves.every((q) => q.rect.w === 120), x.moves[0]);
	await p.close();
}

const browser = await chromium.launch({ channel: 'chromium', headless: true });
const failed = [];
const results = [];
const errors = [];
for (const client of ['older', 'newer']) {
	const p = await browser.newPage({ viewport: { width: 1100, height: 700 } });
	p.on('pageerror', (e) => errors.push(`${client}: ${e}`));
	await p.setContent(PAGE);
	await p.addScriptTag({ content: code });
	const set = (opts) => p.evaluate(({ html }) => { document.querySelector('.battle-controls').innerHTML = html; }, { html: controls[client](opts) });
	// (a page this browser has seen before: the room for the ring is in place from the load, before the client draws)
	await p.evaluate(({ room, seen }) => {
		window.clicks = [];
		document.addEventListener('click', (e) => { const b = e.target.closest?.('button'); if (b) window.clicks.push(b.getAttribute('data-tooltip')); });
		window.kept = { 'gen3ai-page': seen };
		window.b = new Gen3Buttons({ store: { getItem: (k) => window.kept[k] ?? null, setItem: (k, v) => { window.kept[k] = v; } } });
		window.b.start();
		window.b.sawIn(`>${room}\n|request|{"rqid":5,"active":[{}]}`);
	}, { room: ROOM, seen: SEEN });
	await set();
	/** What is drawn now, and where the client's buttons are. */
	const look = async (v, wait = 260) => {
		if (v !== undefined) await p.evaluate((x) => window.b.show(x ? [x] : []), v);
		await new Promise((r) => setTimeout(r, wait));
		return p.evaluate((room) => {
			const rect = (e) => { const b = e.getBoundingClientRect(); return { x: b.x, y: b.y, w: b.width, h: b.height }; };
			const root = document.getElementById('gen3ai-buttons')?.shadowRoot;
			const own = [...document.querySelectorAll('.battle-controls button')].map((b) => ({ tip: b.getAttribute('data-tooltip'), rect: rect(b) }));
			const words = [];
			const walk = document.createTreeWalker(document.querySelector('.battle-controls'), NodeFilter.SHOW_TEXT);
			const range = document.createRange();
			for (let n = walk.nextNode(); n; n = walk.nextNode()) {
				if (!n.nodeValue.trim()) continue;
				range.selectNodeContents(n);
				for (const b of range.getClientRects()) words.push({ x: b.x, y: b.y, w: b.width, h: b.height });
			}
			return { words, rings: [...(root?.querySelectorAll('.ring') || [])].map((e) => ({ token: e.dataset.token, dashed: e.classList.contains('dashed'), rect: rect(e), events: getComputedStyle(e).pointerEvents })),
				ranks: [...(root?.querySelectorAll('.rank') || [])].map((e) => ({ token: e.dataset.token, text: e.textContent, dashed: e.classList.contains('dashed'), through: e.classList.contains('through'), title: e.title, rect: rect(e) })),
				own, shown: window.b.shown(room), level: Number(getComputedStyle(document.getElementById('gen3ai-buttons') || document.body).zIndex) };
		}, ROOM);
	};
	const check = (name, ok, got) => {
		results.push({ client, name, ok: !!ok });
		if (!ok) failed.push({ client, name, got });
	};
	const around = (ring, tip, own, out = 3) => {
		const b = own.find((x) => x.tip === tip)?.rect;
		return !!b && Math.abs(ring.x - (b.x - out)) < 0.6 && Math.abs(ring.y - (b.y - out)) < 0.6 && Math.abs(ring.w - (b.w + 2 * out)) < 0.6 && Math.abs(ring.h - (b.h + 2 * out)) < 0.6;
	};
	const hits = (a, b) => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
	const markup = () => p.evaluate((r) => document.getElementById(`room-${r}`).outerHTML, ROOM);
	const before = await markup();

	// ---- the ring and the ranks
	let x = await look(view());
	check('one ring, on the button the request names for the first pick', x.rings.length === 1 && x.rings[0].token === 'move earthquake' && around(x.rings[0].rect, 'move|Earthquake|0', x.own) && !x.rings[0].dashed, x.rings);
	check('the ring takes no click', x.rings[0]?.events === 'none', x.rings);
	check('ranks for the top three at 1 % or more, with their shares', JSON.stringify(x.ranks.map((r) => [r.token, r.text])) === JSON.stringify([['move earthquake', '1(62%)'], ['switch Celebi', '2(30%)'], ['move rockslide', '3(7%)']]), x.ranks);
	check('each rank is above its own button, over no button and no words of the client\'s', x.ranks.every((r) => {
		const tip = r.token.startsWith('move ') ? `move|${MOVES.find((m) => m.toLowerCase().replace(/ /g, '') === r.token.slice(5))}|0` : `switchpokemon|${TEAM.indexOf(r.token.slice(7))}`;
		const b = x.own.find((q) => q.tip === tip).rect;
		return r.rect.y + r.rect.h <= b.y + 0.5 && r.rect.x + r.rect.w <= b.x + b.w + 0.5 && r.rect.x >= b.x - 0.5 && !x.own.some((q) => hits(r.rect, q.rect)) && !x.words.some((q) => hits(r.rect, q));
	}), x.ranks);
	check('a rank says it is a preference, not a chance of winning', x.ranks.every((r) => /A preference, not a chance of winning\./.test(r.title)), x.ranks.map((r) => r.title));
	check('what is drawn is said for the saved game', JSON.stringify(x.shown) === JSON.stringify({ pick: 'move earthquake', dashed: false, ranks: [['move earthquake', 1, false], ['switch Celebi', 2, false], ['move rockslide', 3, false]] }), x.shown);
	check('nothing of the client\'s markup is changed', (await markup()) === before, null);
	check('the layer lies below the client\'s popups', x.level < 20 && x.level > 0, x.level);
	await p.screenshot({ path: `${o.shots}/buttons_${client}.png`, clip: { x: 0, y: 400, width: 660, height: 230 } });

	// ---- a click on the ringed button reaches the button, once
	const eq = x.own.find((q) => q.tip === 'move|Earthquake|0').rect;
	await p.mouse.click(eq.x + eq.w / 2, eq.y + eq.h / 2);
	await p.mouse.click(eq.x + 1, eq.y + 1);                // its very corner, under the ring's line
	check('a click on the ringed button reaches the button', JSON.stringify(await p.evaluate(() => window.clicks)) === JSON.stringify(['move|Earthquake|0', 'move|Earthquake|0']), await p.evaluate(() => window.clicks));
	const rk = x.ranks[1].rect;
	await p.mouse.click(rk.x + rk.w / 2, rk.y + rk.h / 2);
	check('a click on a rank presses nothing', (await p.evaluate(() => window.clicks.length)) === 2, await p.evaluate(() => window.clicks));

	// ---- dashed: a pick that may not work
	x = await look(view({ pick: [row(3, 'Celebi', 0.5, { unsure: true, mark: { kind: 'trapped', verdict: 'likely', by: 'Magnet Pull', p: 0.99 } }), row(7, 'Earthquake', 0.4), row(6, 'Meteor Mash', 0.1, { unsure: true, dead: { all: true } })] }));
	check('a first pick that is probably trapped is ringed dashed, and its rank is dashed', x.rings.length === 1 && x.rings[0].dashed && around(x.rings[0].rect, 'switchpokemon|3', x.own) && x.ranks[0].dashed && !x.ranks[1].dashed && x.ranks[2].dashed
		&& /Dashed because it is probably trapped/.test(x.ranks[0].title) && x.shown.dashed === true, x);
	await p.screenshot({ path: `${o.shots}/buttons_${client}_dashed.png`, clip: { x: 0, y: 400, width: 660, height: 230 } });

	// ---- the client's "You might be trapped" line: above the switch row in the newer client, below it in the older one.
	// A rank never covers it. (Without the room above the row it goes to the other side of its button: `spaceOf`.)
	await set({ warn: true });
	x = await look(view({ pick: [row(7, 'Earthquake', 0.62), row(2, 'Tyranitar', 0.3), row(8, 'Rock Slide', 0.074)] }));
	const celebi = x.own.find((q) => q.tip === 'switchpokemon|2').rect;
	const r2 = x.ranks.find((r) => r.token === 'switch Tyranitar');
	check('a rank covers none of the client\'s words (the trapped warning)', x.ranks.length === 3 && x.ranks.every((r) => !x.words.some((q) => hits(r.rect, q)) && !x.own.some((q) => hits(r.rect, q.rect))), { ranks: x.ranks, words: x.words.slice(-3) });
	check('the switch\'s rank stands above its button, in the room the page has there', !!r2 && r2.rect.y + r2.rect.h <= celebi.y, r2);
	await p.screenshot({ path: `${o.shots}/buttons_${client}_warning.png`, clip: { x: 0, y: 400, width: 660, height: 230 } });
	await set();

	// ---- when nothing may be drawn
	for (const [name, v] of [['while the turn is read', view({ status: 'reading', pick: null })], ['before a guess in Guess first', view({ hidden: true, pick: null })], ['once a choice is made', view({ chosen: 'move earthquake' })],
		['after a choice the server refused', view({ turnedDown: true })], ['with the setting off', view({ onButtons: false })], ['with no advice', null],
		['for another request than the page has open', view({ controls: { ...request, rqid: 3 } })],
		['when a button names another move than the request', view({ controls: { ...request, moves: request.moves.map((m) => (m.n === 3 ? { ...m, name: 'Ice Beam' } : m)) } })],
		['when the request has a move more than the page', view({ controls: { ...request, moves: request.moves.slice(0, 3) } })],
		['when a Pokemon stands elsewhere than the request says', view({ controls: { ...request, switches: request.switches.map((m) => (m.i === 4 ? { ...m, name: 'Celebi', species: 'Celebi' } : m.i === 3 ? { ...m, name: 'Heracross', species: 'Heracross' } : m)) } })]]) {
		x = await look(v);
		check(`nothing is drawn ${name}`, x.rings.length === 0 && x.ranks.length === 0 && x.shown === false, x);
	}
	// the page hears of a new request: what was drawn for the one before goes at once, and comes with the advice for the new one
	x = await look(view());
	await p.evaluate((room) => window.b.sawIn(`>${room}\n|request|{"rqid":7}`), ROOM);
	x = await look(undefined, 0);
	check('a new request clears the buttons at once', x.rings.length === 0 && x.ranks.length === 0, x);
	x = await look(view({ id: `${ROOM}#8`, controls: { ...request, rqid: 7 } }));
	check('and the advice for it is drawn', x.rings.length === 1 && x.ranks.length === 3, x);
	await p.evaluate((room) => window.b.sawIn(`>${room}\n|request|{"rqid":5}`), ROOM);

	// ---- the client redraws, moves and removes its buttons
	await look(view());
	await set();
	x = await look();
	check('the ring is on the redrawn button', x.rings.length === 1 && around(x.rings[0].rect, 'move|Earthquake|0', x.own), x.rings);
	await p.evaluate(() => { document.querySelector('.battle-controls').style.top = '300px'; });
	x = await look();
	check('the ring follows the buttons when they move', x.rings.length === 1 && around(x.rings[0].rect, 'move|Earthquake|0', x.own), x.rings);
	await p.evaluate(() => { document.querySelector('.battle-controls').style.top = ''; document.querySelector('.battle-controls').innerHTML = '<div class="controls"><p><em>Waiting for opponent...</em> <button name="undoChoice">Cancel</button></p></div>'; });
	x = await look();
	check('nothing is drawn when the buttons are gone', x.rings.length === 0 && x.ranks.length === 0 && x.shown === false, x);

	// ---- a move that cannot be chosen, and a forced switch
	await set({ disabledMove: 2 });
	x = await look(view({ controls: { ...request, moves: request.moves.map((m) => (m.n === 2 ? { ...m, disabled: true } : m)) } }));
	check('a pick whose button cannot be pressed gets nothing; the others keep their ranks', x.rings.length === 0 && JSON.stringify(x.ranks.map((r) => r.token)) === JSON.stringify(['switch Celebi', 'move rockslide']) && x.shown.pick === null, x);
	await set({ forced: true });
	x = await look(view({ controls: { ...request, moves: [] }, pick: [row(2, 'Tyranitar', 0.9), row(5, 'Salamence', 0.1)] }));
	check('a forced switch: the ring is on the Pokemon the request names', x.rings.length === 1 && around(x.rings[0].rect, 'switchpokemon|2', x.own) && x.ranks.length === 2, x);
	await p.screenshot({ path: `${o.shots}/buttons_${client}_forced.png`, clip: { x: 0, y: 400, width: 660, height: 230 } });
	await p.close();
	await spaceOf(client, check);
}
await browser.close();
console.log(JSON.stringify({ checks: results.length, failed: failed.length, pageErrors: errors }));
for (const f of failed) console.log('FAILED', JSON.stringify(f).slice(0, 1500));
process.exit(failed.length || errors.length ? 1 : 0);
