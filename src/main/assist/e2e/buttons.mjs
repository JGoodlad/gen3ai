// Our pick on Showdown's OWN buttons (`extension/buttons.js`): the file's own code in a real Chromium (no add-on, no
// server), over the battle controls exactly as each public client writes them (their markup, copied from the page; the
// sizes are the ones measured there).
//   node buttons.mjs --shots=DIR [--ext=DIR]
// For each client: the ring is on the button the REQUEST names for our first pick and nowhere else; the ranks are the
// top three at 1 % or more; a pick that may not work is dashed; nothing is drawn while a turn is read, before a guess,
// after a choice, after a refused choice, with the setting off, for another request than the page has open, or when
// one button is not what the request says; the ring follows the client's redraws; a click on a ringed button reaches
// the button, once; nothing of the client's markup is changed; and the layer lies below the client's popups.
// THE MARKS under the buttons ("sure", "unsure", "testing"), with `press.js` wired as `content.js` wires it: `marksOf`.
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
const pressCode = fs.readFileSync(path.join(EXT, 'press.js'), 'utf8');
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

const request = { rqid: 5, moves: MOVES.map((name, k) => ({ n: k + 1, name, id: name.toLowerCase().replace(/ /g, ''), disabled: false, token: `move ${name.toLowerCase().replace(/ /g, '')}` })),
	switches: TEAM.map((name, i) => ({ i, name, species: name, active: i === 0, token: i === 0 ? null : `switch ${name}` })) };
const row = (idx, name, p, x = {}) => (idx < 6 ? { idx, token: `switch ${name}`, label: `Switch to ${name}`, id: null, nick: name, kind: 'switch', p, ...x }
	: { idx, token: `move ${name.toLowerCase().replace(/ /g, '')}`, label: name, id: name.toLowerCase().replace(/ /g, ''), nick: null, kind: 'move', p, ...x });
/** A ready view: Earthquake first, then a switch to Celebi, then Rock Slide; Explosion under 1 %. */
const view = (x = {}) => ({ room: ROOM, status: 'ready', id: `${ROOM}#7`, hidden: false, chosen: null, turnedDown: false, onButtons: true, marks: false, mine: true, saving: { state: 'saving' }, controls: request,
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
			window.kept = { 'gen3ai-marks': 'off', ...k };          // (the marks have their own checks: `marksOf`)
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

/**
 * THE BATTLE AT THE PERSON'S OWN SCALE (`extension/split.js`), over each client's own markup of a battle room (the
 * picture, the controls, the log, its input box and its user list, laid out with the client's own numbers): at 0.8, 1.3
 * and the largest the room allows, the battle side is zoomed as one piece and the log starts at its edge; the room
 * between the buttons is judged at the client's sizes times the scale and goes in between turns; the ring is round the
 * button the request names; a real click at the button's centre and its corners reaches that button; a row that
 * breaks still takes the room out at once. The line between the battle and the log is dragged with the mouse and the
 * battle follows; a double click puts Showdown's own size back; a page that is not the client's own layout at its own
 * scale gets nothing, and no line.
 */
const splitCode = fs.readFileSync(path.join(EXT, 'split.js'), 'utf8');
const ROOMS = {
	older: (html) => `<div id="room-${ROOM}" class="ps-room ps-room-opaque"><div class="battle" style="transform: none;"><div class="innerbattle"></div></div><div class="foehint" style="transform: none;"></div>`
		+ `<div class="battle-log"><div class="battle-options"><button name="openBattleOptions">Battle Options</button></div><div class="inner message-log">Turn 1</div></div><div class="battle-log-add"><form class="chatbox"><textarea></textarea></form></div>`
		+ `<ul class="battle-userlist userlist userlist-minimized"><li>2 users</li></ul><div class="battle-controls" style="top: 370px;">${html}</div></div>`,
	newer: (html, width = 640) => `<div id="room-${ROOM}" class="ps-room ps-room-light"><div class="scrollable-battle-container" style="width: ${width}px;"><div><div class="battle"><div class="innerbattle"></div></div></div>`
		+ `<div class="battle-controls-container"><div class="battle-controls wide-controls" style="top: ${width * 370 / 640}px; width: ${width}px;">${html}</div></div></div>`
		+ `<div class="battle-log hasuserlist" style="left: ${width}px; top: 0px; bottom: 40px;"><div class="inner">Turn 1</div></div><div class="chat-log-add" style="left: ${width}px;"><form class="chatbox"><textarea></textarea></form></div>`
		+ `<div class="userlist userlist-hidden" style="left: ${width}px; top: 0px;"><button>2 users</button></div></div>`,
};
const ROOM_CSS = `<!doctype html><meta charset="utf-8"><style>
body { margin: 0; font: 9pt Verdana, sans-serif; background: #e8ecf2; }
.ps-room { position: absolute; left: -1px; top: 56px; width: 1181px; bottom: 0; }
.ps-room .battle { position: absolute; left: 0; top: 0; width: 640px; height: 360px; background: #9bc; }
.innerbattle { position: relative; width: 640px; height: 360px; }
.battle-controls { position: absolute; left: 0; top: 370px; width: 640px; }
.ps-room .battle-log { position: absolute; top: 0; left: 640px; right: 0; bottom: 40px; background: #fff; }
.ps-room .battle-log-add, .chat-log-add { position: absolute; bottom: 0; left: 640px; right: 0; height: 40px; }
.ps-room .battle-userlist, .userlist { position: absolute; top: 0; left: 641px; margin: 0; }
.scrollable-battle-container { position: absolute; top: 0; bottom: 0; left: 0; overflow: auto; overflow-x: hidden; }
.small-layout .battle-log, .small-layout .battle-log-add, .small-layout .battle-userlist { display: none; }
.whatdo { padding: 4px; height: 14px; }
button { font: inherit; box-sizing: border-box; }
.moveselect, .switchselect { margin: 0; height: 31px; font-size: 9pt; }
.movemenu, .switchmenu { padding-left: 4px; }
.movemenu button { float: left; width: 155px; height: 40px; margin: 4px 4px 0 0; position: relative; }
.switchmenu button { float: left; width: 102px; height: 30px; margin: 4px 4px 0 0; position: relative; overflow: hidden; white-space: pre; }
.movemenu::after, .switchmenu::after { content: ''; display: block; clear: both; }
.switchcontrols { clear: both; }
.movewarning { display: block; clear: both; }
</style>`;

async function scaledOf(client, check) {
	const open = async (kept, room = ROOMS[client](controls[client]())) => {
		const p = await browser.newPage({ viewport: { width: 1500, height: 1000 } });
		p.on('pageerror', (e) => errors.push(`${client} scaled: ${e}`));
		await p.setContent(ROOM_CSS + room);
		await p.addScriptTag({ content: splitCode });
		await p.addScriptTag({ content: code });
		await p.evaluate(({ r, k }) => {
			window.kept = { 'gen3ai-marks': 'off', ...k };
			const store = { getItem: (x) => window.kept[x] ?? null, setItem: (x, v) => { window.kept[x] = String(v); }, removeItem: (x) => { delete window.kept[x]; } };
			window.clicks = [];
			document.addEventListener('click', (e) => { const b = e.target.closest?.('button'); if (b) window.clicks.push(b.getAttribute('data-tooltip')); });
			window.sp = new Gen3Split({ store, onChange: () => window.b?.lay() });
			window.b = new Gen3Buttons({ store, scale: () => window.sp.scale });
			window.sp.start();
			window.b.start();
			window.b.sawIn(`>${r}\n|request|{"rqid":5}`);
		}, { r: ROOM, k: kept });
		await new Promise((r) => setTimeout(r, 450));
		return p;
	};
	const between = (p) => p.evaluate(() => {
		const c = document.querySelector('.battle-controls');
		window.held = c.innerHTML;
		c.innerHTML = '<div class="controls"><p><em>Waiting for opponent...</em></p></div>';
	});
	const again = (p) => p.evaluate(() => { document.querySelector('.battle-controls').innerHTML = window.held; });
	const look = async (p, v, ms = 300) => {
		if (v !== undefined) await p.evaluate((x) => window.b.show(x ? [x] : []), v);
		await new Promise((r) => setTimeout(r, ms));
		return p.evaluate(() => {
			const rect = (e) => { const b = e.getBoundingClientRect(); return { x: b.x, y: b.y, w: b.width, h: b.height }; };
			const q = (sel) => document.querySelector(sel);
			const row = (sel) => [...document.querySelectorAll(`${sel} button`)].map((b) => ({ tip: b.getAttribute('data-tooltip'), rect: rect(b) }));
			const line = document.getElementById('gen3ai-split')?.shadowRoot?.querySelector('.line');
			return { scale: window.sp.scale, sheet: q('style[data-gen3ai=split]')?.textContent || '', space: !!q('style[data-gen3ai=space]'), battle: rect(q('.battle')), controls: rect(q('.battle-controls')),
				log: rect(q('.battle-log')), add: rect(q('.battle-log-add, .chat-log-add')), users: rect(q('.battle-userlist, .userlist')), moves: row('.movemenu'), switches: row('.switchmenu'),
				line: line && getComputedStyle(line).display !== 'none' ? { ...rect(line), title: line.title } : null, kept: { ...window.kept },
				rings: [...(document.getElementById('gen3ai-buttons')?.shadowRoot?.querySelectorAll('.ring') || [])].map((e) => ({ token: e.dataset.token, rect: rect(e) })) };
		});
	};
	const near = (a, b, t = 1) => Math.abs(a - b) <= t;
	const gaps = (r) => r.slice(1).map((x, i) => +(x.rect.x - (r[i].rect.x + r[i].rect.w)).toFixed(1));
	const around = (x, tip, out) => {
		const b = [...x.moves, ...x.switches].find((q) => q.tip === tip)?.rect;
		return x.rings.length === 1 && !!b && near(x.rings[0].rect.x, b.x - out, 0.6) && near(x.rings[0].rect.w, b.w + 2 * out, 0.6) && near(x.rings[0].rect.y, b.y - out, 0.6);
	};
	// (the stand-in room is 1180 wide in a window 1000 high: the largest scale is (1180 - 300) / 640 = 1.37)
	for (const s of [0.8, 1.3, 1.37, 1.6]) {
		const want = Math.min(s, 1.37);
		const p = await open({ 'gen3ai-split-mid': String(s) });
		let x = await look(p, view());
		check(`scaled ${s}: the stylesheet is in from the load at ${want}, the battle side zoomed as one piece, the log at its edge`, x.scale === want && near(x.battle.w, 640 * want) && near(x.controls.w, 640 * want)
			&& near(x.controls.y - x.battle.y, 370 * want, 1.5) && near(x.log.x, x.battle.x + 640 * want, 1.5) && near(x.add.x, x.log.x, 1.5) && near(x.users.x, x.log.x, 2), { scale: x.scale, battle: x.battle, controls: x.controls, log: x.log, add: x.add, users: x.users });
		check(`scaled ${s}: the first turn, Showdown's own buttons at ${want}: the ring is inside the button's edge`, !x.space && x.moves.every((q) => near(q.rect.w, 155 * want, 0.6)) && around(x, 'move|Earthquake|0', 0), { space: x.space, w: x.moves.map((q) => q.rect.w), rings: x.rings });
		const plainLefts = [...x.moves, ...x.switches].map((q) => q.rect.x);
		// (compared within 0.6 px, never rounded: a left edge at 746.5 and one at 746.49 are the same edge)
		const sameLefts = (y) => [...y.moves, ...y.switches].every((q, i) => near(q.rect.x, plainLefts[i], 0.6));
		await between(p);
		x = await look(p);
		check(`scaled ${s}: between turns the room between the buttons goes in (judged at the client's sizes times ${want})`, x.space, x.kept);
		await again(p);
		x = await look(p, view());
		check(`scaled ${s}: 10 and 8 px times the scale between the buttons, every button keeps its left edge and its row, the ring is round the button`, JSON.stringify(gaps(x.moves)) === JSON.stringify([1, 2, 3].map(() => +(10 * want).toFixed(1)))
			&& gaps(x.switches).every((g) => near(g, 8 * want, 0.2)) && sameLefts(x)
			&& [x.moves, x.switches].every((r) => r.every((q) => near(q.rect.y, r[0].rect.y, 0.6))) && around(x, 'move|Earthquake|0', 3), { gaps: [gaps(x.moves), gaps(x.switches)], rings: x.rings });
		// a real click at the centre and at each corner of every button that can be pressed reaches that button
		const want2 = [];
		for (const q of [...x.moves, ...x.switches].filter((b) => b.tip !== 'switchpokemon|0')) {
			const r = q.rect;
			for (const [px, py] of [[r.x + r.w / 2, r.y + r.h / 2], [r.x + 3, r.y + 3], [r.x + r.w - 3, r.y + 3], [r.x + 3, r.y + r.h - 3], [r.x + r.w - 3, r.y + r.h - 3]]) {
				await p.mouse.click(px, py);
				want2.push(q.tip);
			}
		}
		const got = await p.evaluate(() => window.clicks.splice(0));
		check(`scaled ${s}: a real click at the centre and the corners of every button reaches that button`, JSON.stringify(got) === JSON.stringify(want2), { got: got.length, want: want2.length });
		// the line, between the battle side and the log
		check(`scaled ${s}: the line is offered at the battle's edge, clear of the buttons, and says what it does`, !!x.line && near(x.line.x + 2, x.log.x, 1.5) && x.line.x >= Math.max(...x.moves.map((q) => q.rect.x + q.rect.w))
			&& /drag to make the battle bigger or smaller beside its log\. Double-click: Showdown's own size\./.test(x.line.title), { line: x.line, log: x.log });
		if (s === 1.3) {
			await p.screenshot({ path: `${o.shots}/scaled_${client}_1.3.png`, clip: { x: 0, y: 40, width: 1200, height: 700 } });
			// a row that breaks takes the room out at once, at this scale too
			await p.evaluate(() => { document.querySelector('.battle-controls .movemenu button').style.setProperty('width', '170px', 'important'); });
			x = await look(p);
			check('scaled 1.3: a row that breaks takes the room out at once', !x.space, x.space);
			await p.evaluate(() => { document.querySelector('.battle-controls .movemenu button').style.width = ''; });
		}
		await p.close();
	}

	// ---- the line dragged with the mouse, a double click, the setting
	let p = await open({});
	let x = await look(p, view());
	check('drag: with nothing remembered, Showdown\'s own page: an empty stylesheet', x.scale === 1 && x.sheet === '' && near(x.battle.w, 640), x.scale);
	const y = x.line.y + 300;
	await p.mouse.move(x.line.x + 3, y);
	await p.mouse.down();
	await p.mouse.move(700, y, { steps: 3 });
	const mid = await p.evaluate(() => { const at = document.elementFromPoint(400, 600); return { host: at?.id, shield: !!document.getElementById('gen3ai-split').shadowRoot.querySelector('.shield') }; });
	await p.mouse.move(832, y, { steps: 4 });
	await p.mouse.up();
	x = await look(p);
	check('drag: during the drag a sheet of the add-on\'s own lies under the pointer', mid.shield && mid.host === 'gen3ai-split', mid);
	check('drag: let go at 832 px, the battle is 1.3 times its size and the log starts there', x.scale === 1.3 && near(x.battle.w, 832) && near(x.log.x, x.battle.x + 832, 1.5), { scale: x.scale, log: x.log });
	check('drag: remembered for this window\'s size class', x.kept['gen3ai-split-mid'] === '1.3', x.kept);
	check('drag: nothing beneath was clicked', (await p.evaluate(() => window.clicks.length)) === 0, null);
	await p.mouse.move(x.line.x + 3, y);
	await p.mouse.down();
	await p.mouse.move(1300, y, { steps: 4 });
	await p.mouse.up();
	x = await look(p);
	check('drag: never past the largest (the log keeps 300 px)', x.scale === 1.37 && x.log.w >= 300, { scale: x.scale, log: x.log.w });
	await p.mouse.move(x.line.x + 3, y);
	await p.mouse.down();
	await p.mouse.move(100, y, { steps: 4 });
	await p.mouse.up();
	x = await look(p);
	check('drag: never under 0.8', x.scale === 0.8, x.scale);
	await p.mouse.dblclick(x.line.x + 3, y);
	x = await look(p);
	check('drag: a double click on the line puts Showdown\'s own size back, and forgets the ratio', x.scale === 1 && x.sheet === '' && !('gen3ai-split-mid' in x.kept), { scale: x.scale, kept: x.kept });
	await p.evaluate(() => window.sp.setOn(false));
	await p.evaluate(() => { window.kept['gen3ai-split-mid'] = '1.3'; window.sp.look(true); });
	x = await look(p);
	check('setting off: nothing applied and no line', x.scale === 1 && x.sheet === '' && !x.line, { scale: x.scale, line: x.line });
	await p.evaluate(() => window.sp.setOn(true));
	x = await look(p);
	check('setting on again: the remembered ratio', x.scale === 1.3, x.scale);
	await p.close();

	// ---- pages that are not the client's own layout at its own scale: nothing, and no line
	const notOurs = client === 'older' ? [['the older client\'s small layout', ROOMS.older(controls.older()).replace('ps-room ps-room-opaque', 'ps-room ps-room-opaque small-layout')],
		['a battle of another size', ROOMS.older(controls.older()).replace('<div class="innerbattle">', '<div class="innerbattle" style="height: 300px">')]]
		: [['the newer client at its own scale below 1', ROOMS.newer(controls.newer(), 621)], ['a battle of another size', ROOMS.newer(controls.newer()).replace('<div class="innerbattle">', '<div class="innerbattle" style="height: 300px">')]];
	for (const [what, html] of notOurs) {
		p = await open({ 'gen3ai-split-mid': '1.3' }, html);
		x = await look(p, view());
		check(`nothing on ${what}: an empty stylesheet and no line`, x.scale === 1 && x.sheet === '' && !x.line, { scale: x.scale, line: x.line });
		await p.close();
	}
}

/**
 * THE MARKS under the client's own buttons, over each client's own markup of a battle room, at the client's own size and
 * at 1.3 (`split.js`), with `press.js` wired as `content.js` wires it. What must hold: the room for them is there from the
 * page's load, so the client's buttons stand where they stood before any advice; every mark keeps its distance to every
 * control and word of the client's, the trapped warning included; a real click plays the button above it once and saves
 * the mark; a script's click does nothing; a double click plays once; a click as the turn changes plays nothing; one
 * button element kept over many turns (the newer client's) is pressed again for each; where the room is not there the
 * marks stand in the strip and nothing shifts; a window too low has none; a game that is not being saved has none.
 */
async function marksOf(client, check, k) {
	const name = (s) => `marks ${k}: ${s}`;
	const open = async (kept, size = { width: 1500, height: 1000 }) => {
		const p = await browser.newPage({ viewport: size });
		p.on('pageerror', (e) => errors.push(`${client} marks: ${e}`));
		await p.setContent(ROOM_CSS + ROOMS[client](''));
		for (const content of [splitCode, code, pressCode]) await p.addScriptTag({ content });
		// the page's load: the add-on's stylesheets are in place before the client draws anything
		await p.evaluate(({ room, kept: x }) => {
			window.kept = { ...x };
			const store = { getItem: (q) => window.kept[q] ?? null, setItem: (q, v) => { window.kept[q] = String(v); }, removeItem: (q) => { delete window.kept[q]; } };
			Object.assign(window, { clicks: [], saved: [], said: [] });
			document.addEventListener('click', (e) => { const b = e.target.closest?.('button'); if (b) window.clicks.push(b.getAttribute('data-tooltip')); });
			document.documentElement.setAttribute('data-gen3ai-rq', `${room}=5`);              // (the page hook writes this)
			window.sp = new Gen3Split({ store, more: () => window.b.tall, onChange: () => window.b.lay() });
			const marks = new Gen3Press.ChoiceMarks({ current: (...a) => window.b.current(...a), save: (m) => window.saved.push(m), say: (r, w) => window.b.say(r, w) });
			window.b = new Gen3Buttons({ store, scale: () => window.sp.scale, onMark: (ev, m) => { window.last = marks.click(ev, m); } });
			window.sp.start();
			window.b.start();
			window.b.sawIn(`>${room}\n|request|{"rqid":5}`);
		}, { room: ROOM, kept: { ...(k === 1 ? {} : { 'gen3ai-split-mid': String(k), 'gen3ai-split-narrow': String(k) }), ...kept } });
		return p;
	};
	const set = (p, opts) => p.evaluate(({ html }) => { document.querySelector('.battle-controls').innerHTML = html; }, { html: controls[client](opts) });
	const wait = (p) => p.evaluate(() => { document.querySelector('.battle-controls').innerHTML = '<div class="controls"><p><em>Waiting for opponent...</em></p></div>'; });
	const look = async (p, v, ms = 260) => {
		if (v !== undefined) await p.evaluate((x) => { if (x) window.b.setMarks(x.marks); window.b.show(x ? [x] : []); }, v);
		await new Promise((r) => setTimeout(r, ms));
		return p.evaluate((room) => {
			const rect = (e) => { const b = e.getBoundingClientRect(); return { x: b.x, y: b.y, w: b.width, h: b.height }; };
			const root = document.getElementById('gen3ai-buttons')?.shadowRoot;
			const words = [];
			const walk = document.createTreeWalker(document.querySelector('.battle-controls'), NodeFilter.SHOW_TEXT);
			const range = document.createRange();
			for (let n = walk.nextNode(); n; n = walk.nextNode()) {
				if (!n.nodeValue.trim()) continue;
				range.selectNodeContents(n);
				for (const b of range.getClientRects()) words.push({ x: b.x, y: b.y, w: b.width, h: b.height });
			}
			const cut = (e) => { const g = document.createRange(); g.selectNodeContents(e); return g.getBoundingClientRect().width > e.clientWidth + 0.5; };
			return { words, scale: window.sp.scale, own: [...document.querySelectorAll('.battle-controls button')].map((b) => ({ tip: b.getAttribute('data-tooltip'), rect: rect(b) })),
				marks: [...(root?.querySelectorAll('.mark') || [])].map((e) => ({ mark: e.dataset.mark, kind: e.dataset.kind, slot: Number(e.dataset.slot), text: e.textContent, title: e.title, cut: cut(e), rect: rect(e) })),
				names: [...(root?.querySelectorAll('.name') || [])].map((e) => ({ text: e.textContent, rect: rect(e) })), ranks: [...(root?.querySelectorAll('.rank') || [])].map(rect), rings: [...(root?.querySelectorAll('.ring') || [])].map(rect),
				note: root?.querySelector('.said')?.textContent || null, way: window.b.marksShown(room), sheet: document.querySelector('style[data-gen3ai=space]')?.textContent || '', last: window.last, clicks: [...window.clicks], saved: [...window.saved], h: innerHeight };
		}, ROOM);
	};
	const hits = (a, b) => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
	const near = (m, c) => hits({ x: m.x, y: m.y - 5 * k + 0.6, w: m.w, h: m.h + 10 * k - 1.2 }, c);
	const clear = (x) => x.marks.every((m) => !x.own.some((q) => near(m.rect, q.rect)) && !x.words.some((q) => near(m.rect, q))) && x.ranks.every((r) => !x.marks.some((m) => hits(r, m.rect)))
		&& x.marks.every((m, i) => x.marks.every((n, j) => i >= j || !hits(m.rect, n.rect)));
	const places = (x) => JSON.stringify(x.own.map((q) => [q.tip, ...['x', 'y', 'w', 'h'].map((f) => Math.round(q.rect[f] * 2) / 2)]));
	const button = (x, m) => x.own.find((q) => q.tip === (m.kind === 'move' ? `move|${MOVES[m.slot - 1]}|0` : `switchpokemon|${m.slot}`)).rect;
	const inColumn = (x) => x.marks.every((m) => { const b = button(x, m); return m.rect.x >= b.x - 0.6 && m.rect.x + m.rect.w <= b.x + b.w + 0.6; });
	const room = (x) => /margin-bottom: 26px/.test(x.sheet);
	const SLOTS = JSON.stringify(['move1', 'move2', 'move3', 'move4', 'switch1', 'switch2', 'switch3', 'switch4', 'switch5']);
	const on = view({ marks: true });

	// ---- a page never seen: the first turn has them in the strip, and nothing of the client's moves; then they are under the buttons
	let p = await open({});
	await set(p);
	const plain = await look(p, null);
	let x = await look(p, on);
	check(name('on the first turn of a page never seen they stand in the strip, each in its button\'s column with its name, below everything of the client\'s, and nothing shifts'), x.way === 'strip' && !room(x) && places(x) === places(plain) && x.marks.length === 27 && inColumn(x) && clear(x)
		&& x.names.length === 9 && x.names.some((n) => n.text === 'Rock Slide') && x.names.some((n) => n.text === 'Celebi') && x.marks.every((m) => m.rect.y > Math.max(...x.own.map((q) => q.rect.y + q.rect.h), ...x.words.map((q) => q.y + q.h))), { way: x.way, n: x.marks.length, names: x.names.map((n) => n.text) });
	await p.screenshot({ path: `${o.shots}/marks_${client}_${k}_strip.png`, clip: { x: 0, y: 56 + 340 * k, width: 660 * k, height: 320 * k } });
	await wait(p);
	await look(p);
	await set(p);
	x = await look(p);
	check(name('and from the next turn they are under the buttons'), room(x) && x.way === 'under' && x.marks.length === 27 && !x.names.length, { way: x.way });
	await p.close();

	// ---- a page known from before: the room is there from the load
	p = await open({ 'gen3ai-page': SEEN });
	const loaded = await look(p, null);
	await set(p);
	const before = await look(p, null);
	const markup = () => p.evaluate((r) => document.getElementById(`room-${r}`).outerHTML, ROOM);
	const html = await markup();
	x = await look(p, on);
	check(name('the room is there from the page\'s load, before the client draws a button'), room(loaded) && x.scale === k, loaded.sheet);
	check(name('the client\'s buttons stand where they stood before any advice'), places(x) === places(before), [places(before), places(x)]);
	check(name('three under every button that can be pressed, none under the active Pokemon'), x.way === 'under' && x.marks.length === 27 && JSON.stringify([...new Set(x.marks.map((m) => `${m.kind}${m.slot}`))]) === SLOTS
		&& x.marks.filter((m) => m.kind === 'move' && m.slot === 2).map((m) => m.text).join() === 'sure,unsure,testing', { way: x.way, n: x.marks.length });
	check(name('each stands right under its own button, in its column'), inColumn(x) && x.marks.every((m) => { const b = button(x, m); return Math.abs(m.rect.y - (b.y + b.h + 5 * k)) < 0.7 && Math.abs(m.rect.h - 16 * k) < 0.7; }), x.marks.slice(0, 2));
	check(name('5 px (times the size) from every control and word of the client\'s, no two overlap, the ranks keep off them'), clear(x) && x.ranks.length === 3 && x.rings.length === 1, null);
	check(name('every word fits its mark'), x.marks.every((m) => !m.cut), x.marks.filter((m) => m.cut).slice(0, 3));
	check(name('a mark says what its click does'), x.marks.every((m) => /^gen3ai: plays .* \(presses Showdown's own button for it\) and saves that you /.test(m.title)), x.marks[0]);
	check(name('nothing of the client\'s markup is changed'), (await markup()) === html, null);
	// their words can be read at rest and under the pointer, on the client's light and its dark theme (4.5 to 1 or more), and
	// at rest they are close to the page: far from the ranks' black
	for (const theme of ['light', 'dark']) {
		await p.evaluate((d) => document.documentElement.classList.toggle('dark', d), theme === 'dark');
		await look(p);
		const paints = [];
		const paint = (what) => p.evaluate((w) => {
			const e = document.getElementById('gen3ai-buttons').shadowRoot.querySelector(`.mark[data-kind=move][data-slot="1"][data-mark=${w}]`);
			const lum = (c) => { const v = c.match(/[\d.]+/g).slice(0, 3).map((n) => (n / 255 <= 0.03928 ? n / 255 / 12.92 : ((n / 255 + 0.055) / 1.055) ** 2.4)); return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]; };
			const s = getComputedStyle(e);
			const [a, b] = [lum(s.color), lum(s.backgroundColor)];
			return { fill: s.backgroundColor, lum: b, ratio: +((Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05)).toFixed(2) };
		}, what);
		for (const w of ['sure', 'unsure', 'testing']) {
			await p.mouse.move(2, 2);
			const rest = await paint(w);
			const r = x.marks.find((m) => m.kind === 'move' && m.slot === 1 && m.mark === w).rect;
			await p.mouse.move(r.x + r.w / 2, r.y + r.h / 2);
			paints.push({ w, rest, over: await paint(w) });
		}
		await p.mouse.move(2, 2);
		check(name(`readable on the ${theme} theme at rest and under the pointer, quiet at rest, coloured under the pointer`), paints.every((q) => q.rest.ratio >= 4.5 && q.over.ratio >= 4.5 && (theme === 'light' ? q.rest.lum > 0.8 : q.rest.lum < 0.05)) && new Set(paints.map((q) => q.rest.fill)).size === 1 && new Set(paints.map((q) => q.over.fill)).size === 3, paints);
	}
	await p.evaluate(() => document.documentElement.classList.remove('dark'));
	await look(p);
	await p.screenshot({ path: `${o.shots}/marks_${client}_${k}.png`, clip: { x: 0, y: 56 + 340 * k, width: 660 * k, height: 290 * k } });

	// ---- clicks
	const at = (y, kind, slot, mark) => { const r = y.marks.find((m) => m.kind === kind && m.slot === slot && m.mark === mark).rect; return [r.x + r.w / 2, r.y + r.h / 2]; };
	const rest = () => new Promise((r) => setTimeout(r, 1100));
	await p.evaluate(() => document.getElementById('gen3ai-buttons').shadowRoot.querySelector('.mark[data-kind=move][data-slot="3"][data-mark=unsure]').click());
	x = await look(p, undefined, 50);
	check(name('a script\'s click plays nothing and saves nothing'), !x.clicks.length && !x.saved.length && x.last === 'not the person', [x.clicks, x.saved, x.last]);
	await p.mouse.click(...at(x, 'move', 3, 'unsure'));
	x = await look(p, undefined, 50);
	check(name('the person\'s click plays the button above it, once, and saves the mark'), JSON.stringify(x.clicks) === JSON.stringify(['move|Rock Slide|0']) && x.last === 'pressed'
		&& JSON.stringify(x.saved) === JSON.stringify([{ room: ROOM, id: `${ROOM}#7`, rqid: 5, token: 'move rockslide', mark: 'unsure' }]), [x.clicks, x.saved, x.last]);
	await p.mouse.dblclick(...at(x, 'switch', 3, 'sure'));
	x = await look(p, undefined, 50);
	check(name('a click on another mark right after plays nothing more'), x.clicks.length === 1 && x.saved.length === 1 && x.last === 'twice', [x.clicks, x.last]);
	await rest();
	await p.mouse.dblclick(...at(x, 'switch', 3, 'sure'));
	x = await look(p, undefined, 50);
	check(name('a double click plays once'), JSON.stringify(x.clicks) === JSON.stringify(['move|Rock Slide|0', 'switchpokemon|3']) && x.saved.length === 2 && x.saved[1].token === 'switch Celebi' && x.saved[1].mark === 'sure', [x.clicks, x.saved]);
	// the next turn on the SAME button elements (the newer client keeps them): a mark presses again
	const next = (n) => p.evaluate(({ r, q }) => { document.documentElement.setAttribute('data-gen3ai-rq', `${r}=${q}`); window.b.sawIn(`>${r}\n|request|{"rqid":${q}}`); }, { r: ROOM, q: n });
	await rest();
	await next(7);
	x = await look(p, { ...on, id: `${ROOM}#8`, controls: { ...request, rqid: 7 } });
	await p.mouse.click(...at(x, 'move', 3, 'testing'));
	x = await look(p, undefined, 50);
	check(name('on the next turn a mark presses the same button element again'), x.last === 'pressed' && x.clicks.length === 3 && x.clicks[2] === 'move|Rock Slide|0' && x.saved[2]?.rqid === 7, [x.last, x.clicks]);
	// the turn changes under the pointer: the hook has written the new request on the page, the mark is still the old one's
	await rest();
	const [mx, my] = at(x, 'move', 1, 'sure');
	await p.evaluate((r) => document.documentElement.setAttribute('data-gen3ai-rq', `${r}=9`), ROOM);
	await p.mouse.click(mx, my);
	x = await look(p, undefined, 50);
	check(name('a click as the turn changes plays nothing for the new turn, and says so'), x.clicks.length === 3 && x.saved.length === 3 && x.last === 'not this request' && /the turn or the buttons changed, so nothing was played/.test(x.note || ''), [x.clicks.length, x.last, x.note]);
	await next(5);
	x = await look(p, on);
	check(name('a button that has moved since its marks were drawn, or another request, is not the mark\'s'), await p.evaluate((r) => {
		const b = [...document.querySelectorAll('.movemenu button')][1].getBoundingClientRect();
		const q = (rqid, top) => window.b.current(r, rqid, 'move', 2, { left: b.left, top });
		return q(5, b.top) !== null && q(5, b.top + 28) === null && q(3, b.top) === null;
	}, ROOM), null);

	// ---- the client's trapped warning, a forced switch, a move that cannot be chosen
	await set(p, { warn: true });
	const warned = await look(p, null);
	x = await look(p, on);
	check(name('with the client\'s trapped warning they are still under the buttons, clear of its words, and nothing shifts'), x.way === 'under' && x.marks.length === 27 && places(x) === places(warned) && clear(x), { way: x.way });
	await p.screenshot({ path: `${o.shots}/marks_${client}_${k}_warning.png`, clip: { x: 0, y: 56 + 340 * k, width: 660 * k, height: 290 * k } });
	await set(p, { forced: true });
	x = await look(p, { ...on, controls: { ...request, moves: [] }, pick: [row(2, 'Tyranitar', 0.9)] });
	check(name('a forced switch: under the five that can come in'), x.way === 'under' && x.marks.length === 15 && clear(x), { way: x.way, n: x.marks.length });
	await set(p, { disabledMove: 2 });
	x = await look(p, { ...on, controls: { ...request, moves: request.moves.map((m) => (m.n === 2 ? { ...m, disabled: true, token: null } : m)) } });
	check(name('a move that cannot be chosen has none'), x.marks.length === 24 && !x.marks.some((m) => m.kind === 'move' && m.slot === 2), x.marks.length);
	await set(p);

	// ---- when there are none
	for (const [what, v] of [['while the turn is read', { ...on, status: 'reading' }], ['once a choice is made', { ...on, chosen: 'move earthquake' }], ['in a battle you only watch', { ...on, mine: false }],
		['when the game is not being saved', { ...on, saving: { state: 'notsaved' } }], ['when saving is off', { ...on, saving: null }], ['when saving failed', { ...on, saving: { state: 'failed' } }], ['for another request than the page has open', { ...on, controls: { ...request, rqid: 3 } }]]) {
		x = await look(p, v);
		check(name(`none ${what}, and the client's buttons stay where they are`), !x.marks.length && places(x) === places(before), x.marks.length);
	}

	// ---- the setting: never changed while a choice is open
	x = await look(p, view());
	check(name('switched off with a choice open: they go, and the client\'s buttons stay where they are'), !x.marks.length && room(x) && places(x) === places(before), x.marks.length);
	await wait(p);
	x = await look(p);
	check(name('between turns the room goes, and the room for the ring stays'), !room(x) && /149px/.test(x.sheet), x.sheet);
	await set(p);
	const off = await look(p, view());
	x = await look(p, on);
	check(name('switched on with a choice open: the strip until the turn is over, nothing shifts'), x.way === 'strip' && !room(x) && x.marks.length === 27 && places(x) === places(off) && clear(x), { way: x.way });
	await wait(p);
	await look(p);
	await set(p);
	x = await look(p);
	check(name('and from the next turn under the buttons again'), x.way === 'under' && room(x) && places(x) === places(before), { way: x.way });
	await p.close();

	// ---- windows low enough that the room does not fit: never put in, no marks, the client's buttons in view
	if (k !== 1) return;
	for (const height of [620, 660, 690, 700, 740]) {
		p = await open({ 'gen3ai-page': SEEN }, { width: 1100, height });
		const early = await look(p, null);
		await set(p);
		x = await look(p, on, 400);
		const fits = x.marks.length === 27 && x.way === 'under' && room(early) && x.marks.every((m) => m.rect.y + m.rect.h <= x.h);
		check(name(`a window ${height} high: ${height < 642 ? 'none, and the room is never put in' : 'under the buttons, all in view'}`), (height < 642 ? !x.marks.length && !room(early) && !room(x) : fits) && x.own.every((q) => q.rect.y + q.rect.h <= x.h), { n: x.marks.length, way: x.way, early: room(early), low: Math.max(...x.own.map((q) => q.rect.y + q.rect.h)) });
		await p.close();
	}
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
		window.kept = { 'gen3ai-page': seen, 'gen3ai-marks': 'off' };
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
	await scaledOf(client, check);
	for (const k of [1, 1.3]) await marksOf(client, check, k);
}
await browser.close();
console.log(JSON.stringify({ checks: results.length, failed: failed.length, pageErrors: errors }));
for (const f of failed) console.log('FAILED', JSON.stringify(f).slice(0, 1500));
process.exit(failed.length || errors.length ? 1 : 0);
