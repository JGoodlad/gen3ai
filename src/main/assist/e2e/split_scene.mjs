// SCENE split (`bench.mjs --scene=split [--client=newer]`): your own ratio between the battle and its log
// (`extension/split.js`), in the add-on AS PACKED, beside a real battle on our own server, in the owner's window
// (2560 x 1392, the Lobby open beside the battle). Everything a person does here is a real mouse action:
//   - the line between the battle and the log is dragged to 1.3, to the largest the room allows and to 0.8; during each
//     drag a sheet of the add-on's own is under the pointer and nothing is sent; the battle and the log's edge follow,
//     and the ratio is remembered for the window's size class;
//   - at each of those scales a real click at the centre and the four corners of every move and switch button sends
//     THAT button's choice (each held back from the server and taken back with the client's own Cancel, clicked too),
//     and then a turn is played with a real click on the panel's first pick;
//   - at every decision played, the standing checks of the other scenes at a scale that is not 1: the ring on the
//     panel's first pick and the ranks on its first picks (`outlineProblems`), the room between the buttons in, and the
//     panel off the battle and its controls;
//   - the client's own move tooltip and its forfeit popup (from the tab's X) in place at 1.3;
//   - a double click on the line puts Showdown's own size back; after a reload the remembered ratio is there again from
//     the page's load; the setting on the settings page turns all of it off at once, and on again.
// Screenshots: the owner's window at 1.3 and at the largest, mid-drag, after the reload.
import { battleRooms, challenge, onButtons, outlineProblems, sleep, startBot, until } from './lib.mjs';

export async function splitScene({ b, p, o, cfg, teams, tag, version, look, say }) {
	const steps = {};
	const problems = [];
	const want = (name, ok, got) => {
		if (!ok) problems.push(`${name}: ${JSON.stringify(got)?.slice(0, 400)}`);
		return !!ok;
	};
	const W = 2560;
	const H = 1392;
	await p.setViewportSize({ width: W, height: H });
	const bot = await startBot({ port: o.port, name: `sbot${tag}`, games: 1, seed: 3 });
	const before = await battleRooms(p);
	await challenge(p, { opponent: `sbot${tag}`, team: teams[3] });
	const room = await until(async () => (await battleRooms(p)).find((r) => !before.includes(r)), 60000, 'a battle to start');
	await p.evaluate((r) => (window.app || window.PS).focusRoom(r), room);

	/** The battle side, the log, the line and the stylesheet as the page has them now. */
	const geo = () => p.evaluate((r) => {
		const rm = document.getElementById(`room-${r}`);
		const box = (e) => { if (!e) return null; const q = e.getBoundingClientRect(); return { x: q.x, y: q.y, w: q.width, h: q.height, r: q.right, b: q.bottom }; };
		const line = document.getElementById('gen3ai-split')?.shadowRoot?.querySelector('.line');
		const sheet = document.querySelector('style[data-gen3ai=split]')?.textContent ?? null;
		return { room: box(rm), battle: box(rm?.querySelector('.battle')), controls: box(rm?.querySelector('.battle-controls')), log: box(rm?.querySelector(':scope > .battle-log')),
			line: line && getComputedStyle(line).display !== 'none' ? { ...box(line), title: line.title } : null, sheet, zoom: Number(/zoom: ([\d.]+)/.exec(sheet || '')?.[1] || 1),
			kept: Object.fromEntries(Object.keys(localStorage).filter((k) => k.startsWith('gen3ai-split')).map((k) => [k, localStorage.getItem(k)])), win: [innerWidth, innerHeight], marks: localStorage.getItem('gen3ai-marks') !== 'off' };
	}, room);
	/** The scale the room allows, worked out here from the page's own boxes (the log at least 300 px, the battle side in the
	 *  window: 570 px at Showdown's own size, and with the marks on the two gaps of 26 px that hold them). */
	const largest = (g) => Math.floor(Math.min((g.room.r - g.battle.x - 300) / 640, (g.win[1] - g.battle.y) / (570 + (g.marks ? 52 : 0))) * 100 + 1e-9) / 100;
	const near = (a, c, t = 1.6) => Math.abs(a - c) <= t;
	const sized = (g, s) => near(g.battle.w, 640 * s) && near(g.controls.w, 640 * s) && near(g.log.x, g.battle.x + 640 * s, 2) && near(g.log.r, g.room.r, 2);
	const caught = async () => {
		await until(async () => {
			const v = await look(p);
			return v && v.room === room && v.id && v.rows > 0 && !/You have chosen/.test(v.text);
		}, 120000, 'advice', 150);
		await until(() => p.evaluate((r) => {
			(window.app || window.PS).rooms[r].battle?.seekTurn?.(Infinity);
			return [...document.querySelectorAll(`#room-${r} .movemenu button, #room-${r} .switchmenu button`)].some((x) => x.getClientRects().length && !x.disabled && !/\bdisabled\b/.test(x.className));
		}, room), 30000, 'the client\'s buttons', 100);
		await sleep(400);
	};
	/** The pointer rested on the log, so that no tooltip of the client's stands in a screenshot. */
	const away = async () => {
		const g0 = await geo();
		await p.mouse.move(g0.log.x + g0.log.w / 2, g0.log.y + g0.log.h - 60);
		await sleep(300);
	};
	const ended = () => p.evaluate((r) => { const R = (window.app || window.PS).rooms[r]; return !R || !!(R.battle?.ended || R.battleEnded); }, room);

	/** The line dragged with the mouse to `x`; what was under the pointer midway, and whether anything was sent meanwhile. */
	async function drag(x, label) {
		const g = await geo();
		if (!g.line) return { offered: false };
		const y = g.line.y + Math.min(400, g.line.h / 2);
		const sent = p.sent.length;
		await p.mouse.move(g.line.x + 3, y);
		await p.mouse.down();
		await p.mouse.move((g.line.x + 3 + x) / 2, y, { steps: 4 });
		const under = await p.evaluate(([a, c]) => document.elementFromPoint(a, c)?.id || document.elementFromPoint(a, c)?.className || null, [(g.line.x + 3 + x) / 2, y]);
		const shot = `${o.shots}/split_${p.client}_dragging_${label}.png`;
		await p.screenshot({ path: shot });
		await p.mouse.move(x, y, { steps: 4 });
		await p.mouse.up();
		await sleep(400);
		return { offered: true, under, sentDuring: p.sent.length - sent };
	}

	/** Real clicks at the centre and the four corners of every move and switch button that can be pressed: each must send
	 *  that button's own choice (held back), and is taken back with the client's own Cancel. */
	async function clickAll() {
		const res = { clicks: 0, right: 0, wrong: [] };
		const buttons = () => p.evaluate((r) => [...document.querySelectorAll(`#room-${r} .battle-controls .movemenu button, #room-${r} .battle-controls .switchmenu button`)].filter((x) => x.getClientRects().length).map((x, k) => {
			const cmd = /^\/(move|switch) (\d+)$/.exec(x.getAttribute('data-cmd') || '');
			const isMove = !!x.closest('.movemenu');
			const v = x.getAttribute('value');
			const slot = cmd ? Number(cmd[2]) : /^\d+$/.test(v || '') && ['chooseMove', 'chooseSwitch'].includes(x.name) ? Number(v) + (isMove ? 0 : 1) : null;
			const off = x.disabled || /\bdisabled\b/.test(x.className) || x.getAttribute('aria-disabled') === 'true';
			const q = x.getBoundingClientRect();
			return { k, want: off || slot === null ? null : `${isMove ? 'move' : 'switch'} ${slot}`, rect: { x: q.x, y: q.y, w: q.width, h: q.height } };
		}), room);
		p.hold = true;
		try {
			for (const btn of (await buttons()).filter((x) => x.want)) {
				for (let s = 0; s < 5; s++) {
					const r = (await buttons())[btn.k]?.rect;
					if (!r) break;
					const [x, y] = [[r.x + r.w / 2, r.y + r.h / 2], [r.x + 4, r.y + 4], [r.x + r.w - 4, r.y + 4], [r.x + 4, r.y + r.h - 4], [r.x + r.w - 4, r.y + r.h - 4]][s];
					const was = p.held.length;
					await p.mouse.click(x, y);
					res.clicks++;
					const got = await until(() => p.held.slice(was).find((f) => /\|\/choose /.test(f)), 3000, 'a choice').catch(() => null);
					const said = got && /\|\/choose (move|switch) (\d+)/.exec(got);
					if (said && `${said[1]} ${said[2]}` === btn.want) res.right++;
					else res.wrong.push(`${btn.want} #${s}: ${got ? got.slice(-40) : 'nothing sent'}`);
					if (!got) continue;
					const cancel = await until(() => p.evaluate((rm) => {
						const c = [...document.querySelectorAll(`#room-${rm} .battle-controls button`)].find((e) => e.name === 'undoChoice' || e.dataset.cmd === '/cancel');
						if (!c || !c.getClientRects().length) return null;
						const q = c.getBoundingClientRect();
						return [q.x + q.width / 2, q.y + q.height / 2];
					}, room), 3000, 'Cancel').catch(() => null);
					if (!cancel) {
						res.wrong.push('no Cancel');
						break;
					}
					await p.mouse.click(...cancel);
					await until(() => p.evaluate((rm) => [...document.querySelectorAll(`#room-${rm} .movemenu button, #room-${rm} .switchmenu button`)].some((e) => e.getClientRects().length && !e.disabled && !/\bdisabled\b/.test(e.className)), room), 3000, 'the menu again').catch(() => res.wrong.push('the menu did not come back'));
				}
			}
		} finally {
			p.hold = false;
		}
		return res;
	}

	/** A step that needs the battle still going, when it is over: said, never passed over in silence. */
	const lost = (what) => problems.push(`NOT REACHED: ${what} (the battle was over by then)`);

	/** One decision played with a real click on the panel's first pick, after the standing checks at this scale. */
	async function play(label) {
		await caught();
		const v = await look(p);
		let x = null;
		let wrong = [];
		await until(async () => {
			x = await onButtons(p, room);
			wrong = outlineProblems(x, v.tokens);
			return !wrong.length && x.rings.length;
		}, 4000, 'the ring', 150).catch(() => {});
		const r = { label, ring: x.rings.length, ranks: x.ranks.length, space: x.space, outline: wrong, covers: v.covers, min: v.min };
		const target = x.own.find((q) => !q.off && q.token === v.tokens[0]) || x.own.find((q) => !q.off);
		const sent = p.sent.length;
		await p.mouse.click(target.rect.x + target.rect.w / 2, target.rect.y + target.rect.h / 2);
		const frame = await until(() => p.sent.slice(sent).find((f) => /\|\/choose /.test(f)), 3000, 'the choice').catch(() => null);
		r.sent = !!frame;
		r.pick = v.tokens[0];
		want(`${label}: the ring and the ranks are the panel's picks`, !wrong.length && r.ring === 1, wrong);
		want(`${label}: the panel stands off the battle and its controls`, !v.covers.length && !v.min, v.covers);
		want(`${label}: a real click on a button sent its choice`, r.sent, r);
		await until(async () => (await ended()) || (await look(p))?.id !== v.id, 60000, 'the next decision', 200).catch(() => null);
		return r;
	}

	// ---- 1. the owner's window at Showdown's own size: the line is offered
	await caught();
	let g = await geo();
	steps.start = { line: !!g.line, title: g.line?.title, zoom: g.zoom, room: g.room.w };
	want('the line is offered beside the battle', !!g.line && near(g.line.x + 2, g.log.x, 2) && g.zoom === 1, g.line);
	want('the line says what it does', /^gen3ai: drag to make the battle bigger or smaller beside its log\. Double-click: Showdown's own size\.$/.test(g.line?.title || ''), g.line?.title);

	// ---- 2. dragged to 1.3
	const d13 = await drag(g.battle.x + 640 * 1.3, 'to_1.3');
	g = await geo();
	steps.at13 = { drag: d13, zoom: g.zoom, battle: g.battle, log: g.log, kept: g.kept };
	want('during the drag a sheet of the add-on\'s own is under the pointer and nothing is sent', d13.under === 'gen3ai-split' && d13.sentDuring === 0, d13);
	want('let go at 1.3: the battle side is 1.3 times its size and the log starts at its edge', g.zoom === 1.3 && sized(g, 1.3), { zoom: g.zoom, battle: g.battle, log: g.log });
	want('the ratio is remembered for the wide window', g.kept['gen3ai-split-wide'] === '1.3', g.kept);
	await caught();
	steps.clicks13 = await clickAll();
	want('at 1.3 every real click on every button sent that button\'s choice', steps.clicks13.clicks >= 20 && steps.clicks13.right === steps.clicks13.clicks, steps.clicks13);
	// the client's own tooltip and its forfeit popup
	const mv = await p.evaluate((r) => { const e = [...document.querySelectorAll(`#room-${r} .movemenu button`)].find((x) => x.getClientRects().length); const q = e.getBoundingClientRect(); const pq = e.parentElement.getBoundingClientRect(); return { x: q.x, y: q.y, w: q.width, h: q.height, ptop: pq.y }; }, room);
	await p.mouse.move(mv.x + mv.w / 2, mv.y + mv.h / 2, { steps: 3 });
	const tip = await until(() => p.evaluate(() => { const t = document.querySelector('#tooltipwrapper .tooltip'); if (!t || !t.getClientRects().length) return null; const q = t.getBoundingClientRect(); return { x: q.x, y: q.y, r: q.right, b: q.bottom }; }), 3000, 'the tooltip').catch(() => null);
	steps.tooltip = tip && { dx: Math.round(tip.x - mv.x), above: Math.round(mv.ptop - tip.b), inView: tip.x >= 0 && tip.y >= 0 && tip.r <= W && tip.b <= H };
	want('the client\'s move tooltip is in place at 1.3 (above the row, at the button\'s left)', !!tip && steps.tooltip.inView && Math.abs(steps.tooltip.dx + 2) <= 1 && Math.abs(steps.tooltip.above - 5) <= 1, steps.tooltip);
	await p.mouse.move(g.log.x + g.log.w / 2, g.log.y + g.log.h - 100);
	const x13 = await p.evaluate((r) => { const e = [...document.querySelectorAll('button[name=closeRoom]')].find((x) => x.value === r && x.getClientRects().length); if (!e) return null; const q = e.getBoundingClientRect(); return [q.x + q.width / 2, q.y + q.height / 2, q.right, q.bottom]; }, room);
	if (x13) await p.mouse.click(x13[0], x13[1]);
	const pop = await until(() => p.evaluate(() => {
		const e = [...document.querySelectorAll('.ps-popup')].find((x) => x.getClientRects().length && /Forfeiting makes you lose the battle/.test(x.textContent));
		if (!e) return null;
		const q = e.getBoundingClientRect();
		const cancel = [...e.querySelectorAll('button')].find((x) => x.textContent.trim() === 'Cancel').getBoundingClientRect();
		const at = document.elementFromPoint(cancel.x + cancel.width / 2, cancel.y + cancel.height / 2);
		return { x: q.x, y: q.y, r: q.right, b: q.bottom, cancel: [cancel.x + cancel.width / 2, cancel.y + cancel.height / 2], reach: !!at?.closest?.('.ps-popup') };
	}), 5000, 'the forfeit popup').catch(() => null);
	steps.forfeitPopup = pop && { at: [Math.round(pop.x), Math.round(pop.y)], touchesX: x13 && Math.abs(pop.y - x13[3]) <= 4 && pop.x <= x13[2], reach: pop.reach };
	await p.screenshot({ path: `${o.shots}/split_${p.client}_forfeit_popup_1.3.png` });
	if (pop) await p.mouse.click(...pop.cancel);
	await sleep(400);
	const popGone = await p.evaluate(() => ![...document.querySelectorAll('.ps-popup')].some((x) => x.getClientRects().length && /Forfeiting/.test(x.textContent)));
	want('the forfeit popup opens below the tab\'s X, its buttons can be pressed, Cancel closes it', !!pop && steps.forfeitPopup.touchesX && pop.reach && popGone, steps.forfeitPopup);
	steps.play13 = [await play('1.3 first'), await play('1.3 second'), await play('1.3 third')];
	want('at 1.3 the room between the buttons is in by the third decision', steps.play13[2].space, steps.play13.map((x) => x.space));
	await caught();
	await away();
	await p.screenshot({ path: `${o.shots}/split_${p.client}_owner_2560_1.3.png` });

	// ---- 3. dragged to the largest the room allows
	await drag(W - 20, 'to_the_largest');
	g = await geo();
	const most = largest(g);
	steps.largest = { zoom: g.zoom, computed: most, log: g.log.w };
	want('dragged to the window\'s edge: the largest the room allows, the log keeps 300 px', g.zoom === most && g.zoom > 1.3 && g.log.w >= 300 && sized(g, most), steps.largest);
	await caught();
	steps.clicksLargest = await clickAll();
	want('at the largest every real click sent its button\'s choice', steps.clicksLargest.clicks >= 20 && steps.clicksLargest.right === steps.clicksLargest.clicks, steps.clicksLargest);
	await away();
	await p.screenshot({ path: `${o.shots}/split_${p.client}_owner_2560_largest.png` });
	steps.playLargest = [await play('largest')];

	// ---- 4. dragged to 0.8
	g = await geo();
	await drag(g.battle.x + 640 * 0.8, 'to_0.8');
	g = await geo();
	steps.at08 = { zoom: g.zoom };
	want('dragged to 0.8: the battle side is 0.8 times its size', g.zoom === 0.8 && sized(g, 0.8), { zoom: g.zoom, battle: g.battle });
	if (!(await ended())) {
		await caught();
		steps.clicks08 = await clickAll();
		want('at 0.8 every real click sent its button\'s choice', steps.clicks08.clicks >= 20 && steps.clicks08.right === steps.clicks08.clicks, steps.clicks08);
		steps.play08 = [await play('0.8')];
	} else lost('the clicks and a turn at 0.8');

	// ---- 5. a double click on the line: Showdown's own size, the ratio forgotten
	g = await geo();
	await p.mouse.dblclick(g.line.x + 3, g.line.y + 300);
	await sleep(400);
	g = await geo();
	steps.reset = { zoom: g.zoom, sheet: g.sheet, kept: g.kept };
	want('a double click on the line puts Showdown\'s own size back', g.zoom === 1 && g.sheet === '' && sized(g, 1) && !g.kept['gen3ai-split-wide'], steps.reset);

	// ---- 6. the ratio is there again after a reload, from the page's load
	await drag(g.battle.x + 640 * 1.3, 'before_the_reload');
	// (the newer client moves the address to `/` once it runs, so a reload there would load the older one: it is loaded
	// again at its own address instead, which is a new page load all the same)
	if (p.client === 'newer') await p.goto(`https://localhost--${o.port}.psim.us/preactalpha`, { waitUntil: 'domcontentloaded' });
	else await p.reload({ waitUntil: 'domcontentloaded' });
	const early = await until(() => p.evaluate(() => document.querySelector('style[data-gen3ai=split]')?.textContent ?? null), 10000, 'the stylesheet').catch(() => null);
	if (p.client === 'newer') {
		await p.waitForFunction(() => !!window.PS?.connection?.connected, null, { timeout: 60000 });
		await sleep(1200);
		await p.evaluate((n) => window.PS.send(`/trn ${n},0,`), `bench${tag}`);
	} else {
		await p.waitForFunction(() => window.app?.socket?.readyState === 1 && window.app.user?.get('userid'), null, { timeout: 60000 });
		await sleep(1200);
		await p.evaluate((n) => window.app.send(`/trn ${n},0,`), `bench${tag}`);
	}
	await until(async () => (await battleRooms(p)).includes(room), 30000, 'the battle after the reload').catch(() => null);
	await p.evaluate((r) => (window.app || window.PS).focusRoom(r), room).catch(() => null);
	let back = null;
	if (!(await ended())) {
		await caught().catch(() => null);
		g = await geo();
		back = { zoom: g.zoom, sized: sized(g, 1.3) };
		await p.screenshot({ path: `${o.shots}/split_${p.client}_after_reload.png` });
		steps.playReload = [await play('after the reload')];
	} else lost('a turn after the reload');
	steps.reload = { fromLoad: /zoom: 1\.3/.test(early || ''), back };
	want('after a reload the ratio is in the page from its load, and the battle is drawn at it', steps.reload.fromLoad && !!back && back.zoom === 1.3 && back.sized, steps.reload);

	// ---- 7. the setting turns it off at once, and on again
	const toggle = async () => {
		await cfg.page.bringToFront();
		await cfg.page.click('#split');
		await p.bringToFront();
		await sleep(1200);
		return geo();
	};
	g = await toggle();
	steps.off = { zoom: g.zoom, sheet: g.sheet, line: !!g.line, stored: await cfg.page.evaluate(() => document.getElementById('split').checked) };
	want('the setting off: Showdown\'s own page and no line', g.zoom === 1 && g.sheet === '' && !g.line && steps.off.stored === false, steps.off);
	g = await toggle();
	steps.on = { zoom: g.zoom, line: !!g.line };
	want('the setting on again: the remembered ratio and the line', g.zoom === 1.3 && !!g.line, steps.on);

	// ---- 8. with no side room the panel stands beside the battle: it moves off the battle when the battle grows
	if (!(await ended())) {
		await p.evaluate(() => { const c = window.app || window.PS; if (c.leaveRoom) c.leaveRoom('lobby'); else c.leave('lobby'); });
		await sleep(1500);
		await p.evaluate((r) => (window.app || window.PS).focusRoom(r), room);
		await sleep(800);
		g = await geo();
		const side = await p.evaluate((r) => [...document.querySelectorAll('.ps-room')].filter((e) => e.id !== `room-${r}` && e.offsetParent !== null && e.getBoundingClientRect().width > 100).length, room);
		await drag(W - 20, 'alone');
		await sleep(600);
		g = await geo();
		const v = await look(p);
		steps.alone = { sideRooms: side, room: g.room.w, zoom: g.zoom, computed: largest(g), covers: v.covers, min: v.min, cols: v.cols, panelLeft: Math.round(v.box.x), battleRight: Math.round(g.battle.r) };
		// (the newer client keeps a room in its right-hand pane at this width, its list of rooms, once the Lobby is left:
		// there the panel stands over that room, as with the Lobby. Beside another add-on its own page stays in the side
		// room as well: the rest of the check holds there too.)
		want('with no side room, at the largest, the panel moved beside the battle and covers neither it nor its controls', (side === 0 || p.client === 'newer' || !!process.env.ASSIST_BESIDE) && g.zoom === largest(g) && g.zoom > 1.3 && !v.covers.length && !v.min && v.box.x >= g.battle.r, steps.alone);
		await away();
		await p.screenshot({ path: `${o.shots}/split_${p.client}_alone_largest.png` });
	} else lost('the battle alone, with no side room');

	// (the battle is ended by the page: the forfeit popup was looked at above, the forfeit scene plays it)
	if (!(await ended())) await p.evaluate((r) => (window.app || window.PS).send('/forfeit', r), room);
	await sleep(1500);
	bot.stop();
	const errors = p.errors.filter((e) => !/AbortError: The play|NotAllowedError|NotSupportedError/.test(e));
	if (errors.length) problems.push(`page errors: ${errors.slice(0, 3).join(' | ')}`);
	const r = { scenario: 'split', client: p.client, version, room, steps, problems, ok: !problems.length };
	say(r);
	return r.ok;
}
