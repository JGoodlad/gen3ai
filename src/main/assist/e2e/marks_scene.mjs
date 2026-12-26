// SCENE marks (`bench.mjs --scene=marks [--client=newer]`): "sure / unsure / testing" under Showdown's own buttons
// (`extension/buttons.js` draws them, `extension/press.js` presses), in the add-on AS PACKED, beside a real battle on our own
// server, in the owner's window (2560 x 1392, the Lobby open beside the battle). Every click is a real mouse click.
// One decision each: in the strip (the first turn of a page never seen), under the buttons, by a double click, at 1.5 times
// the size, on a switch, with the client's own button instead (which marks nothing), with the setting switched off, and
// with it switched on again while the choice is open (the strip, at 1.5). At every decision: three marks under each
// button that can be pressed and none elsewhere, each in its button's column, over no control and no word of the client's
// and under no panel; a script's click sends nothing; a click on a mark sends the choice of the button it stands under,
// once. At the end the game saved on the box holds one mark event for each, and each decision its own mark or none.
// Screenshots of both ways, at 1 and at 1.5.
import { battleRooms, challenge, onButtons, outlineProblems, sleep, startBot, until } from './lib.mjs';

export async function marksScene({ p, o, cfg, teams, tag, version, look, say, saved }) {
	const problems = [];
	const steps = [];
	const want = (what, ok, got) => {
		if (!ok) problems.push(`${what}: ${JSON.stringify(got)?.slice(0, 500)}`);
		return !!ok;
	};
	await p.setViewportSize({ width: 2560, height: 1392 });
	const bot = await startBot({ port: o.port, name: `mbot${tag}`, games: 1, seed: 5 });
	const before = await battleRooms(p);
	await challenge(p, { opponent: `mbot${tag}`, team: teams[3] });
	const room = await until(async () => (await battleRooms(p)).find((r) => !before.includes(r)), 60000, 'a battle to start');
	await p.evaluate((r) => (window.app || window.PS).focusRoom(r), room);
	const ended = () => p.evaluate((r) => { const R = (window.app || window.PS).rooms[r]; return !R || !!(R.battle?.ended || R.battleEnded); }, room);

	/** The marks in the add-on's layer, the client's buttons with the choice each sends, and what lies on top of each mark. */
	const marks = () => p.evaluate((r) => {
		const rect = (e) => { const b = e.getBoundingClientRect(); return { x: b.x, y: b.y, w: b.width, h: b.height }; };
		const host = document.getElementById('gen3ai-buttons');
		const buttons = [...document.querySelectorAll(`#room-${r} .battle-controls .movemenu button, #room-${r} .battle-controls .switchmenu button`)].filter((x) => x.getClientRects().length).map((x) => {
			const cmd = /^\/(move|switch) (\d+)$/.exec(x.getAttribute('data-cmd') || '');
			const kind = x.closest('.movemenu') ? 'move' : 'switch';
			const v = x.getAttribute('value');
			const n = cmd ? Number(cmd[2]) : /^\d+$/.test(v || '') && ['chooseMove', 'chooseSwitch'].includes(x.name) ? Number(v) + (kind === 'move' ? 0 : 1) : null;
			const off = x.disabled || /\bdisabled\b/.test(x.className) || x.getAttribute('aria-disabled') === 'true';
			return { kind, n: off ? null : n, rect: rect(x) };
		});
		const list = [...(host?.shadowRoot?.querySelectorAll('.mark') || [])].map((e) => {
			const q = rect(e);
			// (the choice it stands for, as the client numbers it: a switch's own number is one more than its place)
			return { kind: e.dataset.kind, n: Number(e.dataset.slot) + (e.dataset.kind === 'switch' ? 1 : 0), mark: e.dataset.mark, rect: q, top: document.elementFromPoint(q.x + q.w / 2, q.y + q.h / 2) === host };
		});
		return { buttons, marks: list, names: host?.shadowRoot?.querySelectorAll('.name').length || 0, room: /margin-bottom/.test(document.querySelector('style[data-gen3ai=space]')?.textContent || ''),
			zoom: Number(/zoom: ([\d.]+)/.exec(document.querySelector('style[data-gen3ai=split]')?.textContent || '')?.[1] || 1) };
	}, room);
	const caught = async (was) => {
		await until(async () => {
			const v = await look(p);
			return (await ended()) || (v && v.room === room && v.id && v.id !== was && v.rows > 0 && !/You have chosen/.test(v.text));
		}, 120000, 'advice', 150);
		if (await ended()) return null;
		await until(() => p.evaluate((r) => {
			(window.app || window.PS).rooms[r].battle?.seekTurn?.(Infinity);
			return [...document.querySelectorAll(`#room-${r} .movemenu button, #room-${r} .switchmenu button`)].some((x) => x.getClientRects().length && !x.disabled && !/\bdisabled\b/.test(x.className));
		}, room), 30000, 'the client\'s buttons', 100);
		await p.mouse.move(1000, 1330);
		await sleep(600);
		return look(p);
	};
	const hits = (a, b) => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;

	/** What is wrong with the marks on the page now, against the client's own buttons. */
	async function wrongs(v, way) {
		const m = await marks();
		const b = await onButtons(p, room);
		const out = outlineProblems(b, v.tokens);
		const can = m.buttons.filter((x) => x.n !== null);
		if (m.marks.length !== 3 * can.length) out.push(`${m.marks.length} marks for ${can.length} buttons that can be pressed`);
		if ((way === 'strip') !== (m.names > 0)) out.push(`${m.names} names in the ${way}`);
		for (const x of m.marks) {
			const q = can.find((c) => c.kind === x.kind && c.n === x.n)?.rect;
			if (!q) out.push(`a mark for ${x.kind} ${x.n}, which cannot be pressed`);
			else if (x.rect.x < q.x - 1 || x.rect.x + x.rect.w > q.x + q.w + 1) out.push(`${x.kind} ${x.n} ${x.mark} is not in its button's column`);
			else if (way === 'under' && (x.rect.y < q.y + q.h + 5 * m.zoom - 1 || x.rect.y > q.y + q.h + 5 * m.zoom + 1)) out.push(`${x.kind} ${x.n} ${x.mark} is not right under its button`);
			if (b.own.some((c) => hits(c.rect, x.rect)) || b.words.some((c) => hits(c, x.rect))) out.push(`${x.kind} ${x.n} ${x.mark} covers something of the client's`);
			if (!x.top) out.push(`${x.kind} ${x.n} ${x.mark} is not on top where it stands`);
		}
		if (v.covers.length) out.push(`the panel covers ${v.covers}`);
		return { out, m };
	}
	const sentSince = (n) => p.sent.slice(n).map((f) => /\|\/choose (move|switch) (\d+)/.exec(f)).filter(Boolean).map((x) => `${x[1]} ${x[2]}`);

	/** One decision. how: {way, mark: the word to click (null: the client's own button), kind: 'move' | 'switch', times: 2 for a
	 *  double click, shot}. */
	let last = null;
	const expected = [];
	async function decide(label, how) {
		const v = await caught(last);
		if (!v) {
			problems.push(`NOT REACHED: ${label} (the battle was over)`);
			return;
		}
		last = v.id;
		let w = { out: ['not looked at'], m: null };
		await until(async () => (w = how.way ? await wrongs(v, how.way) : { out: (await marks()).marks.length ? ['marks with the setting off'] : [], m: await marks() }).out.length === 0, 4000, 'the marks', 200).catch(() => {});
		want(`${label}: the marks as they should be`, !w.out.length, w.out.slice(0, 5));
		if (how.shot) {
			await p.screenshot({ path: `${o.shots}/marks_${p.client}_${how.shot}_window.png` });
			// (the client's own dark theme, as its own setting puts it on: a class on its page; and a mark under the pointer)
			const clip = { x: 0, y: 56 + 350 * w.m.zoom, width: 660 * w.m.zoom, height: 340 * w.m.zoom };
			const over = w.m.marks.find((x) => x.mark === 'testing').rect;
			await p.mouse.move(over.x + over.w / 2, over.y + over.h / 2);
			await sleep(200);
			await p.screenshot({ path: `${o.shots}/marks_${p.client}_${how.shot}_pointer.png`, clip });
			await p.mouse.move(1000, 1330);
			await p.evaluate(() => document.documentElement.classList.add('dark'));
			await sleep(400);
			await p.screenshot({ path: `${o.shots}/marks_${p.client}_${how.shot}_dark.png`, clip });
			await p.evaluate(() => document.documentElement.classList.remove('dark'));
			await sleep(400);
			await p.screenshot({ path: `${o.shots}/marks_${p.client}_${how.shot}.png`, clip: { x: 0, y: 56 + 350 * w.m.zoom, width: 660 * w.m.zoom, height: 340 * w.m.zoom } });
		}
		const n0 = p.sent.length;
		if (how.way) {
			// a script's click on every mark: nothing is sent
			await p.evaluate(() => { for (const e of document.getElementById('gen3ai-buttons').shadowRoot.querySelectorAll('.mark')) e.click(); });
			await sleep(250);
			want(`${label}: a script's click on the marks sends nothing`, !sentSince(n0).length, sentSince(n0));
		}
		const can = w.m.buttons.filter((x) => x.n !== null);
		const b = can.find((x) => x.kind === how.kind) || can[0];
		if (how.kind && b.kind !== how.kind) problems.push(`NOT REACHED: ${label} (no ${how.kind} could be chosen)`);
		const at = how.mark ? w.m.marks.find((x) => x.kind === b.kind && x.n === b.n && x.mark === how.mark)?.rect : b.rect;
		if (!at) {
			problems.push(`${label}: no mark to click`);
			return;
		}
		await p.mouse.click(at.x + at.w / 2, at.y + at.h / 2, { clickCount: 1 });
		if (how.times === 2) await p.mouse.click(at.x + at.w / 2, at.y + at.h / 2, { clickCount: 2 });
		await sleep(700);
		const sent = sentSince(n0);
		want(`${label}: the choice of the button it stands under is sent, once`, sent.length === 1 && sent[0] === `${b.kind} ${b.n}`, { sent, want: `${b.kind} ${b.n}` });
		expected.push(how.mark ?? null);
		steps.push({ label, way: how.way, zoom: w.m.zoom, marks: w.m.marks.length, room: w.m.room, sent });
	}
	const setting = async () => {
		await cfg.page.bringToFront();
		await cfg.page.click('#marks');
		await p.bringToFront();
		await sleep(800);
	};
	const drag = async (s) => {
		const g = await p.evaluate((r) => {
			const l = document.getElementById('gen3ai-split').shadowRoot.querySelector('.line').getBoundingClientRect();
			return { x: l.x, y: l.y, left: document.querySelector(`#room-${r} .battle`).getBoundingClientRect().left };
		}, room);
		await p.mouse.move(g.x + 3, g.y + 300);
		await p.mouse.down();
		await p.mouse.move(g.left + 640 * s, g.y + 300, { steps: 6 });
		await p.mouse.up();
		await sleep(500);
	};

	await decide('first turn, the strip', { way: 'strip', mark: 'unsure', kind: 'move', shot: 'strip_1' });
	await decide('under the buttons', { way: 'under', mark: 'sure', kind: 'move', shot: 'under_1' });
	await decide('a double click', { way: 'under', mark: 'testing', times: 2 });
	await caught(last);
	// (beside the Lobby this window has room for 1.37: the Lobby is left, as the split scene leaves it, and the battle is wide enough)
	await p.evaluate(() => { const c = window.app || window.PS; if (c.leaveRoom) c.leaveRoom('lobby'); else c.leave('lobby'); });
	await sleep(1200);
	await p.evaluate((r) => (window.app || window.PS).focusRoom(r), room);
	await sleep(800);
	await drag(1.5);
	await decide('at 1.5', { way: 'under', mark: 'sure', shot: 'under_1.5' });
	await decide('a switch at 1.5', { way: 'under', mark: 'unsure', kind: 'switch' });
	await decide('the client\'s own button', { way: 'under', mark: null });
	if (await caught(last)) await setting();
	await decide('the setting off', { way: null, mark: null });
	if (await caught(last)) await setting();
	await decide('on again with the choice open, the strip at 1.5', { way: 'strip', mark: 'testing', shot: 'strip_1.5' });
	await decide('under the buttons again', { way: 'under', mark: 'sure' });
	// (beside another add-on its own page may stay in the side room, and the battle's room then has no width for 1.5: larger will do)
	want('the battle was at 1.5 for the second half', steps.filter((s) => s.zoom === 1.5 || (process.env.ASSIST_BESIDE && s.zoom > 1.3)).length >= 5, steps.map((s) => s.zoom));

	await caught(last).catch(() => null);
	if (!(await ended())) await p.evaluate((r) => (window.app || window.PS).send('/forfeit', r), room);
	await sleep(2500);
	bot.stop();
	// ---- what the box has: one mark event for each click on a mark, and each decision its own mark or none
	const events = await until(() => {
		try {
			const ev = saved(room);
			return ev.some((e) => e.k === 'end') && ev;
		} catch {
			return null;                     // (not on the box yet)
		}
	}, 30000, 'the saved game', 1000).catch(() => []);
	const kept = events.filter((e) => e.k === 'mark' && e.on === 'decision');
	const decisions = events.filter((e) => e.k === 'decision' && e.final);
	want('the saved game has one mark event for each click on a mark', JSON.stringify(kept.map((e) => e.mark)) === JSON.stringify(expected.filter(Boolean)), kept.map((e) => e.mark));
	want('each decision has its own mark, or none for the client\'s own button', JSON.stringify(decisions.slice(0, expected.length).map((e) => e.mark ?? null)) === JSON.stringify(expected), decisions.map((e) => [e.turn, e.final, e.mark]));
	want('each mark names the action that was played', kept.every((e) => decisions.find((d) => d.rqid === e.rqid)?.final === e.token), kept);
	const errors = p.errors.filter((e) => !/AbortError: The play|NotAllowedError|NotSupportedError/.test(e));
	if (errors.length) problems.push(`page errors: ${errors.slice(0, 3).join(' | ')}`);
	const r = { scenario: 'marks', client: p.client, version, room, steps, expected, problems, ok: !problems.length };
	say(r);
	return r.ok;
}
