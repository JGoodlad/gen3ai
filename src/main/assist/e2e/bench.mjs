// The test bench's browser half: the add-on AS PACKED (ASSIST_EXT = the unzipped zip), in a real Chromium, beside real
// battles on our own Showdown server against our own scripted opponent. Nobody else is played, and nothing is sent to
// the public server (its client page is loaded for its static files only, as in `lib.mjs`).
//   node bench.mjs --port=9741 --url=http://127.0.0.1:9381 --token=FILE --teams=FILE --profile=DIR --shots=DIR --out=FILE
//                  [--backend=box|browser] [--games=1] [--turns=60] [--pick=last] [--height=1000] [--at=1,2,4,7,11,16]
//                  [--scene=trap --trap=FILE] [--scene=views] [--scene=forfeit] [--pair=FILE --case=NAME] [--shot=WORDS_WITH_UNDERSCORES] [--rqid=plain]
// The battles are played BY THE HARNESS, as a person would: it reads the panel's first pick and sends that choice through
// the page's own client. The add-on itself must never send one: every /choose frame on the socket is counted against
// the harness's own sends. Each decision is checked for numbers, timed, and some are photographed.
import fs from 'node:fs';
import { battleOn, battleRooms, browser, challenge, choose, configure, focusRoom, panel, showdown, sleep, startBot, until } from './lib.mjs';

const o = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const teams = JSON.parse(fs.readFileSync(o.teams));
const BACKEND = o.backend || 'box';
const tag = Date.now().toString(36).slice(-6);
const OVER = /\bwon\.|ended in a tie/;
const BAD = /cannot be read|can no longer|live play is halted|did not see|failed on this|did not answer|All advice is off/;     // (not a bare "cannot": "cannot crit" is a number's own word)
const SHOTS = new Set((o.at || '1,2,4,7,11,16').split(',').map(Number));
const out = [];
const say = (x) => {
	console.log(JSON.stringify(x));
	out.push(x);
	if (o.out) fs.writeFileSync(o.out, JSON.stringify(out, null, 1));
};

/** The panel in parts: what a person can see and press. */
const look = (p) => p.evaluate(() => {
	const r = document.getElementById('gen3ai-panel')?.shadowRoot;
	if (!r) return null;
	const el = r.querySelector('.p');
	const box = el.getBoundingClientRect();
	return {
		room: el.dataset.room, id: el.dataset.decision, text: el.innerText, rows: r.querySelectorAll('.mine .n').length,
		buttons: [...r.querySelectorAll('button')].map((b) => b.textContent.trim()), tokens: [...r.querySelectorAll('.mine[data-token]')].map((x) => x.dataset.token),
		subs: r.querySelectorAll('.sub').length, dmg: r.querySelectorAll('.sub.dmg').length, unknown: [...r.querySelectorAll('.sub.unknown')].map((x) => x.innerText),
		saving: [r.querySelector('.foot .sv')?.className.replace('sv ', '') || null, r.querySelector('.foot .sv')?.title || null],
		grid: r.querySelectorAll('.grid .c').length, speed: r.querySelector('.spd')?.innerText || null, noNumbers: /No damage numbers/.test(el.innerText),
		seen: /all six seen/.test(el.innerText) ? 6 : Number(/(\d) seen,/.exec(el.innerText)?.[1] ?? 0), open: r.querySelectorAll('.mon .kv').length,
		percentInTeam: /%/.test([...r.querySelectorAll('section')].find((x) => /^Their team/.test(x.innerText))?.innerText || ''),
		// the part that must be on screen without scrolling: our pick and their expected action, with numbers
		now: (() => {
			const n = r.querySelector('.now');
			if (!n) return null;
			const at = n.getBoundingClientRect();
			return { fits: n.scrollHeight <= n.clientHeight + 1 && at.bottom <= innerHeight + 0.5 && at.top >= 0, height: Math.round(at.height), window: innerHeight,
				picks: n.querySelectorAll('.mine .n').length, theirs: n.querySelectorAll('.row:not(.mine)').length, dmg: n.querySelectorAll('.sub.dmg').length, speed: !!n.querySelector('.spd') };
		})(),
		width: Math.round(box.width), box: { x: box.x, y: box.y, width: box.width, height: box.height },
	};
});

const b = await browser({ profile: o.profile, viewport: { width: 1500, height: Number(o.height || 1000) } });
const cfg = await configure(b, { url: o.url, token: fs.readFileSync(o.token, 'utf8').trim() });
if (!/^Connected/.test(cfg.status)) throw new Error(`settings: ${cfg.status}`);
await cfg.page.evaluate((v) => document.querySelector(`#b-${v}`).click(), BACKEND);
await sleep(500);
if (BACKEND === 'browser') await until(async () => /In this browser \(/.test(await cfg.page.textContent('#models')), 180000, 'the model to be downloaded');
const version = await cfg.page.evaluate(() => chrome.runtime.getManifest().version);
/** Beside another add-on (ASSIST_BESIDE): what it put on the page, so that a run can show it was really there. */
const beside = (page) => page.evaluate(() => ({ showdex: document.querySelectorAll('[class*="showdex" i], [id*="showdex" i], [class*="calcdex" i], [id*="calcdex" i]').length,
	tabs: [...document.querySelectorAll('.tabbar a, .roomtab')].map((x) => x.textContent.trim()).filter(Boolean).slice(0, 12) }));

// (`--rqid=plain`: the bare request id, as our own servers send it. The default is the real site's form: `lib.mjs`.)
// (`--client=newer`: the Preact client; the forfeit scene runs on either, the whole games on the older one)
const p = await showdown(b, { port: o.port, name: `bench${tag}`, suffix: o.rqid !== 'plain', client: o.client === 'newer' ? 'newer' : 'older' });
const frames = p.sent;
const received = p.received;
const REAL = /\|\/choose [^|"]*\|\d+\.[0-9a-f]{16}/;
let failed = 0;

// SCENE trap (--scene=trap --trap=FILE): our active is held by their ability (Magnet Pull on a Steel type, Arena Trap on a
// grounded one), which the request only hints at ("maybeTrapped"). The harness clicks a switch as a person would; the
// server refuses it and sends the request again, corrected. The add-on must give fresh advice for the same turn, with the
// switches gone: no stop, no halt, nothing left over from before. FILE: {case: {ours, theirs}} packed teams, leads first.
if (o.scene === 'trap') {
	const cases = JSON.parse(fs.readFileSync(o.trap));
	for (const [name, teams2] of Object.entries(cases)) {
		const bot = await startBot({ port: o.port, name: `tbot${tag}${name}`, games: 1, seed: 1, team: teams2.theirs });
		const before = await battleRooms(p);
		await challenge(p, { opponent: `tbot${tag}${name}`, team: teams2.ours });
		const room = await until(async () => (await battleRooms(p)).find((r) => !before.includes(r)), 60000, 'a battle to start');
		await p.evaluate((r) => (window.app || window.PS).focusRoom(r), room);
		const first = await until(async () => {
			const x = await look(p);
			return x && x.room === room && x.id && x.rows > 0 && x;
		}, 120000, 'advice at the first decision');
		const req = () => p.evaluate((r) => {
			const q = (window.app || window.PS).rooms[r].request;
			return q ? { rqid: q.rqid, maybeTrapped: !!q.active?.[0]?.maybeTrapped, trapped: !!q.active?.[0]?.trapped } : null;
		}, room);
		const q1 = await req();
		const at = received.length;
		// before any switch is tried: the switches are marked as likely trapped, with the share, and stand below the moves
		// (the marked switches may be folded below the moves: the sentence must say so by itself; then the fold is opened, as a
		// person would, to see the rows)
		const sentence = /likely (held in by|trapped:) [^.]*(Magnet Pull|Arena Trap)[^.]*\./.test(first.text) && /The network gave switches \d+%/.test(first.text);
		// (the fold stays as the person left it in the battle before: it is opened only when it is closed)
		await p.evaluate(() => [...[...document.getElementById('gen3ai-panel').shadowRoot.querySelectorAll('section')].find((x) => x.innerText.startsWith('Our pick'))
			?.querySelectorAll('button.fold') || []].find((x) => /^show \d+ more$/.test(x.textContent.trim()))?.click());
		const open = await until(async () => {
			const x = await look(p);
			return x && x.tokens.some((t) => t.startsWith('switch')) && x;
		}, 5000, 'the folded picks to open').catch(() => look(p));
		const firstSwitch = open.tokens.findIndex((t) => t.startsWith('switch'));
		const marked = { said: sentence, tag: /likely trapped: (Magnet Pull|Arena Trap) \((>99|\d+)% of /.test(open.text), switches: open.tokens.filter((t) => t.startsWith('switch')).length,
			below: firstSwitch > 0 && open.tokens.slice(firstSwitch).every((t) => t.startsWith('switch')), moveFirst: !open.tokens[0]?.startsWith('switch') };
		await p.screenshot({ path: `${o.shots}/trap_${name}_before.png` });
		// the person's click: a switch to the second Pokemon
		await p.evaluate(({ r, q }) => (window.app || window.PS).send(`/choose switch 2|${q}`, r), { r: room, q: q1.rqid });
		const refusal = await until(() => received.slice(at).find((f) => f.includes(room) && /\|error\|/.test(f)), 15000, 'the server\'s refusal').catch(() => null);
		// fresh advice for the same turn: a new decision of the panel, or the same one redrawn, with no switch among our picks
		const after = await until(async () => {
			const x = await look(p);
			const q = await req();
			return x && q?.trapped && x.rows > 0 && !x.tokens.some((t) => t.startsWith('switch')) && x;
		}, 20000, 'advice without the switches').catch(async (e) => ({ timeout: e.message, ...(await look(p)) }));
		after.text ??= '';
		const q2 = await req();
		await sleep(600);
		await p.screenshot({ path: `${o.shots}/trap_${name}_after.png` });
		// and the battle goes on: a move is played, and the next turn is advised
		let next = null;
		if (!after.timeout) {
			await p.evaluate(({ r, t, q }) => (window.app || window.PS).send(`/choose ${t}|${q}`, r), { r: room, t: after.tokens[0], q: q2.rqid });
			next = await until(async () => {
				const x = await look(p);
				return x && x.room === room && ((x.id && x.id !== after.id && x.rows > 0) || OVER.test(x.text) || BAD.test(x.text)) && x;
			}, 60000, 'advice on the next turn').catch((e) => ({ timeout: e.message }));
		}
		bot.stop();
		const errors = p.errors.filter((e) => !/AbortError: The play|NotAllowedError|NotSupportedError/.test(e));
		const r = { scenario: `trap ${name}`, backend: BACKEND, version, room, request: q1, refusal: refusal ? /\|error\|[^\n"]*/.exec(refusal)?.[0] : null, corrected: q2, marked,
			saidCertain: /You cannot switch/.test(after.text || ''), chosenAfterRefusal: /You have chosen/.test(after.text || ''),
			before: { id: first.id, switches: first.tokens.filter((t) => t.startsWith('switch')).length, picks: first.tokens.length },
			sentByTheAddOn: frames.filter((f) => f.includes(`${room}|/choose `)).length - 2,       // the harness sent two choices: the switch and the move
			after: after.timeout ? { timeout: after.timeout, text: (after.text || '').replace(/\s+/g, ' ').slice(0, 300) } : { id: after.id, switches: 0, picks: after.tokens.length, sameDecision: after.id === first.id },
			next: next?.timeout ? { timeout: next.timeout } : next ? { id: next.id, bad: BAD.test(next.text) } : null, pageErrors: errors.slice(0, 3) };
		r.ok = !!refusal && q1.maybeTrapped && !q1.trapped && q2?.trapped && !after.timeout && !!next && !next.timeout && !next.bad && !errors.length && r.sentByTheAddOn === 0
			&& marked.said && marked.tag && marked.below && marked.moveFirst && r.saidCertain && !r.chosenAfterRefusal;
		failed += !r.ok;
		say(r);
	}
	await b.close();
	process.exit(failed ? 1 : 0);
}

// SCENE forfeit (--scene=forfeit): "Forfeit, mark inconclusive" in the client's OWN forfeit popup, and the mark in the
// after-game panel. The person's clicks are real mouse clicks (trusted); a script's click must do nothing. What is
// counted is what the page put on the socket: one /forfeit for the battle that was left, sent by the client's own
// button after ours pressed it, and none for any other battle. The saved games are then read on the box.
if (o.scene === 'forfeit') {
	const { execFileSync } = await import('node:child_process');
	const zlib = await import('node:zlib');
	const saved = (room) => {
		const file = execFileSync(process.env.PY || 'python3', ['-m', 'main.assist', 'game', room, '--server', `localhost:${o.port}`], { encoding: 'utf8' }).trim().split('\n').at(-1);
		const raw = fs.readFileSync(file);
		const events = (file.endsWith('.gz') ? zlib.gunzipSync(raw) : raw).toString('utf8').split('\n').filter(Boolean).map((ln) => JSON.parse(ln)).filter((e) => e.k);
		return { marks: events.filter((e) => e.k === 'mark').map((e) => ({ on: e.on, state: e.state, set: e.set, by: e.by, offered: e.offered, turn: e.turn, win: e.win === null || e.win === undefined ? e.win : 'a number' })),
			end: events.filter((e) => e.k === 'end').map((e) => [e.result, e.how, e.by]), forfeits: events.filter((e) => e.k === 'out' && e.text.startsWith('/forfeit')).length };
	};
	const forfeits = (room) => frames.filter((f) => f.includes(`${room}|/forfeit`)).length;
	const start = async (name, seed) => {
		const bot = await startBot({ port: o.port, name, games: 1, seed });
		const before = await battleRooms(p);
		await challenge(p, { opponent: name, team: teams[seed % teams.length] });
		const room = await until(async () => (await battleRooms(p)).find((r) => !before.includes(r)), 60000, 'a battle to start');
		return { bot, room };
	};
	const advice = async (room, last) => until(async () => {
		await focusRoom(p, room);
		const x = await look(p);
		return x && x.room === room && x.id && x.id !== last && x.rows > 0 && x;
	}, 120000, `advice in ${room}`);
	const play = async (room, turns) => {
		let last = null;
		for (let i = 0; i < turns; i++) {
			const v = await advice(room, last);
			last = v.id;
			await choose(p, room, v.tokens[0]);
		}
		return advice(room, last);
	};
	// the client's own way to leave: the X on the battle's tab, clicked as a person clicks it
	const closeTab = (room) => p.click(`button[name=closeRoom][value="${room}"]`);
	const popup = () => p.evaluate(() => {
		const el = [...document.querySelectorAll('.ps-popup')].find((x) => /Forfeiting makes you lose the battle/.test(x.textContent));
		if (!el) return null;
		const ours = el.querySelector('[data-gen3ai=leave] button');
		const own = [...el.querySelectorAll('button')].filter((b) => !b.closest('[data-gen3ai]'));
		const at = ours?.getBoundingClientRect();
		const theirs = (own.find((b) => b.type === 'submit') || own.find((b) => b.dataset.cmd === '/closeand /inopener /forfeit'))?.getBoundingClientRect();
		return { ours: ours ? ours.textContent : null, own: own.map((b) => b.textContent.trim()), below: !!ours && !!theirs && at.top >= theirs.bottom, note: el.querySelector('[data-gen3ai=leave] small')?.textContent || null };
	});
	const waitPopup = () => until(popup, 10000, 'the client\'s forfeit popup');
	const OURS = '.ps-popup [data-gen3ai=leave] button';
	const out = { scenario: 'forfeit', client: p.client, backend: BACKEND, version, steps: {} };

	// 1. One battle. A script's click does nothing; the person's double click forfeits once, marked inconclusive.
	let g = await start(`fbot${tag}a`, 1);
	await play(g.room, 2);
	await closeTab(g.room);
	let pop = await waitPopup();
	await p.screenshot({ path: `${o.shots}/forfeit_popup.png` });
	await p.evaluate((sel) => {
		const b = document.querySelector(sel);
		b.click();
		b.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
	}, OURS);
	await sleep(1500);
	const afterScript = { popupStillThere: !!(await popup()), forfeits: forfeits(g.room) };
	await p.dblclick(OURS);
	await until(() => forfeits(g.room) > 0, 10000, 'the forfeit to be sent').catch(() => null);
	await sleep(5000);
	const lobby = await look(p);          // (the battle's room is closed: the panel shows the game that was left)
	await p.screenshot({ path: `${o.shots}/forfeit_marked.png` });
	out.steps.one = { room: g.room, popup: pop, afterScript, forfeits: forfeits(g.room), saved: saved(g.room), panelAfter: (lobby?.text || '').replace(/\s+/g, ' ').slice(0, 200) };
	g.bot.stop();

	// 2. The client's own Forfeit is a plain forfeit: nothing is marked. The after-game panel then offers the mark, sets it and removes it.
	g = await start(`fbot${tag}b`, 2);
	await play(g.room, 2);
	await closeTab(g.room);
	await waitPopup();
	// (the room stays open, as a person may leave it, to see the panel after the game: the older client by its checkbox,
	// the newer one by its plain "Forfeit" beside "Forfeit and close")
	if (p.client === 'newer') await p.click('.ps-popup button[data-cmd="/closeand /inopener /forfeit"]');
	else {
		await p.evaluate(() => {
			[...document.querySelectorAll('.ps-popup')].find((x) => /Forfeiting makes you lose the battle/.test(x.textContent)).querySelector('input[name=closeroom]').checked = false;
		});
		await p.click('.ps-popup form button[type=submit]');
	}
	const after = await until(async () => {
		const x = await look(p);
		return x && /You forfeited this game/.test(x.text) && x;
	}, 15000, 'the after-game panel').catch(async () => look(p));
	await p.screenshot({ path: `${o.shots}/forfeit_after_game.png` });
	const plain = saved(g.room);
	const press = (label) => p.evaluate((t) => [...document.getElementById('gen3ai-panel').shadowRoot.querySelectorAll('button.fold')].find((b) => b.textContent.trim() === t)?.click(), label);
	await press('mark it inconclusive');
	const marked = await until(async () => /Marked inconclusive/.test((await look(p))?.text || ''), 8000, 'the mark to be said').catch(() => false);
	await sleep(1500);
	const set = saved(g.room);
	await press('Remove the mark');
	await until(async () => /mark it inconclusive/.test((await look(p))?.text || ''), 8000, 'the mark to go').catch(() => false);
	await sleep(1500);
	out.steps.plain = { room: g.room, panelOffers: /You forfeited this game\. If you left for an outside reason, mark it inconclusive/.test(after?.text || ''), forfeits: forfeits(g.room), plain, marked: !!marked, set, removed: saved(g.room) };
	g.bot.stop();

	// 3. Two battles being played. The tab of the SECOND is closed by hand while the first is on screen: the popup is about
	// the second, the mark is saved for the second, and the first is not forfeited.
	const a = await start(`fbot${tag}c`, 3);
	await play(a.room, 1);
	const b2 = await start(`fbot${tag}d`, 4);
	await play(b2.room, 1);
	await focusRoom(p, a.room);
	await closeTab(b2.room);
	pop = await waitPopup();
	await p.click(OURS);
	await until(() => forfeits(b2.room) > 0, 10000, 'the forfeit to be sent').catch(() => null);
	await sleep(5000);            // (the room is closed with the forfeit: the add-on waits a moment for the server's result, then ends the game itself)
	const stillOn = await battleOn(p, a.room);
	out.steps.two = { rooms: [a.room, b2.room], offered: !!pop.ours, forfeits: [forfeits(a.room), forfeits(b2.room)], firstStillOn: stillOn, saved: [saved(a.room), saved(b2.room)] };
	a.bot.stop();
	b2.bot.stop();

	if (process.env.ASSIST_BESIDE) out.beside = { addOns: b.beside, onThePage: await beside(p) };
	const one = out.steps.one;
	const two = out.steps.two;
	const pl = out.steps.plain;
	const mark = (m, want) => Object.entries(want).every(([k, v]) => m && m[k] === v);
	out.pageErrors = p.errors.filter((e) => !/AbortError: The play|NotAllowedError|NotSupportedError/.test(e)).slice(0, 3);
	out.ok = !out.pageErrors.length
		&& one.popup.ours === 'Forfeit, mark inconclusive' && one.popup.below && one.afterScript.popupStillThere && one.afterScript.forfeits === 0 && one.forfeits === 1
		&& mark(one.saved.marks[0], { on: 'leave', state: 'intent', win: 'a number' }) && mark(one.saved.marks[1], { on: 'game', set: true, by: 'leave' }) && one.saved.marks.length === 2
		&& JSON.stringify(one.saved.end) === JSON.stringify([['loss', 'forfeit', 'us']])
		&& pl.panelOffers && pl.forfeits === 1 && pl.plain.marks.length === 0 && JSON.stringify(pl.plain.end) === JSON.stringify([['loss', 'forfeit', 'us']]) && pl.marked
		&& mark(pl.set.marks.at(-1), { on: 'game', set: true, by: 'panel', offered: 'forfeit' }) && mark(pl.removed.marks.at(-1), { on: 'game', set: false, by: 'panel' })
		&& two.offered && two.forfeits[0] === 0 && two.forfeits[1] === 1 && two.firstStillOn && two.saved[0].marks.length === 0 && two.saved[0].end.length === 0
		&& mark(two.saved[1].marks[0], { on: 'leave', state: 'intent' }) && mark(two.saved[1].marks[1], { on: 'game', set: true, by: 'leave' }) && JSON.stringify(two.saved[1].end) === JSON.stringify([['loss', 'forfeit', 'us']])
		&& /Marked inconclusive/.test(one.panelAfter);
	say(out);
	await b.close();
	process.exit(out.ok ? 0 : 1);
}

// SCENE views (--scene=views): what a saved game says was on screen at each choice. A choice in the full panel with the tab
// in front (the pick can be seen), one in the Simple view (it can, and the game says "simple"), one with the tab in the
// background (it cannot, and the game says why). The saved game is then read on the box, as the tools read it.
if (o.scene === 'views') {
	const { execFileSync } = await import('node:child_process');
	const zlib = await import('node:zlib');
	const bot = await startBot({ port: o.port, name: `vbot${tag}`, games: 1, seed: 1 });
	const before = await battleRooms(p);
	await challenge(p, { opponent: `vbot${tag}`, team: teams[0] });
	const room = await until(async () => (await battleRooms(p)).find((r) => !before.includes(r)), 60000, 'a battle to start');
	await p.evaluate((r) => (window.app || window.PS).focusRoom(r), room);
	let last = null;
	const advice = async (what) => {
		const v = await until(async () => {
			const x = await look(p);
			return x && x.room === room && x.id && x.id !== last && x.rows > 0 && x;
		}, 120000, what);
		last = v.id;
		return v;
	};
	const choose = async (token) => p.evaluate(({ r, t }) => (window.app || window.PS).send(`/choose ${t}|${(window.app || window.PS).rooms[r].request.rqid}`, r), { r: room, t: token });
	const simple = (on) => p.evaluate((want) => {
		const box = document.getElementById('gen3ai-panel').shadowRoot.querySelector('input[data-key=simple]');
		if (box.checked !== want) box.click();
	}, on);
	const steps = [];
	// 1: the full panel, the tab in front
	let v = await advice('advice at the first decision');
	await sleep(1500);
	steps.push({ want: { panel: 'full', tab: 'visible', pick_visible_at_choice: true }, visibility: await p.evaluate(() => document.visibilityState) });
	await choose(v.tokens[0]);
	// 2: the Simple view at the moment of the choice
	v = await advice('advice at the second decision');
	await simple(true);
	await sleep(1500);
	await p.screenshot({ path: `${o.shots}/views_simple.png` });
	steps.push({ want: { panel: 'simple', tab: 'visible', pick_visible_at_choice: true }, visibility: await p.evaluate(() => document.visibilityState) });
	await choose(v.tokens[0]);
	// 3: the full panel again, and the tab in the background
	await until(async () => /What we'd do|Who's winning/.test((await look(p))?.text || '') && (await look(p)).id !== last, 120000, 'the third decision, in the Simple view');
	await simple(false);
	v = await advice('advice at the third decision');
	// (A headless browser has no background: every tab stays "visible", minimised or behind another. So the page's answer
	// is stood in for, in the add-on's own world of the page, where its content script asks: the same property it reads,
	// and the event it listens to. A tab that really was in the background is the Mac's own saved game of 1.2.2.)
	const cdp = await b.ctx.newCDPSession(p);
	const worlds = [];
	cdp.on('Runtime.executionContextCreated', (e) => worlds.push(e.context));
	await cdp.send('Runtime.enable');
	const mine = await until(() => worlds.find((c) => c.auxData?.type === 'isolated' && String(c.origin).startsWith('chrome-extension://')), 5000, 'the add-on\'s world of the page');
	const background = (on) => cdp.send('Runtime.evaluate', { contextId: mine.id, expression: on
		? 'Object.defineProperty(document, "visibilityState", { configurable: true, get: () => "hidden" }); document.dispatchEvent(new Event("visibilitychange")); document.visibilityState'
		: 'delete document.visibilityState; document.dispatchEvent(new Event("visibilitychange")); document.visibilityState' });
	const hidden = await background(true);
	await sleep(1800);
	steps.push({ want: { panel: 'full', tab: 'hidden', pick_visible_at_choice: false }, visibility: `${hidden.result?.value} (stood in for)` });
	await choose(v.tokens[0]);
	await sleep(1500);
	await background(false);
	// 4: one more turn, so that the third decision is closed and on the box
	v = await advice('advice at the fourth decision');
	await choose(v.tokens[0]);
	await advice('advice at the fifth decision').catch(() => null);
	await sleep(2500);
	bot.stop();
	let saved = null;
	let why = null;
	try {
		const file = execFileSync(process.env.PY || 'python3', ['-m', 'main.assist', 'game', room, '--server', `localhost:${o.port}`], { encoding: 'utf8' }).trim().split('\n').at(-1);
		const raw = fs.readFileSync(file);
		const events = (file.endsWith('.gz') ? zlib.gunzipSync(raw) : raw).toString('utf8').split('\n').filter(Boolean).map((ln) => JSON.parse(ln)).filter((e) => e.k);
		saved = { head: events.find((e) => e.k === 'head')?.settings, decisions: events.filter((e) => e.k === 'decision').map((d) => ({ panel: d.panel, tab: d.tab, pick_visible_at_choice: d.pick_visible_at_choice, seen: d.seen, final: d.final,
			ms: d.pick_visible_ms_before_choice })), outs: events.filter((e) => e.k === 'out').map((e) => [e.rqid_from, /\|\d+\.[0-9a-f]{16}$/.test(e.text)]) };
	} catch (e) {
		why = e.message.slice(0, 300);
	}
	const r = { scenario: 'views', backend: BACKEND, version, room, steps, saved, why, pageErrors: p.errors.filter((e) => !/AbortError: The play|NotAllowedError|NotSupportedError/.test(e)).slice(0, 3) };
	r.ok = !!saved && !r.pageErrors.length && steps.every((s, i) => saved.decisions[i] && Object.entries(s.want).every(([k, want]) => saved.decisions[i][k] === want) && saved.decisions[i].seen)
		&& saved.decisions[0].ms > 500 && saved.decisions[1].ms > 500 && saved.outs.length >= 3 && saved.outs.every(([from, real]) => from === 'text' && (real || o.rqid === 'plain'));
	say(r);
	await b.close();
	process.exit(r.ok ? 0 : 1);
}

for (let g = 0; g < Number(o.games || 1); g++) {
	// (--pair=FILE --case=NAME: both teams from FILE's {NAME: {ours, theirs, script?}} instead of the pool's, leads first;
	// `script`: the opponent's first choices)
	const pair = o.pair ? JSON.parse(fs.readFileSync(o.pair))[o.case] : null;
	// (--seat=p2: the bot challenges and the page accepts, so the page plays seat p2, as a ladder game gives it half the time)
	const second = o.seat === 'p2';
	const before = await battleRooms(p);
	if (second) await p.evaluate((t) => (window.app || window.PS).send(`/utm ${t}`), pair?.ours || teams[g % teams.length]);
	const bot = await startBot({ port: o.port, name: `bbot${tag}${g}`, games: 1, seed: g + 1, team: pair?.theirs, script: pair?.script, challenge: second ? `bench${tag}` : null });
	if (!second) await challenge(p, { opponent: `bbot${tag}${g}`, team: pair?.ours || teams[g % teams.length] });
	const room = await until(async () => {
		if (second) await p.evaluate((x) => (window.app || window.PS).send(`/accept ${x}`), `bbot${tag}${g}`);
		return (await battleRooms(p)).find((r) => !before.includes(r));
	}, 60000, 'a battle to start');
	await p.evaluate((r) => (window.app || window.PS).focusRoom(r), room);
	const game = { scenario: 'play', game: g, room, backend: BACKEND, version, decisions: 0, withNumbers: 0, withSpeed: 0, withGrid: 0, forced: 0, autoplayButton: 0, notCalculated: {}, ms: [], sent: 0, problems: [] };
	let last = null;
	let asked = Date.now();
	for (let n = 1; n <= Number(o.turns || 60); n++) {
		const v = await until(async () => {
			const x = await look(p);
			return x && x.room === room && ((x.id && x.id !== last && x.rows > 0) || OVER.test(x.text) || BAD.test(x.text)) && x;
		}, 120000, `advice at decision ${n}`).catch((e) => ({ timeout: e.message }));
		if (v.timeout) {
			game.problems.push(v.timeout);
			break;
		}
		if (OVER.test(v.text) || BAD.test(v.text)) {
			game.end = v.text.replace(/\s+/g, ' ').slice(0, 160);
			if (BAD.test(v.text) && !OVER.test(v.text)) game.problems.push(game.end);
			break;
		}
		last = v.id;
		game.decisions++;
		game.ms.push(Date.now() - asked);
		const forced = /You are replacing a Pok/.test(v.text);
		game.forced += forced;
		game.withNumbers += v.dmg > 0;
		// (a decision with no damage figure at all: kept in words, so that the reason can be read off the run)
		if (!v.dmg && !forced) (game.noNumbers ??= []).push({ decision: n, panel: v.text.replace(/\s+/g, ' ').slice(0, 420) });
		game.withSpeed += !!v.speed;
		game.withGrid += v.grid > 0;
		game.autoplayButton += v.buttons.some((t) => /autoplay/i.test(t));
		for (const u of v.unknown) game.notCalculated[u.replace(/\s+/g, ' ')] = (game.notCalculated[u.replace(/\s+/g, ' ')] || 0) + 1;
		if (v.noNumbers) game.problems.push(`decision ${n}: ${/No damage numbers[^\n]*/.exec(v.text)[0]}`);
		// STANDING: the choice the page sent for the decision before is named ("You chose …"), never "not seen" and never
		// read back from the battle: the page sends the request id as the real site does (`lib.mjs`)
		if (n > 1 && /your choice was not seen|read from the battle/.test(v.text)) game.problems.push(`decision ${n}: the choice before was not seen (${/(Our pick[^\n]*not seen|[^\n]*read from the battle[^\n]*)/.exec(v.text)?.[0]})`);
		game.named = (game.named || 0) + /You chose /.test(v.text);
		// standing: a battle of our own is being saved, and the panel says so (a problem once a game)
		game.saving = v.saving[0];
		if (!['saving', 'saved', 'waiting'].includes(v.saving[0]) && !game.saveSaid) {
			game.saveSaid = true;
			game.problems.push(`decision ${n}: the game is not being saved (${v.saving[0]}: ${v.saving[1]})`);
		}
		if (v.width !== 350) game.problems.push(`the panel is ${v.width}px wide`);
		// STANDING: our pick and their expected action are on screen without scrolling, at every decision
		const bad = (x) => (!x.now ? 'no pinned part' : !x.now.fits ? `the pinned part does not fit (${x.now.height} of ${x.now.window}px)` : x.now.picks < 1 ? 'no pick in the pinned part'
			: !forced && x.now.theirs < 1 ? 'no expected action in the pinned part' : null);
		if (bad(v)) game.problems.push(`decision ${n}: ${bad(v)}`);
		if (v.percentInTeam) game.problems.push(`decision ${n}: a percentage in "Their team"`);
		game.pinned = Math.max(game.pinned || 0, v.now?.height || 0);
		game.seen = Math.max(game.seen || 0, v.seen);
		// late in a game (most of their team seen, a set open): the same on a short window and zoomed in. A zoom of 125% or
		// 150% is, for the page, a window that many CSS pixels smaller.
		if (!forced && !game.late && v.open >= 1 && (v.seen >= 6 || (v.seen >= 5 && n >= Number(o.lateBy || 22)))) {
			game.late = { decision: n, seen: v.seen, sizes: {} };
			for (const [name, width, height] of [['100', 1500, 900], ['125', 1200, 720], ['150', 1000, 600], ['short', 1500, 560], ['150short', 1000, 440]]) {
				await p.setViewportSize({ width, height });
				await sleep(600);
				const x = await look(p);
				game.late.sizes[name] = { ...x.now, problem: bad(x) };
				if (bad(x)) game.problems.push(`late, ${name}: ${bad(x)}`);
				await p.screenshot({ path: `${o.shots}/late_${BACKEND}_g${g}_${name}.png` });
			}
			await p.setViewportSize({ width: 1500, height: Number(o.height || 1000) });
			await sleep(400);
		}
		// (--shot=WORDS: also photograph the first decision whose panel says these words, e.g. "its Substitute")
		const said = o.shot && !game.said && v.text.includes(o.shot.replace(/_/g, ' '));
		if (said) game.said = n;
		if (SHOTS.has(n) || (forced && game.forced === 1) || said) {
			await sleep(700);                // let the client's picture catch up with the turn
			await p.screenshot({ path: `${o.shots}/bench_${BACKEND}_g${g}_d${n}${forced ? '_forced' : ''}.png` });
			const x = await look(p);
			await p.screenshot({ path: `${o.shots}/bench_${BACKEND}_g${g}_d${n}_panel.png`, clip: x.box });
		}
		// the person's move: the panel's first pick, sent through the page's own client
		const rqid = await p.evaluate((r) => (window.app || window.PS).rooms[r].request?.rqid ?? null, room);
		asked = Date.now();
		// (--pick=last plays the panel's last listed pick instead: a losing game, to see fainted Pokemon being replaced)
		const token = o.pick === 'last' && !forced ? v.tokens.at(-1) : v.tokens[0];
		await p.evaluate(({ r, t, q }) => (window.app || window.PS).send(`/choose ${t}${q === null ? '' : `|${q}`}`, r), { r: room, t: token, q: rqid });
		game.sent++;
	}
	bot.stop();
	const mine = frames.filter((f) => f.includes(`${room}|/choose `)).length;
	game.chooseFramesOnTheSocket = mine;
	game.realRequestIds = frames.filter((f) => f.includes(`${room}|/choose `) && REAL.test(f)).length;
	if (o.rqid !== 'plain' && game.realRequestIds !== mine) game.problems.push(`${mine - game.realRequestIds} of ${mine} choices left the page without the real site's form of request id`);
	if (game.named < game.decisions - 2) game.problems.push(`"You chose" was said at ${game.named} of ${game.decisions} decisions`);
	const ms = game.ms.slice().sort((a, c) => a - c);
	game.ms = { first: game.ms[0], median: ms[Math.floor(ms.length / 2)], worst: ms.at(-1) };
	const errors = p.errors.filter((e) => !/AbortError: The play|NotAllowedError|NotSupportedError/.test(e));
	game.pageErrors = errors.slice(0, 3);
	if (process.env.ASSIST_BESIDE) game.beside = { addOns: b.beside, onThePage: await beside(p) };
	// (The calculation answered at every decision: the speed line is there whenever both sides have a Pokemon out, and a
	// failure of it is a problem of its own above. A damage FIGURE is not required: a turn of Spikes, Toxic and Protect
	// against Curse and Soft-Boiled has none to show, and `noNumbers` keeps what those decisions said.)
	game.ok = !game.problems.length && !errors.length && game.decisions > 3 && game.autoplayButton === 0 && mine === game.sent && game.withSpeed >= game.decisions - game.forced - 1;
	failed += !game.ok;
	say(game);
}
await b.close();
process.exit(failed ? 1 : 0);
