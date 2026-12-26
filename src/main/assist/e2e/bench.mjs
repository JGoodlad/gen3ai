// The test bench's browser half: the add-on AS PACKED (ASSIST_EXT = the unzipped zip), in a real Chromium, beside real
// battles on our own Showdown server against our own scripted opponent. Nobody else is played, and nothing is sent to
// the public server (its client page is loaded for its static files only, as in `lib.mjs`).
//   node bench.mjs --port=9741 --url=http://127.0.0.1:9381 --token=FILE --teams=FILE --profile=DIR --shots=DIR --out=FILE
//                  [--backend=box|browser] [--games=1] [--turns=60] [--pick=last] [--height=1000] [--at=1,2,4,7,11,16]
//                  [--scene=trap --trap=FILE] [--scene=views] [--scene=forfeit] [--scene=home] [--pair=FILE --case=NAME] [--shot=WORDS_WITH_UNDERSCORES] [--rqid=plain]
// The battles are played BY THE HARNESS, as a person would: it reads the panel's first pick and sends that choice through
// the page's own client. The add-on itself must never send one: every /choose frame on the socket is counted against
// the harness's own sends. Each decision is checked for numbers, timed, and some are photographed. STANDING, at every
// decision and at each late-game window size: the panel's box meets neither the battle picture nor its controls (`.battle`
// and `.battle-controls` of the battle's room, as either client lays them out), nor another add-on's panel beside it.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import zlib from 'node:zlib';
import { battleOn, battleRooms, browser, challenge, choose, configure, focusRoom, onButtons, outlineProblems, panel, showdown, sleep, startBot, until } from './lib.mjs';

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
	// what the panel must never stand on: the battle picture and its controls, measured where the client put them, and
	// another add-on's panel (Showdex names its own so). Worked out here, not asked of the panel.
	const rect = (e) => {
		const q = e.getBoundingClientRect();
		return { left: q.left, top: q.top, right: q.right, bottom: q.bottom, w: q.width, h: q.height };
	};
	const meets = (q) => q.w > 0 && q.h > 0 && q.left < box.right && box.left < q.right && q.top < box.bottom && box.top < q.bottom;
	const roomEl = document.getElementById(`room-${el.dataset.room}`);
	const blocks = roomEl ? [...roomEl.querySelectorAll('.battle, .battle-controls')].map((e) => ({ what: e.classList.contains('battle') ? 'the battle' : 'the battle\'s controls', ...rect(e) })).filter((q) => q.w > 0) : [];
	const others = [...document.querySelectorAll('[class*="showdex" i], [id*="showdex" i], [class*="calcdex" i], [id*="calcdex" i]')].filter((e) => !(roomEl && e.contains(roomEl))).map(rect)
		.filter((q) => q.w >= 200 && q.h >= 200 && q.right > 0 && q.left < innerWidth && q.bottom > 56 && q.top < innerHeight);
	return {
		cols: Number(el.dataset.cols), min: el.classList.contains('min'), blocks: blocks.length, beside: others.length,
		covers: [...blocks.filter(meets).map((q) => q.what), ...(others.some(meets) ? ['another add-on\'s panel'] : [])],
		// (how much is free between the battle's right edge plus 8 and the window's edge less 12: 700 or more is two columns)
		free: blocks.length ? Math.round(innerWidth - 12 - Math.max(...blocks.map((q) => q.right)) - 8) : null,
		// (with a side room open beside the battle's room, the Lobby: how much of it is free for the panel, from the battle
		// log's right edge plus 8; the panel stands there, in two columns from 700 px, in one from 280, and leaves the log free)
		over: (() => {
			if (!roomEl) return null;
			const mine = rect(roomEl);
			const side = [...document.querySelectorAll('.ps-room')].filter((e) => e !== roomEl && e.offsetParent !== null).map(rect).some((q) => q.w >= 100 && q.left >= mine.right - 2);
			return side && mine.right < innerWidth - 100 ? Math.round(innerWidth - 12 - mine.right - 8) : null;
		})(),
		onLog: roomEl && roomEl.querySelector('.battle-log') ? meets(rect(roomEl.querySelector('.battle-log'))) : false,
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

/** A battle's saved game, read on the box as its tools read it: its marks, how it ended, and the forfeits the page sent. */
const saved = (room) => {
	const file = execFileSync(process.env.PY || 'python3', ['-m', 'main.assist', 'game', room, '--server', `localhost:${o.port}`], { encoding: 'utf8' }).trim().split('\n').at(-1);
	const raw = fs.readFileSync(file);
	const events = (file.endsWith('.gz') ? zlib.gunzipSync(raw) : raw).toString('utf8').split('\n').filter(Boolean).map((ln) => JSON.parse(ln)).filter((e) => e.k);
	return { marks: events.filter((e) => e.k === 'mark').map((e) => ({ on: e.on, state: e.state, set: e.set, by: e.by, offered: e.offered, turn: e.turn, win: e.win === null || e.win === undefined ? e.win : 'a number' })),
		end: events.filter((e) => e.k === 'end').map((e) => [e.result, e.how, e.by]), forfeits: events.filter((e) => e.k === 'out' && e.text.startsWith('/forfeit')).length };
};

/**
 * The HOME panel in parts (null while the battle panel, or nothing, is drawn), and what it must never cover: the
 * Battle button, the format picker and the team picker. Those three are found HERE, by what a person sees and by the
 * form's own field names, not by the classes the add-on looks for: the button that says "Battle!", and the buttons
 * named `format` and `team`. `covers`: which of them the panel's box meets; `onTop`: which of them, where they are in
 * the window, have the panel as the topmost thing at a corner or in the middle.
 */
const homeLook = (p) => p.evaluate(() => {
	const host = document.getElementById('gen3ai-panel');
	const r = host?.shadowRoot;
	const el = r?.querySelector('.p');
	if (!el || el.dataset.home !== '1') return null;
	const box = el.getBoundingClientRect();
	const hidden = getComputedStyle(el).display === 'none' || host.style.display === 'none';
	const seen = (e) => e.getClientRects().length > 0 && !e.closest('.ps-popup');
	const never = [...[...document.querySelectorAll('button')].filter((e) => seen(e) && /^Battle!/.test(e.textContent.trim())).map((e) => ['the Battle button', e]),
		...[...document.querySelectorAll('button[name=format]')].filter(seen).map((e) => ['the format picker', e]),
		...[...document.querySelectorAll('button[name=team]')].filter(seen).map((e) => ['the team picker', e])].map(([what, e]) => {
		const q = e.getBoundingClientRect();
		const points = [[q.left + 2, q.top + 2], [q.right - 2, q.top + 2], [q.left + 2, q.bottom - 2], [q.right - 2, q.bottom - 2], [(q.left + q.right) / 2, (q.top + q.bottom) / 2]]
			.filter(([x, y]) => x >= 0 && y >= 0 && x < innerWidth && y < innerHeight);
		return { what, left: Math.round(q.left), top: Math.round(q.top), right: Math.round(q.right), bottom: Math.round(q.bottom), inWindow: points.length,
			meets: !hidden && q.left < box.right && box.left < q.right && q.top < box.bottom && box.top < q.bottom, under: points.some(([x, y]) => document.elementFromPoint(x, y) === host) };
	});
	return { tone: el.dataset.tone, min: el.classList.contains('min'), forced: el.dataset.forced === '1', hidden, title: r.querySelector('.bar b')?.textContent, bar: r.querySelector('.bar .turn')?.textContent,
		line: r.querySelector('.hl .say')?.textContent ?? null, age: r.querySelector('.hl .dim')?.textContent ?? null,
		items: Object.fromEntries([...r.querySelectorAll('.it')].map((x) => [x.dataset.key, [x.className.replace('it ', ''), x.querySelector('.w').textContent]])),
		last: r.querySelector('.lg')?.innerText.replace(/\s+/g, ' ') ?? null, buttons: [...r.querySelectorAll('.lg button')].map((x) => x.textContent.trim()),
		z: getComputedStyle(el).zIndex, font: getComputedStyle(el).fontFamily, background: getComputedStyle(el).backgroundColor,
		onTop: hidden || [[box.left + 12, box.top + 12], [box.right - 12, box.top + 12], [(box.left + box.right) / 2, (box.top + box.bottom) / 2]].every(([x, y]) => document.elementFromPoint(x, y) === host),
		box: { left: Math.round(box.left), top: Math.round(box.top), right: Math.round(box.right), bottom: Math.round(box.bottom) }, window: [innerWidth, innerHeight],
		inside: hidden || (box.left >= 0 && box.top >= 0 && box.right <= innerWidth && box.bottom <= innerHeight),
		never: never.map(({ what, left, top, right, bottom, inWindow }) => ({ what, left, top, right, bottom, inWindow })), covers: never.filter((q) => q.meets || q.under).map((q) => q.what) };
});
/** A press on something in the home panel, as a person presses it. */
const pressHome = (p, sel, label = null) => p.evaluate(({ s, t }) => {
	const r = document.getElementById('gen3ai-panel').shadowRoot;
	const b = [...r.querySelectorAll(s)].find((x) => t === null || x.textContent.trim() === t);
	if (!b) throw new Error(`nothing to press: ${s} ${t ?? ''}`);
	b.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, composed: true }));
}, { s: sel, t: label });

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
			covers: [...new Set([first, open, after].flatMap((x) => x?.covers || []))], columns: [first.cols, after.cols],
			before: { id: first.id, switches: first.tokens.filter((t) => t.startsWith('switch')).length, picks: first.tokens.length },
			sentByTheAddOn: frames.filter((f) => f.includes(`${room}|/choose `)).length - 2,       // the harness sent two choices: the switch and the move
			after: after.timeout ? { timeout: after.timeout, text: (after.text || '').replace(/\s+/g, ' ').slice(0, 300) } : { id: after.id, switches: 0, picks: after.tokens.length, sameDecision: after.id === first.id },
			next: next?.timeout ? { timeout: next.timeout } : next ? { id: next.id, bad: BAD.test(next.text) } : null, pageErrors: errors.slice(0, 3) };
		r.ok = !!refusal && q1.maybeTrapped && !q1.trapped && q2?.trapped && !after.timeout && !!next && !next.timeout && !next.bad && !errors.length && r.sentByTheAddOn === 0
			&& marked.said && marked.tag && marked.below && marked.moveFirst && r.saidCertain && !r.chosenAfterRefusal && !r.covers.length;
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
		// (and our own panel does not stand on the popup: wherever the two meet, the popup is the one on top, so every
		// button of it can be read and pressed; the corners and the middle of each of its buttons are looked at)
		const pop = el.getBoundingClientRect();
		const covered = [...el.querySelectorAll('button')].some((b) => {
			const r = b.getBoundingClientRect();
			return [[r.left + 2, r.top + 2], [r.right - 2, r.bottom - 2], [(r.left + r.right) / 2, (r.top + r.bottom) / 2]].some(([x, y]) => !el.contains(document.elementFromPoint(x, y)));
		});
		return { ours: ours ? ours.textContent : null, own: own.map((b) => b.textContent.trim()), below: !!ours && !!theirs && at.top >= theirs.bottom, note: el.querySelector('[data-gen3ai=leave] small')?.textContent || null,
			underOurPanel: covered, at: [pop.left, pop.top, pop.right, pop.bottom].map(Math.round) };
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
	// (the older client closes the battle's room with the forfeit: the home panel is back, and the game that was left is
	// its last game. The newer client's plain Forfeit leaves the room open: the battle panel, after the game.)
	const lobby = await homeLook(p);
	const stayed = lobby ? null : await look(p);
	await p.screenshot({ path: `${o.shots}/forfeit_marked.png` });
	out.steps.one = { room: g.room, popup: pop, afterScript, forfeits: forfeits(g.room), saved: saved(g.room), panelAfterIs: lobby ? 'home' : 'battle',
		panelAfter: lobby ? lobby.last || '' : (stayed?.text || '').replace(/\s+/g, ' ').slice(0, 200) };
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
	const text = async () => ((await look(p))?.text || '').replace(/\s+/g, ' ');
	const marked = await until(async () => /Marked inconclusive/.test(await text()) && (await text()), 8000, 'the mark to be said').catch(() => false);
	await sleep(1500);
	const set = saved(g.room);
	await press('Remove the mark');
	const unmarked = await until(async () => /mark it inconclusive/.test(await text()) && (await text()), 8000, 'the mark to go').catch(() => false);
	await sleep(1500);
	// a game marked inconclusive was left, not lost: no winner's line while the mark is on, and it is back when the mark is off
	const ending = /\bwon\.|You forfeited this battle\./;
	out.steps.wording = { before: (ending.exec((after?.text || '').replace(/\s+/g, ' ')) || [null])[0], marked: /You left this battle\./.test(marked || '') && !ending.test(marked || ''),
		removed: (ending.exec(unmarked || '') || [null])[0] };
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
	out.steps.two = { rooms: [a.room, b2.room], offered: !!pop.ours, popup: pop, forfeits: [forfeits(a.room), forfeits(b2.room)], firstStillOn: stillOn, saved: [saved(a.room), saved(b2.room)] };
	a.bot.stop();
	b2.bot.stop();

	if (process.env.ASSIST_BESIDE) out.beside = { addOns: b.beside, onThePage: await beside(p) };
	const one = out.steps.one;
	const two = out.steps.two;
	const pl = out.steps.plain;
	const mark = (m, want) => Object.entries(want).every(([k, v]) => m && m[k] === v);
	out.pageErrors = p.errors.filter((e) => !/AbortError: The play|NotAllowedError|NotSupportedError/.test(e)).slice(0, 3);
	out.ok = !out.pageErrors.length
		&& one.popup.ours === 'Forfeit, mark inconclusive' && one.popup.below && !one.popup.underOurPanel && !two.popup.underOurPanel && one.afterScript.popupStillThere && one.afterScript.forfeits === 0 && one.forfeits === 1
		&& mark(one.saved.marks[0], { on: 'leave', state: 'intent', win: 'a number' }) && mark(one.saved.marks[1], { on: 'game', set: true, by: 'leave' }) && one.saved.marks.length === 2
		&& JSON.stringify(one.saved.end) === JSON.stringify([['loss', 'forfeit', 'us']])
		&& pl.panelOffers && pl.forfeits === 1 && pl.plain.marks.length === 0 && JSON.stringify(pl.plain.end) === JSON.stringify([['loss', 'forfeit', 'us']]) && pl.marked
		&& mark(pl.set.marks.at(-1), { on: 'game', set: true, by: 'panel', offered: 'forfeit' }) && mark(pl.removed.marks.at(-1), { on: 'game', set: false, by: 'panel' })
		&& two.offered && two.forfeits[0] === 0 && two.forfeits[1] === 1 && two.firstStillOn && two.saved[0].marks.length === 0 && two.saved[0].end.length === 0
		&& mark(two.saved[1].marks[0], { on: 'leave', state: 'intent' }) && mark(two.saved[1].marks[1], { on: 'game', set: true, by: 'leave' }) && JSON.stringify(two.saved[1].end) === JSON.stringify([['loss', 'forfeit', 'us']])
		&& /Marked inconclusive: neither a win nor a loss\. Remove the mark/.test(one.panelAfter) && !/won\./.test(one.panelAfter)
		&& (one.panelAfterIs === 'home' ? /^Last game: lost, you forfeited/.test(one.panelAfter) : /You left this battle\./.test(one.panelAfter))
		&& !!out.steps.wording.before && out.steps.wording.marked && out.steps.wording.removed === out.steps.wording.before;
	say(out);
	await b.close();
	process.exit(out.ok ? 0 : 1);
}

// SCENE home (--scene=home): the panel on the client's HOME screen, on either client. "Ready" from real checks against
// this run's own service; at three window sizes the panel meets none of the Battle button, the format picker and the
// team picker (and at a fourth, narrow and scrolled, where the top right is taken, it has moved); a wrong token typed
// into the add-on's settings page gives its own line, and the right one turns the panel green again with no reload of
// the Showdown page; a battle starts and the battle panel is there; after the game (forfeited through the client's
// own popup, the room closed) the home panel is back with the last game, and sets and removes the mark: at once, after
// the add-on's core restarted, and after a reload of the page; the saved game is read on the box each time. Last, the
// add-on is reloaded under the page, which then says by itself "reload this page".
if (o.scene === 'home') {
	const out = { scenario: 'home', client: p.client, backend: BACKEND, version, steps: {}, problems: [] };
	const token = fs.readFileSync(o.token, 'utf8').trim();
	let loads = 0;
	p.on('load', () => loads++);
	const shot = (name) => p.screenshot({ path: `${o.shots}/home_${p.client}_${name}.png` });
	const homeIs = (test, what, ms = 30000) => until(async () => {
		const x = await homeLook(p);
		return x && test(x) && x;
	}, ms, what).catch(async (e) => {
		out.problems.push(`${e.message}: ${JSON.stringify(await homeLook(p))}`);
		return (await homeLook(p)) || {};
	});
	const toHome = () => p.evaluate(() => (window.app || window.PS).focusRoom(''));
	const brief = (x) => ({ tone: x.tone, line: x.line, min: x.min, forced: x.forced, hidden: x.hidden, box: x.box, never: x.never, covers: x.covers, inside: x.inside });

	// 1. On the home screen: "Ready", every item a tick, from real checks.
	await toHome();
	await homeIs((x) => x.tone === 'ok' && x.line === 'Ready', 'the home panel to say Ready');
	// (once the client has finished laying its home screen out: while it connects, the older one has a "Join lobby
	// chat" button at the top right, which the panel keeps clear of as it does of the Battle button)
	await sleep(1500);
	const ready = await homeIs((x) => x.tone === 'ok' && x.line === 'Ready', 'the home panel to say Ready');
	await shot('1_ready');
	await pressHome(p, '.hl');
	const open = await homeIs((x) => Object.keys(x.items).length === 5, 'the details to open', 5000);
	await shot('2_details');
	out.steps.ready = { ...brief(ready), title: ready.title, age: ready.age, z: ready.z, items: open.items };
	const it = open.items || {};
	if (ready.title !== `gen3ai ${version}`) out.problems.push(`the title bar says ${ready.title}`);
	if (ready.z !== '19') out.problems.push(`the panel's z-index is ${ready.z}: it must lie below the client's popups (20) and above another add-on's page (Showdex's: 15)`);
	// (and it is what is on top where it stands: beside Showdex its home page lay over the panel, washed out and out of reach)
	if (!ready.onTop) out.problems.push('the home panel is not what is on top where it stands');
	if (!(it.page?.[0] === 'ok' && it.box?.[0] === 'ok' && it.model?.[0] === 'ok' && it.save?.[0] === 'ok' && it.halt?.[0] === 'ok')) out.problems.push(`not every item is a tick: ${JSON.stringify(it)}`);
	if (!it.box?.[1].includes(o.url) || !it.save?.[1].includes(o.url)) out.problems.push(`the box or the save route that was checked is not this run's service: ${JSON.stringify([it.box, it.save])}`);
	if (!/checked (just now|\d+ s ago)/.test(it.box?.[1] || '')) out.problems.push('a tick without its age');
	await pressHome(p, '.hl');
	await homeIs((x) => Object.keys(x.items).length === 0, 'the details to close', 5000);

	// 1b. The "–" shrinks it to its bar, which still says "Ready" (kept); dragged by its title bar it stays where it was
	// put (kept), and a double click puts it back; dropped on the Battle button it is not left there.
	const stored = () => p.evaluate(() => [localStorage.getItem('gen3ai-home-min'), localStorage.getItem('gen3ai-home-at')]);
	await pressHome(p, '.bar button');
	const small = await homeIs((x) => x.min && !x.forced, 'the bar alone', 5000);
	await shot('2b_bar');
	const keptMin = (await stored())[0];
	await pressHome(p, '.bar button');
	const big = await homeIs((x) => !x.min, 'the panel to open again', 5000);
	const grab = async (to) => {
		const x = await homeLook(p);
		await p.mouse.move(x.box.left + 60, x.box.top + 14);
		await p.mouse.down();
		await p.mouse.move(to[0], to[1], { steps: 8 });
		await p.mouse.up();
		await sleep(700);
		return (await homeLook(p)) || {};
	};
	const moved = await grab([760, 514]);
	const keptAt = (await stored())[1];
	await p.mouse.dblclick(moved.box.left + 60, moved.box.top + 14);
	await sleep(700);
	const putBack = (await homeLook(p)) || {};
	const battleButton = ready.never.find((q) => q.what === 'the Battle button');
	const dropped = await grab([battleButton.left + 100, battleButton.top + 20]);
	out.steps.handle = { bar: { min: small.min, says: small.bar, width: small.box && small.box.right - small.box.left, kept: keptMin }, open: !big.min, moved: moved.box, keptAt, putBack: putBack.box,
		droppedOnTheBattleButton: { box: dropped.box, covers: dropped.covers, kept: (await stored())[1] } };
	if (!small.min || small.bar !== 'Ready' || keptMin !== '1' || big.min !== false) out.problems.push(`shrinking the home panel: ${JSON.stringify(out.steps.handle.bar)}`);
	if (moved.box?.left !== 700 || moved.box?.top !== 500 || !keptAt) out.problems.push(`dragging the home panel: ${JSON.stringify([moved.box, keptAt])}`);
	if (putBack.box?.left !== ready.box.left || putBack.box?.top !== ready.box.top) out.problems.push(`a double click did not put the home panel back: ${JSON.stringify(putBack.box)}`);
	if (dropped.covers?.length || dropped.box?.left !== ready.box.left || dropped.box?.top !== ready.box.top || (await stored())[1]) out.problems.push(`dropped on the Battle button, the home panel is at ${JSON.stringify(dropped.box)}`);

	// 2. At each size the panel meets none of the three, with the menu where the client puts it and scrolled into view.
	out.steps.sizes = {};
	for (const [name, width, height] of [['1500x900', 1500, 900], ['1000x600', 1000, 600], ['700', 700, 900], ['560_scrolled', 560, 800]]) {
		await p.setViewportSize({ width, height });
		await toHome();
		await sleep(900);
		const first = await homeLook(p);
		// (the same with the menu scrolled so that the Battle button is in the window, as a person scrolls to press it)
		await p.evaluate((top) => {
			const b = [...document.querySelectorAll('button')].find((e) => e.getClientRects().length && /^Battle!/.test(e.textContent.trim()));
			b?.scrollIntoView({ block: top ? 'start' : 'center' });
		}, name === '560_scrolled');
		await sleep(900);
		const scrolled = await homeLook(p);
		await shot(`3_${name}`);
		out.steps.sizes[name] = { first: first && brief(first), scrolled: scrolled && brief(scrolled) };
		for (const [when, x] of [['', first], [' scrolled', scrolled]]) {
			if (!x) out.problems.push(`${name}${when}: no home panel`);
			else if (x.never.length < 3) out.problems.push(`${name}${when}: the Battle button and the two pickers were not all found on the page (${x.never.map((q) => q.what)})`);
			else if (x.covers.length) out.problems.push(`${name}${when}: the panel covers ${x.covers.join(' and ')}`);
			else if (!x.inside) out.problems.push(`${name}${when}: the panel is not inside the window`);
			else if (x.hidden) out.problems.push(`${name}${when}: the panel is not drawn at all`);
			else if (name !== '560_scrolled' && (x.min || x.line !== 'Ready')) out.problems.push(`${name}${when}: the panel is shrunk or does not say Ready (${x.line})`);
		}
		// the three required sizes: top right, as the battle panel; the narrow scrolled one: the top right is taken, so it moved
		if (name !== '560_scrolled' && first && first.box.top !== 56) out.problems.push(`${name}: the panel is not at the top right (top ${first.box.top})`);
		if (name === '560_scrolled' && scrolled && scrolled.box.top === 56 && !scrolled.min) out.problems.push('560 scrolled: the panel stayed at the top right though the menu is there');
	}
	await p.setViewportSize({ width: 1500, height: Number(o.height || 1000) });
	await toHome();
	await sleep(600);

	// 3. A wrong token typed into the settings page: its own line. The right one: green again, and the Showdown page was never reloaded.
	const typeToken = async (t) => {
		await cfg.page.fill('#token', t);
		await cfg.page.click('#box button');
	};
	const before = loads;
	await typeToken(`${token.slice(0, -4)}oops`);
	const wrong = await homeIs((x) => x.tone === 'bad' && /refused the token/.test(x.line || ''), 'the line about the token');
	await shot('4_wrong_token');
	await typeToken(token);
	const again = await homeIs((x) => x.tone === 'ok' && x.line === 'Ready', 'Ready again after the right token');
	await shot('5_ready_again');
	out.steps.token = { wrong: wrong.line, again: again.line, pageLoads: loads - before };
	if (wrong.line !== `The box at ${o.url} refused the token: copy the token again into the add-on's settings.`) out.problems.push(`the wrong token's line: ${wrong.line}`);
	if (loads !== before) out.problems.push('the Showdown page was reloaded between the wrong token and Ready');

	// 4. A battle starts: the battle panel takes over by itself.
	const bot = await startBot({ port: o.port, name: `hbot${tag}`, games: 1, seed: 1 });
	const rooms = await battleRooms(p);
	await challenge(p, { opponent: `hbot${tag}`, team: teams[1 % teams.length] });
	const room = await until(async () => (await battleRooms(p)).find((r) => !rooms.includes(r)), 60000, 'a battle to start');
	let last = null;
	const advice = () => until(async () => {
		await focusRoom(p, room);
		const x = await look(p);
		return x && x.room === room && x.id && x.id !== last && x.rows > 0 && x;
	}, 120000, `advice in ${room}`);
	let v = await advice();
	await shot('6_battle');
	out.steps.battle = { room, panel: { room: v.room, cols: v.cols, picks: v.rows, covers: v.covers }, homeGone: (await homeLook(p)) === null };
	if (!out.steps.battle.homeGone || v.covers.length) out.problems.push('the battle panel did not take over cleanly');
	for (let i = 0; i < 2; i++) {
		last = v.id;
		await choose(p, room, v.tokens[0]);
		v = await advice();
	}
	// with the battle being played and the HOME tab in front (a window too narrow for both: the battle's room is not on
	// screen): the battle keeps the panel, as a battle in another tab of the client does
	await p.setViewportSize({ width: 700, height: 900 });
	await toHome();
	await sleep(900);
	const away = await look(p);
	const roomShown = await p.evaluate((r) => !!document.getElementById(`room-${r}`)?.getClientRects().length, room);
	await shot('6b_battle_in_another_tab');
	out.steps.battle.keptWhileHomeInFront = { home: (await homeLook(p)) !== null, room: away?.room, roomOnScreen: roomShown };
	if (out.steps.battle.keptWhileHomeInFront.home || away?.room !== room || roomShown) out.problems.push(`a battle being played lost the panel to the home panel, or its room was still on screen: ${JSON.stringify(out.steps.battle.keptWhileHomeInFront)}`);
	await p.setViewportSize({ width: 1500, height: Number(o.height || 1000) });
	await focusRoom(p, room);
	await sleep(600);

	// 5. The game is forfeited through the client's own popup, the room closed with it: the home panel is back, with the last game.
	await p.click(`button[name=closeRoom][value="${room}"]`);
	await until(() => p.evaluate(() => [...document.querySelectorAll('.ps-popup')].some((x) => /Forfeiting makes you lose the battle/.test(x.textContent))), 10000, 'the client\'s forfeit popup');
	await p.click(p.client === 'newer' ? '.ps-popup button[data-cmd="/closeand /inopener /closeand /forfeit"]' : '.ps-popup form button[type=submit]');
	await until(() => frames.some((f) => f.includes(`${room}|/forfeit`)), 10000, 'the forfeit to be sent');
	await toHome();
	const back = await homeIs((x) => /^Last game: lost, you forfeited/.test(x.last || '') && /Saved on the box/.test(x.last), 'the home panel with the last game', 40000);
	await shot('7_last_game');
	const plain = saved(room);
	const marks = () => saved(room).marks.filter((m) => m.on === 'game').map((m) => [m.set, m.by, m.offered]);
	const setAndRemove = async (when) => {
		await pressHome(p, '.lg button', 'mark it inconclusive');
		const on = await homeIs((x) => /Marked inconclusive: neither a win nor a loss\. Remove the mark/.test(x.last || ''), `the mark to be said (${when})`, 10000);
		await sleep(1500);
		await shot(`8_marked_${when}`);
		const set = marks();
		await pressHome(p, '.lg button', 'Remove the mark');
		await homeIs((x) => /mark it inconclusive/.test(x.last || '') && !/Marked inconclusive/.test(x.last), `the mark to go (${when})`, 10000);
		await sleep(1500);
		// (by now the box has taken both pieces, and the panel says so)
		const off = (await homeLook(p)) || {};
		return { marked: on.last, set, unmarked: off.last, removed: marks(), saved: /Saved on the box/.test(off.last || '') };
	};
	out.steps.last = { panel: back.last, buttons: back.buttons, tone: back.tone, line: back.line, plain, first: await setAndRemove('first') };
	bot.stop();

	// 6. The add-on's core restarts under the page (nothing of the game is in its memory any more; the page says the
	// whole battle to it again). No reload: the last game is read from the store, and its mark is chained on the pieces
	// the box holds.
	let sw = null;
	for (const w of b.ctx.serviceWorkers()) if (/^gen3ai/.test(await w.evaluate(() => chrome.runtime.getManifest().name).catch(() => ''))) sw = w;
	const closed = await sw.evaluate(() => chrome.offscreen.closeDocument().then(() => true, (e) => String(e)));
	await sleep(1500);
	await homeIs((x) => x.tone === 'ok' && /^Last game: lost, you forfeited/.test(x.last || '') && /mark it inconclusive/.test(x.last), 'the home panel after the core restarted', 60000);
	await shot('9_after_restart');
	out.steps.last.restarted = { coreClosed: closed, ...(await setAndRemove('restarted')) };

	// 7. The page is reloaded: the last game is still there, and its mark can be set and removed.
	await p.reload({ waitUntil: 'domcontentloaded' });
	await homeIs((x) => x.tone === 'ok' && /^Last game: lost, you forfeited/.test(x.last || ''), 'the home panel after a reload', 60000);
	await shot('10_after_reload');
	out.steps.last.reloaded = await setAndRemove('reloaded');

	// 8. The add-on is reloaded under the page, as an update does: the page says so by itself, without the core.
	await sw.evaluate(() => chrome.runtime.reload()).catch(() => {});
	const stale = await homeIs((x) => x.tone === 'bad' && /reload this page/.test(x.line || ''), 'the page to say that the add-on was updated', 30000);
	await shot('11_addon_updated');
	out.steps.updated = { line: stale.line, items: stale.items };

	const f = out.steps.last;
	const same = (a, want) => JSON.stringify(a) === JSON.stringify(want);
	const T = [true, 'panel', 'forfeit'];
	const F = [false, 'panel', 'forfeit'];
	if (!same(plain.end, [['loss', 'forfeit', 'us']]) || plain.marks.length) out.problems.push(`the plain forfeit's saved game: ${JSON.stringify(plain)}`);
	if (!same(f.buttons, ['mark it inconclusive'])) out.problems.push(`the last game offers ${JSON.stringify(f.buttons)}`);
	if (f.tone !== 'ok' || f.line !== 'Ready') out.problems.push(`after the game the home panel says ${f.line}`);
	if (!same(f.first.set, [T]) || !same(f.first.removed, [T, F]) || !f.first.saved) out.problems.push(`set and removed on the home screen: ${JSON.stringify(f.first)}`);
	if (f.restarted.coreClosed !== true || !same(f.restarted.set, [T, F, T]) || !same(f.restarted.removed, [T, F, T, F]) || !f.restarted.saved) out.problems.push(`set and removed after the core restarted: ${JSON.stringify(f.restarted)}`);
	if (!same(f.reloaded.set, [T, F, T, F, T]) || !same(f.reloaded.removed, [T, F, T, F, T, F]) || !f.reloaded.saved) out.problems.push(`set and removed after a reload: ${JSON.stringify(f.reloaded)}`);
	if (stale.line !== 'The add-on was updated: reload this page.') out.problems.push(`a page whose add-on was updated says: ${stale.line}`);
	// the add-on sent nothing to Showdown: the choices on the socket are the harness's two, and the one forfeit is the client's own
	out.sent = { choices: frames.filter((x) => x.includes(`${room}|/choose `)).length, forfeits: frames.filter((x) => x.includes(`${room}|/forfeit`)).length };
	if (out.sent.choices !== 2 || out.sent.forfeits !== 1) out.problems.push(`on the socket: ${JSON.stringify(out.sent)}`);
	out.pageErrors = p.errors.filter((e) => !/AbortError: The play|NotAllowedError|NotSupportedError/.test(e)).slice(0, 3);
	out.ok = !out.problems.length && !out.pageErrors.length;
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
		// STANDING: the panel stands beside the battle, never on it or on its controls (nor on another add-on's panel); it
		// is open; with a side room open it stands over that, off the battle log, in two columns where 700 px are free
		// there and in one from 280; else two columns where 700 px are free beside the battle and one where they are not
		// (with another add-on's panel beside it, whichever fits); and our pick and their expected action are on screen
		// without scrolling
		const wantCols = (x) => (x.over >= 700 ? 2 : x.over >= 280 ? 1 : x.free >= 700 ? 2 : 1);
		const bad = (x) => (x.blocks < 2 ? 'the battle and its controls were not found on the page' : x.covers.length ? `the panel covers ${x.covers.join(' and ')}`
			: x.min ? 'the panel is shrunk to its title bar' : !x.beside && x.cols !== wantCols(x) ? `${x.cols} column(s) with ${x.free}px free beside the battle and ${x.over ?? 'no'} px over a side room`
			: !x.beside && x.over >= 280 && x.onLog ? `the panel is on the battle log though ${x.over}px are free over the side room`
				: (x.cols === 2 ? x.width !== 700 : x.width > 350 || x.width < 280) ? `the panel is ${x.width}px wide with ${x.cols} column(s)`
					: !x.now ? 'no pinned part' : !x.now.fits ? `the pinned part does not fit (${x.now.height} of ${x.now.window}px)` : x.now.picks < 1 ? 'no pick in the pinned part'
			: !forced && x.now.theirs < 1 ? 'no expected action in the pinned part' : null);
		game.columns ??= {};
		game.columns[v.cols] = (game.columns[v.cols] || 0) + 1;
		if (bad(v)) game.problems.push(`decision ${n}: ${bad(v)}`);
		if (v.percentInTeam) game.problems.push(`decision ${n}: a percentage in "Their team"`);
		game.pinned = Math.max(game.pinned || 0, v.now?.height || 0);
		game.seen = Math.max(game.seen || 0, v.seen);
		// late in a game (most of their team seen, a set open): the same on a short window and zoomed in. A zoom of 125% or
		// 150% is, for the page, a window that many CSS pixels smaller.
		if (!forced && !game.late && v.open >= 1 && (v.seen >= 6 || (v.seen >= 5 && n >= Number(o.lateBy || 22)))) {
			game.late = { decision: n, seen: v.seen, sizes: {} };
			// (`wide` and `mid` are the owner's own windows: about 2560 and about 1536 px with the Lobby open. At 2560 the panel
			// is two columns over the Lobby: the one size here at which a real client shows two columns)
			for (const [name, width, height] of [['100', 1500, 900], ['tall', 1500, 1392], ['wide', 2560, 1392], ['mid', 1536, 835], ['125', 1200, 720], ['150', 1000, 600], ['short', 1500, 560], ['150short', 1000, 440]]) {
				await p.setViewportSize({ width, height });
				await sleep(600);
				const x = await look(p);
				game.late.sizes[name] = { ...x.now, columns: x.cols, width: x.width, free: x.free, beside: x.beside, problem: bad(x) };
				if (bad(x)) game.problems.push(`late, ${name}: ${bad(x)}`);
				// (the owner's windows, said outright: two columns over the Lobby at 2560, one at 1536, the log free in both)
				// (not beside another add-on's panel: there the panel takes the free stretch next to it, which may be the log's)
				if (!x.beside && ((name === 'wide' && x.cols !== 2) || (name === 'mid' && x.cols !== 1) || (['wide', 'mid'].includes(name) && x.onLog))) game.problems.push(`late, ${name}: ${x.cols} column(s), on the battle log: ${x.onLog}`);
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
		// STANDING: our first pick is ringed on the client's OWN button and the ranks are the panel's first picks (one advice,
		// one request); once the choice is made they are gone. The client's picture is brought to the present first: its
		// buttons come only when its animation of the turn is over.
		const up = await until(() => p.evaluate((r) => {
			const rm = (window.app || window.PS).rooms[r];
			rm.battle?.seekTurn?.(Infinity);
			return [...document.querySelectorAll(`#room-${r} .movemenu button, #room-${r} .switchmenu button`)].some((x) => x.getClientRects().length);
		}, room), 20000, 'the buttons', 100).catch(() => false);
		game.outline ??= { checked: 0, ringed: 0, ranks: 0, dashed: 0, noButtons: 0, spaced: 0 };
		if (!up) game.outline.noButtons++;
		else {
			let wrong = [];
			let drawn = null;
			await until(async () => {
				drawn = await onButtons(p, room);
				wrong = outlineProblems(drawn, v.tokens);
				return !wrong.length;
			}, 3000, 'the ring', 100).catch(() => {});
			game.outline.checked++;
			game.outline.ringed += drawn.rings.length;
			game.outline.spaced += drawn.space ? 1 : 0;
			game.outline.ranks += drawn.ranks.length;
			game.outline.dashed += drawn.rings.filter((q) => q.dashed).length;
			if (wrong.length) game.problems.push(`decision ${n}: on the client's buttons: ${wrong.join('; ')}`);
			if (n === 2 || (forced && game.forced === 1)) await p.screenshot({ path: `${o.shots}/buttons_${BACKEND}_g${g}_d${n}${forced ? '_forced' : ''}.png` });
		}
		// the person's move: the panel's first pick, sent through the page's own client
		const rqid = await p.evaluate((r) => (window.app || window.PS).rooms[r].request?.rqid ?? null, room);
		asked = Date.now();
		// (--pick=last plays the panel's last listed pick instead: a losing game, to see fainted Pokemon being replaced)
		const token = o.pick === 'last' && !forced ? v.tokens.at(-1) : v.tokens[0];
		await p.evaluate(({ r, t, q }) => (window.app || window.PS).send(`/choose ${t}${q === null ? '' : `|${q}`}`, r), { r: room, t: token, q: rqid });
		game.sent++;
		if (up) {
			await until(async () => {
				const x = await onButtons(p, room);
				return !x.rings.length && !x.ranks.length;
			}, 3000, 'the buttons to be clear', 60).catch(() => game.problems.push(`decision ${n}: our pick is still on the client's buttons after the choice`));
		}
	}
	bot.stop();
	const mine = frames.filter((f) => f.includes(`${room}|/choose `)).length;
	game.chooseFramesOnTheSocket = mine;
	game.realRequestIds = frames.filter((f) => f.includes(`${room}|/choose `) && REAL.test(f)).length;
	if (o.rqid !== 'plain' && game.realRequestIds !== mine) game.problems.push(`${mine - game.realRequestIds} of ${mine} choices left the page without the real site's form of request id`);
	if (game.outline && (game.outline.noButtons > game.decisions / 4 || game.outline.ringed < game.outline.checked / 2)) game.problems.push(`our pick was ringed at ${game.outline.ringed} of ${game.outline.checked} decisions looked at (${game.outline.noButtons} without the client's buttons)`);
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
