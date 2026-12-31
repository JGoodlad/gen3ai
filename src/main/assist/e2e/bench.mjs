// The test bench's browser half: the add-on AS PACKED (ASSIST_EXT = the unzipped zip), in a real Chromium, beside real
// battles on our own Showdown server against our own scripted opponent. Nobody else is played, and nothing is sent to
// the public server (its client page is loaded for its static files only, as in `lib.mjs`).
//   node bench.mjs --port=9741 --url=http://127.0.0.1:9381 --token=FILE --teams=FILE --profile=DIR --shots=DIR --out=FILE
//                  [--backend=box|browser] [--games=1] [--turns=60] [--pick=last] [--height=1000] [--at=1,2,4,7,11,16]
//                  [--scene=trap --trap=FILE] [--scene=views] [--scene=forfeit] [--scene=home] [--scene=lookback] [--pair=FILE --case=NAME] [--shot=WORDS_WITH_UNDERSCORES | --need=WORDS_WITH_UNDERSCORES] [--reach=replacement|nicknames|sets|late]
//                  [--rqid=plain] [--client=newer] [--scene=notsaved] [--scene=split] [--scene=marks]
//                  [--others=off]
// EVERY BENCH GAME IS A TEST GAME: our own server is not Showdown, so the add-on saves its games only with "save other games
// too", which `configure` switches on (`--others=off` leaves it off, as the `notsaved` scene does). They go to the service's
// folder for test games (GEN3AI_ASSIST_OTHER_GAMES_DIR), where the scenes read them back; nothing a bench plays may ever
// land in the owner's folder (GEN3AI_ASSIST_GAMES_DIR), which `run_all.sh` checks is empty at the end of a run.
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
		saving: [r.querySelector('.foot .sv')?.className.replace('sv ', '') || null, r.querySelector('.foot .sv')?.title || null, r.querySelector('.foot .sv')?.dataset.kind ?? null,
			r.querySelector('.foot .sv')?.textContent ?? null, r.querySelector('.foot .sv') ? getComputedStyle(r.querySelector('.foot .sv')).color : null],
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

/** A saved game's events, and whether its file is closed: the box packs `ID.jsonl` into `ID.jsonl.gz` when the game is
 *  over, which may happen between finding the name and reading it. */
const readGame = (file) => {
	const plain = file.replace(/\.gz$/, '');
	const over = file.endsWith('.gz') || !fs.existsSync(plain);
	let raw;
	try {
		raw = over ? zlib.gunzipSync(fs.readFileSync(`${plain}.gz`)) : fs.readFileSync(plain);
	} catch (e) {
		if (over || e.code !== 'ENOENT') throw e;
		return readGame(`${plain}.gz`);
	}
	return { over, events: raw.toString('utf8').split('\n').filter(Boolean).map((ln) => JSON.parse(ln)).filter((e) => e.k) };
};
const eventsIn = (file) => readGame(file).events;
/** A battle's saved game file, found on the box as its tools find it, in the TEST games' folder (a bench game is never the
 *  owner's). THIS run's game: our own server numbers its rooms from 1 each time it starts, so a folder kept from an earlier
 *  run may hold another game of the same room id, and a check read from that one would pass or fail for nothing. Throws when
 *  there is none that began since this scene did, or more than one. */
const SCENE_BEGAN = Date.now();
const gameFile = (room) => {
	const dir = process.env.GEN3AI_ASSIST_OTHER_GAMES_DIR;
	if (!dir) throw new Error('GEN3AI_ASSIST_OTHER_GAMES_DIR is not set: where the bench\'s test games are is not known');
	const all = execFileSync(process.env.PY || 'python3', ['-m', 'main.assist', 'game', room, '--server', `localhost:${o.port}`], { encoding: 'utf8', env: { ...process.env, GEN3AI_ASSIST_GAMES_DIR: dir } })
		.trim().split('\n').filter((f) => /\.jsonl(\.gz)?$/.test(f));
	// (for a moment a game's two files are both there)
	const each = [...new Map(all.map((f) => [f.replace(/\.gz$/, ''), f])).values()];
	const ours = each.filter((f) => eventsIn(f).find((e) => e.k === 'head')?.t >= SCENE_BEGAN);
	if (ours.length !== 1) throw new Error(`NOT REACHED: ${ours.length} saved games of ${room} began in this scene (${each.length} of that room id in the folder)`);
	return ours[0];
};
/** A battle's saved game, read on the box as its tools read it: its marks, how it ended, and the forfeits the page sent. */
const saved = (room) => {
	const events = eventsIn(gameFile(room));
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
const cfg = await configure(b, { url: o.url, token: fs.readFileSync(o.token, 'utf8').trim(), others: o.others !== 'off' });
if (!/^Connected/.test(cfg.status)) throw new Error(`settings: ${cfg.status}`);
await cfg.page.evaluate((v) => document.querySelector(`#b-${v}`).click(), BACKEND);
await sleep(500);
if (BACKEND === 'browser') await until(async () => /In this browser \(/.test(await cfg.page.textContent('#models')), 180000, 'the model to be downloaded');
const version = await cfg.page.evaluate(() => chrome.runtime.getManifest().version);
if (process.env.ASSIST_BESIDE && !b.beside) throw new Error('NOT REACHED: ASSIST_BESIDE names another add-on, and none was loaded beside ours');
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

// SCENE split (--scene=split, either client): your own ratio between the battle and its log, in the owner's window,
// every action a real mouse action (`split_scene.mjs` says what is held).
if (o.scene === 'split') {
	const { splitScene } = await import('./split_scene.mjs');
	let ok = false;
	try {
		ok = await splitScene({ b, p, o, cfg, teams, tag, version, look, say });
	} catch (e) {
		say({ scenario: 'split', client: p.client, ok: false, error: String(e.stack || e).slice(0, 800) });
	}
	await b.close();
	process.exit(ok ? 0 : 1);
}

// SCENE marks (--scene=marks, either client): "sure / unsure / testing" under the client's own buttons, by real mouse clicks
// (`marks_scene.mjs` says what is held).
if (o.scene === 'marks') {
	const { marksScene } = await import('./marks_scene.mjs');
	let ok = false;
	try {
		ok = await marksScene({ p, o, cfg, teams, tag, version, look, say, saved: (room) => eventsIn(gameFile(room)) });
	} catch (e) {
		say({ scenario: 'marks', client: p.client, ok: false, error: String(e.stack || e).slice(0, 800) });
	}
	await b.close();
	process.exit(ok ? 0 : 1);
}

// SCENE trap (--scene=trap --trap=FILE): our active is held by their ability (Magnet Pull on a Steel type, Arena Trap on a
// grounded one), which the request only hints at ("maybeTrapped"). The harness clicks a switch as a person would; the
// server refuses it and sends the request again, corrected. The add-on must give fresh advice for the same turn, with the
// switches gone: no stop, no halt, nothing left over from before. FILE: {case: {ours, theirs}} packed teams, leads first.
if (o.scene === 'trap') {
	const cases = JSON.parse(fs.readFileSync(o.trap));
	// (both abilities the scene is for: a file that lost one of them, or both, would pass with nothing looked at)
	for (const ability of ['magnetpull', 'arenatrap']) {
		if (Object.values(cases).some((c) => c.theirs.split(']')[0].split('|')[3].toLowerCase().replace(/[^a-z]/g, '') === ability)) continue;
		failed++;
		say({ scenario: 'trap', ok: false, problem: `NOT REACHED: no case of the file leads with ${ability}` });
	}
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
		// (and every such tag can be read to its last letter: none of it past the end of its row's name, or under it)
		marked.cut = await p.evaluate(() => [...document.getElementById('gen3ai-panel').shadowRoot.querySelectorAll('.tag.no')].filter((t) => {
			const [q, r] = [t, t.parentElement].map((e) => e.getBoundingClientRect());
			return t.scrollWidth > t.clientWidth || q.right > r.right + 0.5 || q.bottom > r.bottom + 0.5;
		}).map((t) => t.parentElement.textContent));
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
			&& marked.said && marked.tag && !marked.cut.length && marked.below && marked.moveFirst && r.saidCertain && !r.chosenAfterRefusal && !r.covers.length;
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
	const open = await homeIs((x) => Object.keys(x.items).length === 6, 'the details to open', 5000);
	await shot('2_details');
	out.steps.ready = { ...brief(ready), title: ready.title, age: ready.age, z: ready.z, items: open.items };
	const it = open.items || {};
	if (ready.title !== `gen3ai ${version}`) out.problems.push(`the title bar says ${ready.title}`);
	if (ready.z !== '19') out.problems.push(`the panel's z-index is ${ready.z}: it must lie below the client's popups (20) and above another add-on's page (Showdex's: 15)`);
	// (and it is what is on top where it stands: beside Showdex its home page lay over the panel, washed out and out of reach)
	if (!ready.onTop) out.problems.push('the home panel is not what is on top where it stands');
	if (!(it.page?.[0] === 'ok' && it.box?.[0] === 'ok' && it.model?.[0] === 'ok' && it.save?.[0] === 'ok' && it.halt?.[0] === 'ok')) out.problems.push(`not every item is a tick: ${JSON.stringify(it)}`);
	// (this page is not Showdown's: with "save other games too" its games are test games, said in grey, and never a fault)
	const host = `localhost--${o.port}.psim.us`;
	if (it.where?.[0] !== 'off' || it.where?.[1] !== `Games on this page are saved as test games, apart from yours (${host} is not one of Showdown's own): the box takes them, into its folder for test games`) out.problems.push(`the line about this page's games: ${JSON.stringify(it.where)}`);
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

	// 2b. THE TEAMBUILDER, with the side room open and then closed (the older client's then fills the window), its list, a new
	// team and the search for a Pokemon: the panel is on top of nothing one can press, type in or read there, and is still
	// drawn. What it must stay off is found HERE by the page's own controls, not by the numbers the add-on uses.
	out.steps.teambuilder = [];
	const team = () => p.evaluate(() => {
		const host = document.getElementById('gen3ai-panel');
		const el = host.shadowRoot.querySelector('.p');
		const b = el.getBoundingClientRect();
		const room = [...document.querySelectorAll('.ps-room')].find((e) => e.getClientRects().length && /team/.test(e.id));
		// (the controls by their boxes, everything else by its words: a row of the search is as wide as the window, its words are not)
		const things = room ? [...room.querySelectorAll('button, input, select, textarea')].filter((e) => e.getClientRects().length).map((e) => ({ e, q: e.getBoundingClientRect() })) : [];
		const walk = document.createTreeWalker(room || document.head, NodeFilter.SHOW_TEXT);
		const range = document.createRange();
		for (let n = walk.nextNode(); room && n; n = walk.nextNode()) {
			if (!n.nodeValue.trim()) continue;
			range.selectNodeContents(n);
			for (const q of range.getClientRects()) if (q.width > 0 && q.bottom > 0 && q.top < innerHeight) things.push({ e: n.parentElement, q });
		}
		const under = things.filter(({ q }) => q.left < b.right && b.left < q.right && q.top < b.bottom && b.top < q.bottom);
		return { room: room?.id ?? null, roomBox: room && [Math.round(room.getBoundingClientRect().left), Math.round(room.getBoundingClientRect().right)], things: things.length, covers: under.map(({ e }) => (e.textContent || e.name || e.className).trim().slice(0, 30)),
			drawn: getComputedStyle(el).display !== 'none' && host.style.display !== 'none', bar: el.classList.contains('min'), box: [Math.round(b.left), Math.round(b.top), Math.round(b.right), Math.round(b.bottom)] };
	});
	const press = (words) => p.evaluate((w) => {
		const q = [...document.querySelectorAll('.ps-room button')].find((x) => x.getClientRects().length && new RegExp(w, 'i').test(x.textContent));
		q?.click();
		return !!q;
	}, words);
	await p.evaluate(() => (window.app ? window.app.joinRoom('teambuilder') : window.PS.join('teambuilder')));
	for (const [step, words] of [['list', null], ['new team', '^\\s*New Team'], ['a Pokemon', 'Add Pok']]) {
		if (words && !(await press(words))) out.problems.push(`NOT REACHED: the teambuilder's "${step}" (no button says ${words})`);
		for (const [width, height] of [[1500, 900], [1000, 800], [900, 800]]) {
			await p.setViewportSize({ width, height });
			await sleep(900);
			const x = await team();
			out.steps.teambuilder.push({ step, width, ...x });
			if (!x.room || x.things < 5) out.problems.push(`NOT REACHED: the teambuilder at "${step}", ${width} wide (${JSON.stringify(x)})`);
			else if (x.covers.length || !x.drawn) out.problems.push(`the teambuilder at "${step}", ${width} wide: ${x.drawn ? `the panel covers ${x.covers.slice(0, 4)}` : 'the panel is not drawn'} (${x.box})`);
			await shot(`3b_teambuilder_${step.replace(/ /g, '_')}_${width}`);
		}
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
	if (!same(f.buttons, ['mark it inconclusive', 'Look back at it'])) out.problems.push(`the last game offers ${JSON.stringify(f.buttons)}`);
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

// SCENE lookback (--scene=lookback [--pair=FILE --case=frail] [--client=newer]): THE LOOK-BACK after a game, on either
// client. A game with real faints is played to its end by the panel's LAST pick (our Pokemon faint and are replaced; at
// least two replacements, else another game). Then, on the finished battle: the look-back is opened from the
// after-game panel; every choice is stepped through forward with the buttons and back with the arrow keys, and at each
// step the client's OWN "Turn N" badge shows the step's turn, or the panel says in words that it does not and why;
// "Next disagreement" and a click on the win line land on the right choice; the dot on the win line is dragged with the
// mouse and with a finger across several choices (the text follows, the picture only at a rest and at the letting go, the
// panel stands still, Escape puts it back; NOT REACHED when fewer than three were passed); the client's own replay control is used
// once and the panel follows; a reason is typed and read back from the saved game on the box; the battle's room is
// closed and the panel carries on alone with its one line; the page is reloaded and the look-back is opened from the
// Ready panel's last game (this browser's compact copy); a new battle starts while the dot is being dragged and the
// look-back closes by itself.
// THE PAGE SENDS NOTHING while looking back: its frames are counted in each stretch.
if (o.scene === 'lookback') {
	const out = { scenario: 'lookback', client: p.client, backend: BACKEND, version, steps: {}, problems: [] };
	const pair = o.pair ? JSON.parse(fs.readFileSync(o.pair))[o.case] : null;
	let shots = 0;
	const shot = async (name, clip = null) => p.screenshot({ path: `${o.shots}/lb_${p.client}_${String(++shots).padStart(2, '0')}_${name}.png`, ...(clip ? { clip } : {}) });
	const say1 = (what) => out.problems.push(what);
	/** The look-back as a person sees it (null while the panel is not in that mode). */
	const lb = () => p.evaluate(() => {
		const r = document.getElementById('gen3ai-panel')?.shadowRoot;
		const el = r?.querySelector('.p');
		if (!el || el.dataset.lookback !== '1') return null;
		const box = el.getBoundingClientRect();
		const q = (s) => r.querySelector(s);
		const blocks = [...document.querySelectorAll('[id^="room-battle-"]')].filter((e) => e.getClientRects().length).flatMap((e) => [...e.querySelectorAll('.battle, .battle-controls')])
			.map((e) => e.getBoundingClientRect()).filter((b) => b.width > 0 && b.height > 0);
		const now = q('.now');
		return { step: Number(el.dataset.step), room: el.dataset.room, cols: Number(el.dataset.cols), min: el.classList.contains('min'), band: q('.band span')?.textContent ?? null, at: q('.nav .at')?.textContent ?? null,
			line: q('.picl')?.textContent ?? null, msg: q('.msg')?.textContent ?? null, chose: q('[data-line=chose]')?.textContent ?? null, kind: q('[data-line=chose]')?.dataset.kind ?? null,
			they: q('[data-line=they]')?.textContent ?? null, followed: [...r.querySelectorAll('.wf')].map((x) => x.textContent), picks: r.querySelectorAll('.now .mine').length,
			inputs: [...r.querySelectorAll('input[data-note]')].map((x) => [x.dataset.note, x.value]), said: [...r.querySelectorAll('[data-said]')].map((x) => x.textContent),
			points: [...r.querySelectorAll('circle.hit')].map((x) => Number(x.dataset.choice)), spots: [...r.querySelectorAll('circle.hit')].map((x) => { const c = x.getBoundingClientRect(); return [Number(x.dataset.choice), (c.left + c.right) / 2, (c.top + c.bottom) / 2]; }),
			chart: q('.line') && (({ left, top, right, bottom }) => ({ left, top, right, bottom }))(q('.line').getBoundingClientRect()), value: q('.sl')?.getAttribute('aria-valuetext') ?? null, slider: q('.sl') && [q('.sl').getAttribute('role'), Number(q('.sl').getAttribute('aria-valuenow'))],
			dragging: el.classList.contains('scrub'), selected: `${getSelection()}${r.getSelection?.() ?? ''}`, kept: localStorage.getItem('gen3ai-panel-at'), here: [...r.querySelectorAll('circle[data-here]')].map((x) => Number(x.dataset.here)),
			summary: q('[data-summary]')?.innerText.replace(/\s+/g, ' ') ?? null, moves: [...r.querySelectorAll('[data-move]')].map((x) => x.textContent), rows: r.querySelectorAll('.crow').length,
			buttons: [...r.querySelectorAll('button')].map((x) => x.textContent.trim()), rings: document.getElementById('gen3ai-buttons')?.shadowRoot?.querySelectorAll('.ring, .rank').length ?? 0,
			covers: blocks.filter((b) => b.left < box.right && box.left < b.right && b.top < box.bottom && box.top < b.bottom).length, fits: !now || now.scrollHeight <= now.clientHeight + 1,
			inWindow: box.top >= 0 && box.bottom <= innerHeight + 1 && box.left >= 0 && box.right <= innerWidth + 1, footInside: !q('.foot') || q('.foot').getBoundingClientRect().bottom <= box.bottom + 1,
			focus: r.activeElement ? (r.activeElement === el ? 'panel' : r.activeElement.tagName) : null, box: { x: box.x, y: box.y, width: box.width, height: box.height }, text: el.innerText };
	});
	/** Showdown's OWN picture of a room, read from the page: its "Turn N" badge (the last one), and the client's own battle object. */
	const picture = (room) => p.evaluate((r) => {
		const rm = (window.app || window.PS).rooms[r];
		const b = rm?.battle;
		const badge = [...document.querySelectorAll(`#room-${r} .battle .turn`)].at(-1);
		// (whatever of the client's can be typed into in that room: its chat box)
		const boxes = [...document.querySelectorAll(`#room-${r} textarea, #room-${r} input[type=text], #room-${r} input:not([type]), #room-${r} [contenteditable]`)];
		return rm ? { badge: badge ? badge.textContent.trim() : null, turn: b?.turn ?? null, paused: !!b?.paused, at: b ? b.stepQueue[b.currentStep - 1] : null,
			chat: { boxes: boxes.length, text: boxes.map((e) => e.value ?? e.textContent ?? '').join('') } } : null;
	}, room);
	/** The saved game of a room, read on the box as its tools read it: every event. */
	const events = (room) => readGame(gameFile(room));          // (a bench game is a test game: in the test games' folder)
	const press = (sel) => p.locator(`#gen3ai-panel ${sel}`).first().click();
	const ALONE = 'This look-back works alone: the battle of this game is not open on this page, so Showdown\'s picture is not moved.';
	const GONE = 'Showdown\'s picture of this game is no longer on this page.';
	/** Wait until the look-back shows step `want` and, where a picture is asked, has said where it is. */
	const at = (want, line = true) => until(async () => {
		const x = await lb();
		return x && x.step === want && (want < 0 ? x.summary !== null : !line || x.line !== null) && x;
	}, 8000, `the look-back at step ${want}`).catch(async (e) => {
		say1(`${e.message}: ${JSON.stringify(await lb().then((x) => x && { step: x.step, at: x.at, line: x.line }))}`);
		return (await lb()) || {};
	});

	// ---- 1. a game with real faints, played to its end by the panel's last pick
	let game = null;
	let played = 0;
	let sentInAll = 0;
	for (let g = 0; g < 3 && !(game && game.forced >= 2 && game.end); g++) {
		const bot = await startBot({ port: o.port, name: `lbot${tag}${g}`, games: 1, seed: g + 1, team: pair?.theirs, script: pair?.script });
		const before = await battleRooms(p);
		await challenge(p, { opponent: `lbot${tag}${g}`, team: pair?.ours || teams[g % teams.length] });
		const room = await until(async () => (await battleRooms(p)).find((r) => !before.includes(r)), 60000, 'a battle to start');
		await focusRoom(p, room);
		game = { room, sent: 0, forced: 0, end: null };
		played++;
		let last = null;
		for (let n = 1; n <= 200; n++) {
			const v = await until(async () => {
				const x = await look(p);
				return x && x.room === room && ((x.id && x.id !== last && x.rows > 0) || OVER.test(x.text) || BAD.test(x.text)) && x;
			}, 120000, `advice at decision ${n}`);
			if (OVER.test(v.text) || BAD.test(v.text)) {
				game.end = OVER.test(v.text) ? v.text.replace(/\s+/g, ' ').slice(0, 120) : null;
				if (!game.end) say1(v.text.replace(/\s+/g, ' ').slice(0, 200));
				break;
			}
			last = v.id;
			const forced = /You are replacing a Pok/.test(v.text);
			game.forced += forced;
			if (n === 2) await shot('live_turn');
			const rqid = await p.evaluate((r) => (window.app || window.PS).rooms[r].request?.rqid ?? null, room);
			await p.evaluate(({ r, t, q }) => (window.app || window.PS).send(`/choose ${t}${q === null ? '' : `|${q}`}`, r), { r: room, t: forced ? v.tokens[0] : v.tokens.at(-1), q: rqid });
			game.sent++;
			sentInAll++;
		}
		bot.stop();
	}
	out.steps.game = { ...game, gamesPlayed: played };
	// (what the client's own room holds once the game is over: `picture.js` decides from these whether the battle is finished)
	out.steps.clientAfterTheEnd = await p.evaluate((r) => {
		const rm = (window.app || window.PS).rooms[r];
		const q = rm.request;
		return { battleEnded: rm.battleEnded ?? null, ended: rm.battle?.ended ?? null, atQueueEnd: rm.battle?.atQueueEnd ?? null, request: q ? { rqid: q.rqid ?? null, requestType: q.requestType ?? null, wait: q.wait ?? null, keys: Object.keys(q).slice(0, 12) } : q ?? null,
			choice: rm.choice === undefined ? 'undef' : rm.choice && Object.keys(rm.choice), choices: rm.choices === undefined ? 'undef' : rm.choices && { keys: Object.keys(rm.choices).slice(0, 12), isDone: typeof rm.choices.isDone === 'function' ? rm.choices.isDone() : null },
			buttons: document.querySelectorAll(`#room-${r} .movemenu button, #room-${r} .switchmenu button`).length, controls: [...document.querySelectorAll(`#room-${r} .battle-controls button`)].map((x) => x.name || x.dataset.cmd || x.textContent.trim()).slice(0, 10) };
	}, game.room);
	if (!game.end || game.forced < 2) say1(`no game with two replacements played to its end: ${JSON.stringify(game)}`);
	const room = game.room;
	// (the whole game is on the box: its file is closed, and the look-back's facts are read from it)
	const disk = await until(() => {
		const x = events(room);
		return x.over && x;
	}, 20000, 'the saved game to be closed on the box', 500);
	const decisions = disk.events.filter((e) => e.k === 'decision');
	const N = decisions.length;
	const turns = decisions.map((d) => d.turn);
	const differ = decisions.map((d, i) => (d.seen === true && d.agreed === false ? i : -1)).filter((i) => i >= 0);
	const inside = turns.map((t, i) => i > 0 && turns[i - 1] === t);
	out.steps.saved = { choices: N, turns: Math.max(...turns), replacementsInsideATurn: inside.filter(Boolean).length, disagreements: differ.length, seen: decisions.filter((d) => d.seen).length };
	if (N !== game.sent) say1(`${game.sent} choices were sent, the saved game holds ${N} decisions`);

	// ---- 2. the after-game panel offers it, quietly; opened by a real click
	const after = await until(async () => {
		const x = await look(p);
		return x && x.buttons.includes('Look back at this game') && x;
	}, 15000, 'the after-game panel to offer the look-back');
	await shot('after_game');
	await p.setViewportSize({ width: 2560, height: 1392 });          // (the owner's window: two columns over the Lobby)
	await sleep(700);
	const windowOne = frames.length;
	await press('button:has-text("Look back at this game")');
	const first = await at(-1);
	await sleep(400);
	await shot('summary');
	out.steps.open = { offered: after.buttons.filter((t) => /Look back/.test(t)), band: first.band, at: first.at, summary: first.summary, moves: first.moves, cols: first.cols, rows: first.rows, line: first.line, focus: first.focus };
	if (first.band !== 'Looking back: your last game') say1(`the band says ${first.band}`);
	if (first.at !== `Summary (${N} choices)`) say1(`the first page says ${first.at}`);
	const result = /^This game (\d+) turns?, (\d+) choices? Lost, played to the end\. (\d+) of (\d+) choices? w(?:as|ere) our pick\./.exec(first.summary || '');
	if (!result || Number(result[2]) !== N || Number(result[3]) !== decisions.filter((d) => d.seen && d.agreed === true).length || Number(result[4]) !== decisions.filter((d) => d.seen && typeof d.agreed === 'boolean').length) {
		say1(`the summary: ${first.summary}`);
	}
	if (first.moves.length !== Math.min(3, N - 1)) say1(`${first.moves.length} largest moves of the win estimate are listed`);
	if (first.rows !== N) say1(`${first.rows} choices are listed beside the summary, the game has ${N}`);
	// (not beside another add-on's panel: there the panel takes the free stretch next to it, as in a live battle)
	if (!process.env.ASSIST_BESIDE && first.cols !== 2) say1(`at 2560 x 1392 the look-back has ${first.cols} column(s)`);

	// ---- 3. every choice, forward with the buttons (2560 px) and back with the arrow keys (1500 px)
	const walked = [];
	const choseAt = [];                      // each choice's own first line, as the buttons showed it: the drag must show the same
	const saidAt = new Set();
	const check = async (i, how) => {
		const x = await at(i);
		const pic = await picture(room);
		const t = turns[i];
		const plain = x.line === `Showdown's picture shows the start of turn ${t}.`;
		const inTurn = new RegExp(`^Showdown's picture shows the start of turn ${t}; this choice came (after .+ fainted|later in that turn)\\.$`).test(x.line || '');
		if (inTurn) saidAt.add(i);
		walked.push({ how, step: i, at: x.at, line: x.line, badge: pic?.badge, clientTurn: pic?.turn });
		if (x.at !== `Turn ${t} (choice ${i + 1} of ${N})`) say1(`${how} step ${i}: the label is ${x.at}`);
		// THE RULE: the client's own badge shows the step's turn, at that turn's first line, paused; a choice inside a turn says so in words
		if (!(plain || inTurn) || pic?.badge !== `Turn ${t}` || pic.at !== `|turn|${t}` || !pic.paused) say1(`${how} step ${i} (turn ${t}): the panel says "${x.line}", the client's badge says ${pic?.badge} at ${pic?.at}, paused ${pic?.paused}`);
		if (inside[i] !== inTurn && !(inside[i] && plain && decisions[i - 1].choices.some((c) => c.outcome === 'refused'))) say1(`${how} step ${i}: a choice ${inside[i] ? 'inside' : 'at the start of'} turn ${t} says "${x.line}"`);
		if (!x.chose || !x.they) say1(`${how} step ${i}: the lines under the decision are missing (${x.chose} / ${x.they})`);
		if (decisions[i].seen && decisions[i].agreed === false && (x.kind !== 'differed' || !x.inputs.some(([k]) => k === `reason:${decisions[i].rqid}`))) say1(`${how} step ${i}: a seen choice that was not our pick has kind ${x.kind} and fields ${JSON.stringify(x.inputs)}`);
		if (decisions[i].seen && decisions[i].agreed === true && (x.kind !== 'agreed' || x.inputs.length)) say1(`${how} step ${i}: our pick too, but kind ${x.kind} and fields ${JSON.stringify(x.inputs)}`);
		if (x.picks < 1) say1(`${how} step ${i}: the panel as it was shows no pick`);
		if (x.covers) say1(`${how} step ${i}: the look-back covers the battle or its controls`);
		if (!x.fits) say1(`${how} step ${i}: the decision does not fit without scrolling`);
		if (x.rings) say1(`${how} step ${i}: something is drawn on Showdown's own buttons`);
		if (x.here.length && x.here[0] !== i) say1(`${how} step ${i}: the win line marks choice ${x.here}`);
		return x;
	};
	const firstInside = inside.indexOf(true);
	for (let i = 0; i < N; i++) {
		await press('[data-nav=forward]');
		const x = await check(i, 'forward');
		choseAt[i] = x.chose;
		if (i === 0 && !process.env.ASSIST_BESIDE && x.cols !== 2) say1(`a step at 2560 x 1392 has ${x.cols} column(s)`);
		if (i < 3 || i === firstInside || i === N - 1 || i === differ[0]) await shot(`step_${i + 1}${i === firstInside ? '_replacement' : ''}`);
		if (i === firstInside) await shot('replacement_panel', x.box);
	}
	await p.setViewportSize({ width: 1500, height: Number(o.height || 1000) });
	await sleep(700);
	if ((await lb())?.focus === null) say1('after a click on Forward the panel does not have the focus: the arrow keys would go to Showdown');
	for (let i = N - 2; i >= 0; i--) {
		await p.keyboard.press('ArrowLeft');
		await check(i, 'back (key)');
		if (i === 0) await shot('step_1_at_1500');
	}
	await p.keyboard.press('ArrowLeft');
	await at(-1);
	await p.keyboard.press('ArrowRight');
	await check(0, 'forward (key)');
	// (small windows, at the first choice: the look-back keeps off the battle and inside the window, nothing is pushed out
	// of it, and the decision is complete without scrolling down to a 1000 x 600 window, a 150 % zoom of the owner's)
	out.steps.small = {};
	for (const [name, width, height, strict] of [['short', 1500, 560, true], ['150', 1000, 600, true], ['150short', 1000, 440, false]]) {
		await p.setViewportSize({ width, height });
		await sleep(800);
		const x = (await lb()) || {};
		out.steps.small[name] = { at: x.at, fits: x.fits, covers: x.covers, min: x.min, inWindow: x.inWindow, footInside: x.footInside, line: x.line, forward: (x.buttons || []).includes('Forward ›') };
		if (x.at !== `Turn ${turns[0]} (choice 1 of ${N})` || x.covers || !x.inWindow || !x.footInside || x.min || !out.steps.small[name].forward || (strict && !x.fits)) say1(`at ${width} x ${height}: ${JSON.stringify(out.steps.small[name])}`);
		if (name !== 'short') await shot(`small_${width}x${height}`);
	}
	await p.setViewportSize({ width: 1500, height: Number(o.height || 1000) });
	await sleep(700);
	await p.keyboard.press('End');
	await check(N - 1, 'End (key)');
	await p.keyboard.press('Home');
	await at(-1);
	out.steps.walk = { looks: walked.length, choicesSaidToBeInsideATurn: [...saidAt].map((i) => i + 1), sample: [walked[0], walked[firstInside], walked.at(-1)] };
	if (saidAt.size < 2) say1(`"this choice came after … fainted" was said at ${saidAt.size} choices; the game has ${inside.filter(Boolean).length} inside a turn`);

	// ---- 4. next disagreement, and a click on the win line
	const jumps = [];
	for (const want2 of differ.slice(0, 3)) {
		await press('[data-nav=disagreement]');
		const x = await check(want2, 'next disagreement');
		jumps.push([want2, x.step]);
	}
	const firstPage = async () => {
		if ((await lb())?.step !== -1) await press('[data-nav=summary]');
		return at(-1);
	};
	const points = (await firstPage()).points;
	const pick = points[Math.floor(points.length / 2)];
	await press(`circle.hit[data-choice="${pick}"]`);
	const clicked = await check(pick, 'a click on the win line');
	await shot('win_line', clicked.box && { ...clicked.box, height: Math.min(clicked.box.height, 260) });
	out.steps.jumps = { disagreements: jumps, winLine: { points: points.length, clicked: pick, landed: clicked.step, marked: clicked.here } };
	if (points.length < 2) say1(`the win line has ${points.length} points`);

	// ---- 4b. THE DOT IS DRAGGED along the win line, with real pointer input: the mouse, then a finger. Every place is the
	// pointer's own; what the panel shows on the way, when Showdown's picture moved, and that the panel did not, is read from
	// the page. Each change of the client's own "Turn N" badge is timed against the last step the panel took and against the letting go.
	await p.evaluate((r) => {
		const el = document.getElementById('gen3ai-panel').shadowRoot.querySelector('.p');
		const badge = () => [...document.querySelectorAll(`#room-${r} .battle .turn`)].at(-1)?.textContent.trim() ?? null;
		const t = window.benchDrag = { steps: [], badges: [], ups: [], places: new Set(), last: badge() };
		const place = () => { const b = el.getBoundingClientRect(); t.places.add([b.left, b.top, b.width].map(Math.round).join()); };
		place();
		new MutationObserver(() => { place(); if (t.steps.at(-1)?.[1] !== el.dataset.step) t.steps.push([performance.now(), el.dataset.step]); }).observe(el, { attributes: true, attributeFilter: ['data-step', 'style'] });
		new MutationObserver(() => { const b = badge(); if (b && b !== t.last) t.badges.push([performance.now(), t.last = b]); }).observe(document.querySelector(`#room-${r} .battle`), { childList: true, subtree: true, characterData: true });
		addEventListener('pointerup', () => t.ups.push(performance.now()), true);
	}, room);
	const cdp = await p.context().newCDPSession(p);
	const hands = {
		mouse: { down: async (x, y) => { await p.mouse.move(x, y); await p.mouse.down(); }, move: (x, y) => p.mouse.move(x, y, { steps: 3 }), up: () => p.mouse.up() },
		finger: { down: (x, y) => cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x, y }] }), move: (x, y) => cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [{ x, y }] }), up: () => cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] }) },
	};
	const size = p.viewportSize();
	/** Showdown's picture stands paused at the first line of the choice's turn. */
	const pictured = async (i) => { const x = await picture(room); return x?.badge === `Turn ${turns[i]}` && x.at === `|turn|${turns[i]}` && x.paused; };
	out.steps.drag = {};
	for (const [hand, { down, move: go, up }] of Object.entries(hands)) {
		const start = await firstPage();
		const spots = start.spots || [];
		if (!start.chart || spots.length < 2 || N < 5) {
			say1(`NOT REACHED: no win line to drag along (${spots.length} points, ${N} choices)`);
			break;
		}
		const [[i0, x0], [i1, x1]] = [spots[0], spots.at(-1)];
		const px = (i) => x0 + ((x1 - x0) * (i - i0)) / (i1 - i0);
		const mid = (start.chart.top + start.chart.bottom) / 2;
		await p.evaluate(() => Object.assign(window.benchDrag, { steps: [], badges: [], ups: [] }));
		// taken at the top edge of the line's height, away from the dots, and dragged over every choice up to the last but one:
		// along the line, over the battle, below everything
		const path = Array.from({ length: N - 1 }, (_, i) => i);
		const passed = [];
		for (const [k, i] of path.entries()) {
			const y = [start.chart.top + 2, mid, 200, size.height - 4][k % 4];
			await (k ? go(px(i), y) : down(px(i), y));
			const x = await until(async () => { const v = await lb(); return v?.step === i && v; }, 4000, `choice ${i + 1} under the dot`, 40).catch(async () => (await lb()) || {});
			passed.push(x);
			if (x.step !== i || x.at !== `Turn ${turns[i]} (choice ${i + 1} of ${N})` || x.chose !== choseAt[i] || !x.value?.startsWith(x.at) || x.slider?.[0] !== 'slider' || x.slider[1] !== i + 1) {
				say1(`${hand}, dragged to choice ${i + 1}: the panel is at "${x.at}", says "${x.chose}" (stepped there: "${choseAt[i]}"), the slider says ${JSON.stringify([x.slider, x.value])}`);
			}
			if (!x.dragging) say1(`${hand}: the drag ended by itself at choice ${i + 1}`);
			if (k === 3) await shot(`dragging_${hand}`);
		}
		const reached = new Set(passed.map((x) => x.step)).size;
		if (reached < 3) say1(`NOT REACHED: the drag passed ${reached} choices`);
		// held still there, not let go: the picture comes to it
		const rested = await until(() => pictured(N - 2), 6000, 'Showdown\'s picture after a rest').then(() => true, () => false);
		if (!rested) say1(`${hand}: the dot rests at choice ${N - 1}, Showdown's picture is at ${JSON.stringify(await picture(room))}`);
		if (!(await lb())?.dragging) say1(`${hand}: the drag ended at the rest`);
		// back to an early choice, and let go at once, off the panel, over the battle
		const goal = turns.findIndex((t) => t > turns[0]);
		await go(px(goal), 150);
		await up();
		const done = await check(goal, `${hand}: let go`);
		const landed = await until(() => pictured(goal), 6000, 'Showdown\'s picture after the letting go').then(() => true, () => false);
		if (!landed || done.dragging) say1(`${hand}: let go at choice ${goal + 1} (turn ${turns[goal]}), Showdown's picture is at ${JSON.stringify(await picture(room))}, still dragging: ${done.dragging}`);
		await sleep(400);
		const log = await p.evaluate(() => { const t = window.benchDrag; return { steps: t.steps, badges: t.badges, ups: t.ups, places: [...t.places] }; });
		// THE RULE: the picture moved only after the dot had stood still for a moment, or was let go
		const early = log.badges.map(([t, b]) => ({ badge: b, sinceStep: Math.round(t - Math.max(0, ...log.steps.map(([s]) => s).filter((s) => s <= t))), letGo: log.ups.some((u) => u <= t) })).filter((x) => !x.letGo && x.sinceStep < 200);
		if (early.length) say1(`${hand}: Showdown's picture moved while the dot did: ${JSON.stringify(early)}`);
		if (!log.badges.some(([t]) => !log.ups.some((u) => u <= t)) || !log.badges.some(([t]) => log.ups.some((u) => u <= t))) say1(`NOT REACHED: Showdown's picture did not move both at a rest and at the letting go (${JSON.stringify(log.badges.map(([, b]) => b))})`);
		if (hand === 'mouse') await shot('let_go');
		// a press is a click: at once at that choice; Escape in the middle of the next drag puts the dot back there
		const clickAt = Math.min(N - 2, goal + 2);
		await down(px(clickAt), mid);
		await up();
		await check(clickAt, `${hand}: a click`);
		await down(px(0), mid);
		await until(async () => (await lb())?.step === 0, 4000, 'the drag before Escape').catch(() => say1(`NOT REACHED: ${hand}: no drag for Escape to end`));
		await p.keyboard.press('Escape');
		await go(px(1), mid);
		await up();
		const back = await check(clickAt, `${hand}: Escape in mid-drag`);
		// the keys go on from there
		await p.keyboard.press('ArrowLeft');
		await check(clickAt - 1, `${hand}: the left arrow after a drag`);
		await p.keyboard.press('End');
		await check(N - 1, `${hand}: End after a drag`);
		await p.keyboard.press('Home');
		const home = await at(-1);
		const places = await p.evaluate(() => [...window.benchDrag.places]);
		const all = [...passed, done, back, home];
		if (places.length !== 1 || all.some((x) => x.box?.x !== start.box.x || x.box.y !== start.box.y || x.box.width !== start.box.width) || all.some((x) => x.kept !== start.kept)) say1(`${hand}: the panel moved: ${JSON.stringify([places, start.kept, home.kept])}`);
		if (all.some((x) => x.selected)) say1(`${hand}: text was selected: ${JSON.stringify(all.map((x) => x.selected).filter(Boolean)[0].slice(0, 80))}`);
		out.steps.drag[hand] = { passed: passed.map((x) => x.step + 1), line: Math.round(start.chart.bottom - start.chart.top), pictureMovedAt: log.badges.map(([, b]) => b), afterARest: rested, letGoAt: done.at, places };
	}

	// ---- 5. the client's OWN replay control, once: the panel follows to the first choice of that turn
	const from = turns.findIndex((t, i) => t < Math.max(...turns) && i < N - 1);
	await firstPage();
	for (let i = 0; i <= from; i++) await p.keyboard.press('ArrowRight');
	await check(from, 'before the client\'s own control');
	const sentByControl = frames.length;
	await p.click(p.client === 'newer' ? `#room-${room} .battle-controls [data-cmd="/ffto +1"]` : `#room-${room} .battle-controls button[name=skipTurn]`);
	const next = turns.findIndex((t) => t >= turns[from] + 1);
	const followed = await until(async () => {
		const x = await lb();
		return x && x.step === next && x.line === `Showdown's picture shows the start of turn ${turns[next]}.` && x;
	}, 8000, 'the panel to follow the client\'s own control').catch(async () => (await lb()) || {});
	const control = await picture(room);
	await shot('followed_showdowns_own_control');
	out.steps.follow = { from: turns[from], control: p.client === 'newer' ? '/ffto +1' : 'skipTurn', panel: followed.at, line: followed.line, badge: control?.badge, sentByTheControl: frames.length - sentByControl };
	if (followed.step !== next || control?.badge !== `Turn ${turns[next]}`) say1(`after the client's own "skip turn" from turn ${turns[from]} the panel is at "${followed.at}" and says "${followed.line}"; the client's badge says ${control?.badge}`);

	// ---- 6. a reason, typed at a disagreement (Enter saves it), then changed (the Save button); read back from the box
	const REASON = ['Testing the last pick, not the first', 'Testing the LAST pick on purpose'];
	await press('[data-nav=summary]');
	await at(-1);
	await press('[data-nav=disagreement]');
	await check(differ[0], 'the first disagreement');
	const rq = decisions[differ[0]].rqid;
	// (what Showdown's own chat box of that room holds, before and after the typing: an empty one is not always '')
	const chatBefore = (await picture(room))?.chat;
	await press(`input[data-note="reason:${rq}"]`);
	await p.keyboard.type(REASON[0], { delay: 15 });
	const typing = await lb();
	const chat = (await picture(room))?.chat;
	await p.keyboard.press('Enter');
	const saved1 = await until(async () => {
		const x = await lb();
		return x && x.said.includes('Saved.') && x;
	}, 8000, 'the reason to be saved').catch(async () => (await lb()) || {});
	await shot('reason_typed');
	await shot('reason_typed_panel', saved1.box);
	await press(`input[data-note="reason:${rq}"]`);
	await p.keyboard.press('Control+A');
	await p.keyboard.type(REASON[1], { delay: 15 });
	await press(`button[data-save="reason:${rq}"]`);
	await until(async () => (await lb())?.inputs.some(([, v]) => v === REASON[1]) && (await lb()).said.includes('Saved.'), 8000, 'the changed reason to be saved').catch(() => say1('the changed reason was not saved'));
	const notes = await until(() => {
		const n = events(room).events.filter((e) => e.k === 'note');
		return n.length >= 2 && n;
	}, 15000, 'the notes in the saved game on the box', 500).catch(() => events(room).events.filter((e) => e.k === 'note'));
	out.steps.reason = { step: differ[0], rqid: rq, whileTyping: { step: typing?.step, field: typing?.inputs, showdownsChatBoxBefore: chatBefore, showdownsChatBox: chat }, said: saved1.said, onTheBox: notes.map(({ seq, t, ...e }) => e) };
	const wantNote = (text) => ({ k: 'note', on: 'decision', rqid: rq, turn: turns[differ[0]], text, why: 'reason' });
	if (JSON.stringify(notes.map(({ seq, t, ...e }) => e)) !== JSON.stringify(REASON.map(wantNote))) say1(`the notes in the saved game: ${JSON.stringify(notes)}`);
	if (typing?.step !== differ[0] || typing.inputs[0]?.[1] !== REASON[0] || !chat?.boxes || chat.text !== chatBefore?.text || /Testing/.test(chat.text)) say1(`while typing: step ${typing?.step}, the field holds ${JSON.stringify(typing?.inputs)}, Showdown's chat box holds ${JSON.stringify(chat)}`);
	const afterEnd = events(room).events;
	if (afterEnd.findIndex((e) => e.k === 'note') < afterEnd.findIndex((e) => e.k === 'end')) say1('a note stands before the game\'s end');

	// THE PAGE SENT NOTHING in this whole stretch: opening, every step, the jumps, the client's own control, the notes
	out.steps.sentWhileLookingBack = frames.slice(windowOne);
	if (frames.length !== windowOne) say1(`the page sent ${frames.length - windowOne} frame(s) while looking back: ${JSON.stringify(frames.slice(windowOne, windowOne + 3))}`);

	// ---- 7. the battle's room is closed (the person's own click; the client says its own goodbye to the server): the panel carries on alone
	const beforeClose = frames.length;
	await p.click(`button[name=closeRoom][value="${room}"]`);
	await until(() => p.evaluate((r) => !(window.app || window.PS).rooms[r], room), 10000, 'the battle\'s room to close');
	await sleep(1200);
	const leaving = frames.slice(beforeClose);
	const windowTwo = frames.length;
	const still = await lb();
	const aside = differ[0] + 1 < N ? differ[0] + 1 : differ[0] - 1;
	await press(aside > differ[0] ? '[data-nav=forward]' : '[data-nav=back]');
	const alone = await until(async () => {
		const x = await lb();
		return x && x.step === aside && x.line === GONE && x;
	}, 8000, 'the panel to say that the picture is gone').catch(async () => (await lb()) || {});
	await shot('room_closed');
	await p.keyboard.press(aside > differ[0] ? 'ArrowLeft' : 'ArrowRight');
	const alone2 = await at(differ[0]);
	out.steps.closed = { stillLookingBack: !!still, sentByTheClientOnClosing: leaving, line: alone.line, thenBack: [alone2.at, alone2.line, alone2.inputs], sentAfter: frames.length - windowTwo };
	if (!still || alone.line !== GONE || alone2.line !== GONE || alone2.inputs[0]?.[1] !== REASON[1]) say1(`with the room closed: ${JSON.stringify(out.steps.closed)}`);
	if (leaving.some((f) => !/\/leave\b/.test(f))) say1(`closing the room sent more than the client's own leave: ${JSON.stringify(leaving)}`);
	if (frames.length !== windowTwo) say1(`the page sent ${frames.length - windowTwo} frame(s) while looking back alone`);
	await press('[data-nav=close]');
	await until(async () => (await lb()) === null, 5000, 'the look-back to close by its button').catch(() => say1('the Close button did not close the look-back'));

	// ---- 8. after a reload: from the Ready panel's last game, out of this browser's own compact copy
	// (the newer client lives at its own address: a reload of the page it is on by now, the site's root, would load the
	// older one, so its page is loaded anew, which for the add-on is the same thing: a new page, nothing in memory)
	if (p.client === 'newer') {
		await p.goto(`https://localhost--${o.port}.psim.us/preactalpha`, { waitUntil: 'domcontentloaded' });
		await p.waitForFunction(() => !!window.PS?.connection?.connected, null, { timeout: 60000 });
	} else {
		await p.reload({ waitUntil: 'domcontentloaded' });
		await p.waitForFunction(() => window.app?.socket?.readyState === 1 && window.app.user?.get('userid'), null, { timeout: 60000 });
	}
	const ready = await until(async () => {
		const x = await homeLook(p);
		return x && /^Last game: lost, played to the end/.test(x.last || '') && x.buttons.includes('Look back at it') && x;
	}, 60000, 'the Ready panel with the last game').catch(async () => (await homeLook(p)) || {});
	await shot('ready_last_game');
	await sleep(1500);                       // (the client has said what it says on connecting)
	const windowThree = frames.length;
	await pressHome(p, '.lg button', 'Look back at it');
	const again = await at(-1);
	await sleep(400);
	await shot('after_reload_summary');
	await p.keyboard.press('ArrowRight');
	const r0 = await at(0, false);
	for (let i = 1; i <= differ[0]; i++) await p.keyboard.press('ArrowRight');
	const r1 = await at(differ[0], false);
	await shot('after_reload_step');
	out.steps.reloaded = { ready: ready.last, band: again.band, at: again.at, summary: again.summary, line: again.line, first: [r0.at, r0.line, r0.picks, r0.chose], disagreement: [r1.at, r1.inputs, r1.kind], sent: frames.length - windowThree };
	if (again.band !== 'Looking back: your last game' || again.at !== `Summary (${N} choices)` || again.line !== ALONE || r0.line !== ALONE || r0.at !== `Turn ${turns[0]} (choice 1 of ${N})` || r0.picks < 1
		|| r1.inputs[0]?.[1] !== REASON[1]) say1(`after a reload: ${JSON.stringify(out.steps.reloaded)}`);
	if (frames.length !== windowThree) say1(`the page sent ${frames.length - windowThree} frame(s) while looking back after a reload`);

	// ---- 9. a new battle starts: the look-back closes by itself, and the panel is the battle's
	const name = `bench${tag}r`;
	await p.evaluate((n) => (window.app || window.PS).send(`/trn ${n},0,`), name);
	await p.waitForFunction((n) => (window.app ? window.app.user.get('name') : window.PS.user.name) === n, name, { timeout: 20000 });
	// (and the dot is in the hand at that moment: a real drag, held, while the battle starts)
	const again2 = await firstPage();          // (by its button: taking a name moves the older client's focus)
	let heldAt = null;
	if (!again2.chart || !again2.spots?.length) say1('NOT REACHED: no win line to drag while a battle starts');
	else {
		await p.mouse.move(again2.spots[0][1], again2.chart.top + 3);
		await p.mouse.down();
		await p.mouse.move(again2.spots.at(-1)[1], again2.chart.top + 3, { steps: 6 });
		heldAt = await until(async () => { const x = await lb(); return x?.step === again2.spots.at(-1)[0] && x.dragging && x; }, 5000, 'the drag before the new battle').then((x) => x.at, () => null);
		if (!heldAt) say1(`NOT REACHED: the dot was not being dragged when the battle started: ${JSON.stringify(await lb())}`);
	}
	const openStill = !!(await lb());
	const bot = await startBot({ port: o.port, name: `lbot${tag}n`, games: 1, seed: 9 });
	const rooms = await battleRooms(p);
	await challenge(p, { opponent: `lbot${tag}n`, team: teams[0] });
	const fresh = await until(async () => (await battleRooms(p)).find((r) => !rooms.includes(r)), 60000, 'a new battle to start');
	await focusRoom(p, fresh);
	const live = await until(async () => {
		const x = await look(p);
		return x && x.room === fresh && x.id && x.rows > 0 && x;
	}, 120000, 'advice in the new battle').catch(() => null);
	// (the hand moves on and lets go: nothing of the drag is left, and the battle's panel stays where it is)
	const boxNow = () => p.evaluate(() => { const b = document.getElementById('gen3ai-panel')?.shadowRoot.querySelector('.p')?.getBoundingClientRect(); return b ? [b.left, b.top, b.width].map(Math.round).join() : null; });
	const liveBox = await boxNow();
	await p.mouse.move(400, 300, { steps: 3 });
	await p.mouse.up();
	await sleep(500);
	const liveAfter = [await boxNow(), (await look(p))?.id];
	if (!liveBox || liveAfter[0] !== liveBox || liveAfter[1] !== live?.id) say1(`letting go after the battle started changed the panel: ${JSON.stringify([liveBox, live?.id, liveAfter])}`);
	await shot('new_battle');
	bot.stop();
	out.steps.closedByItself = { openBeforeTheBattle: openStill, draggedAtThatMoment: heldAt, lookBackAfter: !!(await lb()), battlePanel: live && { room: live.room, picks: live.rows } };
	if (!openStill || (await lb()) !== null || !live) say1(`a new battle: ${JSON.stringify(out.steps.closedByItself)}`);
	// (the add-on sent no choice of its own in the whole scene: every /choose on the socket is the harness's)
	out.sent = { choices: frames.filter((f) => /\|\/choose /.test(f)).length, byTheHarness: sentInAll };
	if (out.sent.choices !== sentInAll) say1(`on the socket: ${JSON.stringify(out.sent)}`);
	out.pageErrors = p.errors.filter((e) => !/AbortError: The play|NotAllowedError|NotSupportedError/.test(e)).slice(0, 3);
	out.ok = !out.problems.length && !out.pageErrors.length;
	say(out);
	await b.close();
	process.exit(out.ok ? 0 : 1);
}

// SCENE notsaved (--scene=notsaved --others=off): the setting "save other games too" OFF, as the add-on comes. A game on our
// own server is not on Showdown: a few turns are played, and at every decision the foot says "not saved: not a game on
// Showdown", in grey; on the home screen "Ready" is amber with its line; nothing of the game is in either folder on the
// box, and nothing of it waits in this browser's store (read in the add-on's own IndexedDB).
if (o.scene === 'notsaved') {
	const out = { scenario: 'notsaved', client: p.client, backend: BACKEND, version, steps: {}, problems: [] };
	if (o.others !== 'off') out.problems.push('the scene is for the setting off: pass --others=off');
	const bot = await startBot({ port: o.port, name: `nbot${tag}`, games: 1, seed: 3 });
	const before = await battleRooms(p);
	await challenge(p, { opponent: `nbot${tag}`, team: teams[0] });
	const room = await until(async () => (await battleRooms(p)).find((r) => !before.includes(r)), 60000, 'a battle to start');
	await focusRoom(p, room);
	// (what the two folders on the box hold, by name: read here, not through a tool whose failure would read as "nothing")
	const held = () => [process.env.GEN3AI_ASSIST_GAMES_DIR, process.env.GEN3AI_ASSIST_OTHER_GAMES_DIR].map((d) => (d && fs.existsSync(d) ? fs.readdirSync(d).sort() : null));
	const heldBefore = held();
	let last = null;
	const feet = [];
	for (let n = 1; n <= Number(o.turns || 4); n++) {
		const v = await until(async () => {
			const x = await look(p);
			return x && x.room === room && x.id && x.id !== last && x.rows > 0 && x;
		}, 120000, `advice at decision ${n}`);
		last = v.id;
		feet.push(v.saving);
		if (n === 2) await p.screenshot({ path: `${o.shots}/notsaved_foot.png` });
		await choose(p, room, v.tokens[0]);
	}
	out.steps.feet = feet;
	const want = ['notsaved', 'other', 'not saved: not a game on Showdown', 'rgb(111, 122, 136)'];
	if (!feet.every((f) => JSON.stringify([f[0], f[2], f[3], f[4]]) === JSON.stringify(want))) out.problems.push(`the foot: ${JSON.stringify(feet)}`);
	// the game is left (forfeited through the client's own popup) and the home screen is looked at
	await p.click(`button[name=closeRoom][value="${room}"]`);
	await until(() => p.evaluate(() => [...document.querySelectorAll('.ps-popup')].some((x) => /Forfeiting makes you lose the battle/.test(x.textContent))), 10000, 'the client\'s forfeit popup');
	await p.click(p.client === 'newer' ? '.ps-popup button[data-cmd="/closeand /inopener /closeand /forfeit"]' : '.ps-popup form button[type=submit]');
	await until(() => frames.some((f) => f.includes(`${room}|/forfeit`)), 10000, 'the forfeit to be sent');
	bot.stop();
	await p.evaluate(() => (window.app || window.PS).focusRoom(''));
	const host = `localhost--${o.port}.psim.us`;
	const line = `Advice works; games on this page are not saved: ${host} is not one of Showdown's own.`;
	const home = await until(async () => {
		const x = await homeLook(p);
		return x && x.tone === 'warn' && x.line === line && x;
	}, 40000, 'the home panel to be amber with its line').catch(async (e) => {
		out.problems.push(`${e.message}: ${JSON.stringify(await homeLook(p))}`);
		return (await homeLook(p)) || {};
	});
	await p.screenshot({ path: `${o.shots}/notsaved_home.png` });
	await pressHome(p, '.hl');
	const open = await until(async () => {
		const x = await homeLook(p);
		return x && Object.keys(x.items).length === 6 && x;
	}, 5000, 'the details to open').catch(() => ({}));
	await p.screenshot({ path: `${o.shots}/notsaved_home_details.png` });
	out.steps.home = { tone: home.tone, line: home.line, items: open.items, last: home.last };
	if (open.items?.where?.[0] !== 'warn' || open.items?.save?.[0] !== 'ok') out.problems.push(`the items: ${JSON.stringify(open.items)}`);
	if (home.last) out.problems.push(`a last game is shown though none was saved: ${home.last}`);
	// nothing in either folder on the box, and nothing in this browser's store
	const heldAfter = held();
	out.steps.files = { before: heldBefore.map((x) => x && x.length), after: heldAfter.map((x) => x && x.length) };
	if (heldBefore.includes(null) || heldAfter.includes(null)) out.problems.push(`NOT REACHED: the two folders on the box could not be read (${JSON.stringify(out.steps.files)})`);
	else if (JSON.stringify(heldAfter) !== JSON.stringify(heldBefore)) out.problems.push(`the game is on the box: ${JSON.stringify(heldAfter.map((x, i) => x.filter((f) => !heldBefore[i].includes(f))))}`);
	out.steps.store = await cfg.page.evaluate(() => new Promise((ok, bad) => {
		const r = indexedDB.open('gen3ai');
		r.onerror = () => bad(r.error);
		r.onsuccess = () => {
			const tx = r.result.transaction('saves', 'readonly');
			const q = tx.objectStore('saves').getAllKeys();
			q.onsuccess = () => ok(q.result);
		};
	}));
	if (out.steps.store.length) out.problems.push(`this browser's store holds ${JSON.stringify(out.steps.store)}`);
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
		const events = eventsIn(gameFile(room));
		saved = { head: events.find((e) => e.k === 'head')?.settings, where: events.find((e) => e.k === 'head')?.where, decisions: events.filter((e) => e.k === 'decision').map((d) => ({ panel: d.panel, tab: d.tab, pick_visible_at_choice: d.pick_visible_at_choice, seen: d.seen, final: d.final,
			ms: d.pick_visible_ms_before_choice })), outs: events.filter((e) => e.k === 'out').map((e) => [e.rqid_from, /\|\d+\.[0-9a-f]{16}$/.test(e.text)]) };
	} catch (e) {
		why = e.message.slice(0, 300);
	}
	const r = { scenario: 'views', backend: BACKEND, version, room, steps, saved, why, pageErrors: p.errors.filter((e) => !/AbortError: The play|NotAllowedError|NotSupportedError/.test(e)).slice(0, 3) };
	// (the head's hosts, as real Chrome gave them: the page's own host, from the tab's address, and the game connection's)
	r.hosts = saved?.head?.hosts ?? null;
	r.ok = !!saved && !r.pageErrors.length && steps.every((s, i) => saved.decisions[i] && Object.entries(s.want).every(([k, want]) => saved.decisions[i][k] === want) && saved.decisions[i].seen)
		&& JSON.stringify(r.hosts) === JSON.stringify({ page: `localhost--${o.port}.psim.us`, server: 'localhost' }) && saved.where === 'local'
		&& !Object.keys(saved.head).filter((k) => !['simple', 'guess_first', 'hosts'].includes(k)).length
		&& saved.decisions[0].ms > 500 && saved.decisions[1].ms > 500 && saved.outs.length >= 3 && saved.outs.every(([from, real]) => from === 'text' && (real || o.rqid === 'plain'));
	say(r);
	await b.close();
	process.exit(r.ok ? 0 : 1);
}

/** `--reach=sets`: what the saved game says drew each opposing Pokemon's set line, checked against the service itself. */
async function setsReached(room, game) {
	let views = [];
	try {
		views = eventsIn(gameFile(room)).filter((e) => e.k === 'shown').map((e) => e.view);
	} catch (e) {
		game.problems.push(`NOT REACHED: the saved game could not be read (${e.message.slice(0, 200)})`);
		return;
	}
	const mons = views.flatMap((v) => v.mons || []);
	game.sources = [...new Set(mons.map((m) => `${m.id}: ${m.setSource ? `${m.setSource.source}${m.setSource.test ? ' (test flag)' : ''}` : 'none'}`))];
	const lad = mons.filter((m) => m.setSource?.source === 'ladder' && m.seen.length > 0);
	if (!lad.length) {
		game.problems.push(`NOT REACHED: no saved view says a set line was counted from ladder games (${game.sources.join('; ')})`);
		return;
	}
	if (!lad.every((m) => m.setSource.test === true)) game.problems.push('a set line counted from ladder games on our own server does not say test flag');
	if (mons.some((m) => !m.setSource)) game.problems.push('a saved view holds a Pokemon whose source is not said');
	const m = lad.at(-1);
	const fold = (id) => (id.startsWith('hiddenpower') ? 'hiddenpower' : id.replace(/\d+$/, ''));
	const shown = [...new Set(m.seen.map((x) => fold(x.id)))].sort();
	const token = fs.readFileSync(o.token, 'utf8').trim();
	const r = await fetch(`${o.url}/v1/sets`, { method: 'POST', headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
		body: JSON.stringify({ where: 'local', mons: [{ species: m.id, shown }] }) }).then((x) => x.json());
	const a = r.sets?.[0];
	const by = Object.fromEntries(a?.moves || []);
	game.checked = { species: m.id, shown, n: m.setSource.n, service_n: a?.n ?? null, guesses: m.setSource.guesses.map((x) => [x.id, x.p, by[x.id] ?? null]) };
	if (!a || a.source !== 'ladder' || a.test_flag !== true || a.n !== m.setSource.n || !m.setSource.guesses.length || m.setSource.guesses.some((x) => by[x.id] !== x.p)) {
		game.problems.push(`the saved set line is not the service's answer: ${JSON.stringify(game.checked)}`);
	}
	// the panel drew the words and a guess with the table's figure, under an opposing Pokemon that had shown a move
	const pct = (p) => `${Math.round(p * 100)}%`;
	const drawn = (game.setsPanel || []).find((t) => /counted from ladder games \(test flag\)/.test(t));
	if (!drawn) game.problems.push(`the panel never drew "counted from ladder games (test flag)" under a Pokemon (${JSON.stringify(game.setsPanel)})`);
	else if (!lad.some((x) => x.setSource.guesses.some((q) => drawn.includes(`${q.name} ${pct(q.p)}`)))) game.problems.push(`the panel's guesses are not the table's figures: ${drawn}`);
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
		// (and as a TEST game: every bench game is on a server of ours, never Showdown; its word is grey, never amber)
		if ((v.saving[2] !== 'other' || !/test game/.test(v.saving[3] || '') || v.saving[4] !== 'rgb(111, 122, 136)') && !game.kindSaid) {
			game.kindSaid = true;
			game.problems.push(`decision ${n}: the foot does not say a test game in grey (${JSON.stringify(v.saving)})`);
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
		// (--shot=WORDS: also photograph the first decision whose panel says these words, e.g. "its Substitute".
		// --need=WORDS: the same, and the game FAILS when no decision's panel says them)
		const said = (o.need || o.shot) && !game.said && v.text.includes((o.need || o.shot).replace(/_/g, ' '));
		if (said) game.said = n;
		// (--reach=sets: each Pokemon of "Their sets" at the decision that first said the words, as the panel drew it)
		if (said && o.reach === 'sets') game.setsPanel = await p.evaluate(() => [...document.getElementById('gen3ai-panel').shadowRoot.querySelectorAll('.mon')].map((m) => m.innerText.replace(/\s+/g, ' ')));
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
	if (process.env.ASSIST_BESIDE) {
		game.beside = { addOns: b.beside, onThePage: await beside(p) };
		if (!b.beside || !game.beside.onThePage.showdex) game.problems.push(`NOT REACHED: the other add-on was not on the page (${JSON.stringify(game.beside)})`);
	}
	// (The calculation answered at every decision: the speed line is there whenever both sides have a Pokemon out, and a
	// failure of it is a problem of its own above. A damage FIGURE is not required: a turn of Spikes, Toxic and Protect
	// against Curse and Soft-Boiled has none to show, and `noNumbers` keeps what those decisions said.)
	// WHAT THE SCENE IS NAMED FOR MUST HAVE BEEN REACHED: a game that never came to it is reported as NOT REACHED, never
	// as passed. --need=WORDS: a decision whose panel says them. --reach=replacement: a fainted Pokemon of ours was
	// replaced (the losing game). --reach=nicknames: their Pokemon carry typed nicknames (the pair's own), at least one
	// came out, and the saved game holds its species and none of the nicknames.
	// --reach=late: the panel at the eight window sizes late in a game (most of their team seen, a set open).
	// Always: the seat asked for was the page's, and the network ran where the scene says, both as the saved game has them.
	const head = eventsIn(gameFile(room)).find((e) => e.k === 'head');
	game.head = { side: head?.side ?? null, backend: head?.backend ?? null };
	if (head?.backend !== BACKEND) game.problems.push(`NOT REACHED: the scene is for the network in the ${BACKEND}, the saved game says ${head?.backend}`);
	if (second && head?.side !== 'p2') game.problems.push(`NOT REACHED: the scene is for seat p2, the page played ${head?.side}`);
	if (o.reach === 'late' && Object.keys(game.late?.sizes || {}).length !== 8) game.problems.push(`NOT REACHED: the panel late in a game, at eight window sizes (their team seen: ${game.seen}, decisions: ${game.decisions})`);
	if (o.need && !game.said) game.problems.push(`NOT REACHED: the panel never said "${o.need.replace(/_/g, ' ')}"`);
	if (o.reach === 'replacement' && game.forced < 1) game.problems.push('NOT REACHED: no Pokemon of ours fainted and was replaced');
	// --reach=sets (the ladder set table, served by a service started WITH --set-table-for-test-servers): the saved game's
	// view says, for an opposing Pokemon that showed a move, that its set line was counted from ladder games and that the
	// test flag was why; the panel drew that Pokemon's guesses with the same figures; and the service, asked here
	// directly for the same species and shown moves, gives exactly those figures
	if (o.reach === 'sets') await setsReached(room, game);
	if (o.reach === 'nicknames') {
		const nicks = (pair?.theirs || '').split(']').map((t) => t.split('|')).filter((f) => f[0] && f[1]).map((f) => ({ nick: f[0], species: f[1] }));
		const text = JSON.stringify(eventsIn(gameFile(room)));
		const out = nicks.filter((x) => text.includes(`p2a: ${x.species}`));
		game.nicknames = { typed: nicks.length, cameOut: out.map((x) => x.species), leaked: nicks.filter((x) => text.includes(x.nick)).map((x) => x.nick) };
		if (!nicks.length || !out.length) game.problems.push(`NOT REACHED: none of their nicknamed Pokemon is in the saved game (${JSON.stringify(game.nicknames)})`);
		if (game.nicknames.leaked.length) game.problems.push(`the saved game holds a typed nickname: ${game.nicknames.leaked}`);
	}
	game.ok = !game.problems.length && !errors.length && game.decisions > 3 && game.autoplayButton === 0 && mine === game.sent && game.withSpeed >= game.decisions - game.forced - 1;
	failed += !game.ok;
	say(game);
}
await b.close();
process.exit(failed ? 1 : 0);
