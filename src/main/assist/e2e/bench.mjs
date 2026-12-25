// The test bench's browser half: the add-on AS PACKED (ASSIST_EXT = the unzipped zip), in a real Chromium, beside real
// battles on our own Showdown server against our own scripted opponent. Nobody else is played, and nothing is sent to
// the public server (its client page is loaded for its static files only, as in `lib.mjs`).
//   node bench.mjs --port=9741 --url=http://127.0.0.1:9381 --token=FILE --teams=FILE --profile=DIR --shots=DIR --out=FILE
//                  [--backend=box|browser] [--games=1] [--turns=60] [--pick=last] [--height=1000] [--at=1,2,4,7,11,16]
// The battles are played BY THE HARNESS, as a person would: it reads the panel's first pick and sends that choice through
// the page's own client. The add-on itself must never send one: every /choose frame on the socket is counted against
// the harness's own sends. Each decision is checked for numbers, timed, and some are photographed.
import fs from 'node:fs';
import { battleRooms, browser, challenge, configure, panel, showdown, sleep, startBot, until } from './lib.mjs';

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

const frames = [];
const p = await showdown(b, { port: o.port, name: `bench${tag}`, before: (q) => q.on('websocket', (ws) => {
	ws.on('framesent', (f) => frames.push(String(f.payload)));
}) });
let failed = 0;
for (let g = 0; g < Number(o.games || 1); g++) {
	const bot = await startBot({ port: o.port, name: `bbot${tag}${g}`, games: 1, seed: g + 1 });
	const before = await battleRooms(p);
	await challenge(p, { opponent: `bbot${tag}${g}`, team: teams[g % teams.length] });
	const room = await until(async () => (await battleRooms(p)).find((r) => !before.includes(r)), 60000, 'a battle to start');
	await p.evaluate((r) => window.app.focusRoom(r), room);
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
		game.withSpeed += !!v.speed;
		game.withGrid += v.grid > 0;
		game.autoplayButton += v.buttons.some((t) => /autoplay/i.test(t));
		for (const u of v.unknown) game.notCalculated[u.replace(/\s+/g, ' ')] = (game.notCalculated[u.replace(/\s+/g, ' ')] || 0) + 1;
		if (v.noNumbers) game.problems.push(`decision ${n}: ${/No damage numbers[^\n]*/.exec(v.text)[0]}`);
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
		if (SHOTS.has(n) || (forced && game.forced === 1)) {
			await sleep(700);                // let the client's picture catch up with the turn
			await p.screenshot({ path: `${o.shots}/bench_${BACKEND}_g${g}_d${n}${forced ? '_forced' : ''}.png` });
			const x = await look(p);
			await p.screenshot({ path: `${o.shots}/bench_${BACKEND}_g${g}_d${n}_panel.png`, clip: x.box });
		}
		// the person's move: the panel's first pick, sent through the page's own client
		const rqid = await p.evaluate((r) => window.app.rooms[r].request?.rqid ?? null, room);
		asked = Date.now();
		// (--pick=last plays the panel's last listed pick instead: a losing game, to see fainted Pokemon being replaced)
		const token = o.pick === 'last' && !forced ? v.tokens.at(-1) : v.tokens[0];
		await p.evaluate(({ r, t, q }) => window.app.send(`/choose ${t}${q === null ? '' : `|${q}`}`, r), { r: room, t: token, q: rqid });
		game.sent++;
	}
	bot.stop();
	const mine = frames.filter((f) => f.includes(`${room}|/choose `)).length;
	game.chooseFramesOnTheSocket = mine;
	const ms = game.ms.slice().sort((a, c) => a - c);
	game.ms = { first: game.ms[0], median: ms[Math.floor(ms.length / 2)], worst: ms.at(-1) };
	const errors = p.errors.filter((e) => !/AbortError: The play|NotAllowedError|NotSupportedError/.test(e));
	game.pageErrors = errors.slice(0, 3);
	game.ok = !game.problems.length && !errors.length && game.decisions > 3 && game.autoplayButton === 0 && mine === game.sent && game.withNumbers >= game.decisions - game.forced - 1;
	failed += !game.ok;
	say(game);
}
await b.close();
process.exit(failed ? 1 : 0);
