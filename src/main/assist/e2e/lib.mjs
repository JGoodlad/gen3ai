// The browser half of the add-on's proof: a real Chromium with the extension loaded, on a LOCAL Showdown server.
// Needs Playwright beside it (never in the repo or the shared environment): run with NODE_PATH / a cwd that has it.
import { spawn } from 'node:child_process';
import dns from 'node:dns/promises';
import fs from 'node:fs';
import net from 'node:net';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(path.join(process.cwd(), 'x.js'));
const { chromium } = require('playwright');
// ASSIST_EXT: the add-on to load (the unzipped zip, to test what is shipped). ASSIST_CHROME_ARGS: more Chromium flags (a proxy
// in front of the browser lets a test serve the demo's fixed ports from ports of its own).
export const EXT = process.env.ASSIST_EXT || path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../extension');
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ASSIST_BESIDE: folders of OTHER add-ons to load beside ours (comma separated; never kept in the repo): the panel, the
// marks and the forfeit option must work with another add-on that hooks the client and draws on the page (Showdex).
// ASSIST_ONLY_HOSTS: with it, every host name but these (comma separated; `*.psim.us` style) and localhost resolves
// nowhere, for the page and for every add-on: a foreign add-on is run with the network it would phone cut off.
export async function browser({ profile, ext = EXT, headless = true, viewport = { width: 1500, height: 900 }, args = [], video = null }) {
	const all = [ext, ...(process.env.ASSIST_BESIDE || '').split(',').filter(Boolean)].join(',');
	const only = (process.env.ASSIST_ONLY_HOSTS || '').split(',').filter(Boolean);
	const cut = only.length ? [`--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, ${only.map((h) => `EXCLUDE ${h}`).join(', ')}`] : [];
	const ctx = await chromium.launchPersistentContext(profile, { channel: 'chromium', headless, viewport, ...(video ? { recordVideo: { dir: video, size: viewport } } : {}),
		args: [`--disable-extensions-except=${all}`, `--load-extension=${all}`, ...cut, ...args, ...(process.env.ASSIST_CHROME_ARGS || '').split(' ').filter(Boolean)] });
	// ours among them: the one whose manifest says so
	const ours = async () => {
		for (const sw of ctx.serviceWorkers()) {
			if (/^gen3ai/.test(await sw.evaluate(() => chrome.runtime.getManifest().name).catch(() => ''))) return sw;
		}
		return null;
	};
	const sw = await until(ours, 20000, 'the add-on\'s service worker');
	return { ctx, id: new URL(sw.url()).host, close: () => ctx.close(), beside: ctx.serviceWorkers().length - 1 };
}

/** The owner's save-only service (`python -m main.assist save`): the add-on tries this port on the box's HOST before the
 *  box's own address, whatever port the test service is on. */
const OWNERS_SAVE_PORT = 9372;

/**
 * A test browser must never be given a box address on whose host that port answers: its test games would be offered
 * to the owner's save service (it refuses them, having another token, and they are then saved nowhere). On this box
 * that rules out 127.0.0.1 and the home-network address. Run the test service behind another loopback address
 * (a forwarder from 127.0.0.3 to it) and give that. Throws, with what to do, when the port answers.
 */
export async function refuseOwnersSavePort(url) {
	const host = new URL(url).hostname.replace(/^\[|\]$/g, '');
	const { address } = await dns.lookup(host);
	// (asked of the kernel's own table of listening sockets, never by connecting: nothing is sent to that service)
	let table;
	try {
		table = fs.readFileSync('/proc/net/tcp', 'utf8') + fs.readFileSync('/proc/net/tcp6', 'utf8');
	} catch {
		throw new Error(`cannot tell whether port ${OWNERS_SAVE_PORT} listens on ${host} (no /proc/net/tcp here): give the test service an address of its own`);
	}
	const hex4 = (ip) => ip.split('.').reverse().map((x) => Number(x).toString(16).padStart(2, '0')).join('').toUpperCase();
	const listens = table.split('\n').map((ln) => ln.trim().split(/\s+/)).some(([, local, , state]) => {
		if (state !== '0A' || !local) return false;                  // 0A: listening
		const [addr, port] = local.split(':');
		if (parseInt(port, 16) !== OWNERS_SAVE_PORT) return false;
		return /^0+$/.test(addr) || (net.isIPv4(address) && (addr === hex4(address) || addr.endsWith(`0000FFFF${hex4(address)}`))) || !net.isIPv4(address);
	});
	if (listens) {
		throw new Error(`port ${OWNERS_SAVE_PORT} listens on ${host}: that is the owner's save service, and a test browser given ${url} would offer it this test's games. `
			+ 'Give the test service another loopback address (a forwarder from 127.0.0.3) and pass that.');
	}
}

/**
 * Fill in the settings page as a person would. `others`: switch on "save other games too" (the default here: a test
 * browser plays on our own server, which is not Showdown, so its games are saved only as test games, into the service's
 * folder for them, never the owner's). `others: false` leaves the add-on as it comes.
 */
export async function configure(b, { url, token, others = true }) {
	await refuseOwnersSavePort(url);
	// a fresh install opens the settings page by itself (and would reload one opened here a moment earlier): use that one
	const mine = () => b.ctx.pages().find((x) => x.url().endsWith('/options.html'));
	const p = await until(mine, 5000, 'the settings tab').catch(() => b.ctx.newPage());
	await p.goto(`chrome-extension://${b.id}/options.html`);
	let loads = 0;
	p.on('load', () => loads++);
	await p.fill('#url', url);
	await p.fill('#token', token);
	await p.click('#box button');
	await until(async () => /^Connected|did not|wrong/.test(await p.textContent('#status')), 30000, 'the settings page').catch(async (e) => {
		throw new Error(`${e.message}: ${await p.textContent('#status')} (the page loaded ${loads} more times)`);
	});
	const status = await p.textContent('#status');
	if (others) {
		await p.check('#saveOthers');
		// (the core has it once the page is drawn again from its state: the line under the switch is written only then)
		await until(async () => (await p.isChecked('#saveOthers')) && (await p.textContent('#others')).trim() !== '', 10000, 'the setting "save other games too"');
	}
	return { page: p, status };
}

// THE REQUEST ID AS THE REAL SITE SENDS IT. On the public site a choice goes out as `/choose switch 2|2.<16 hex digits>`:
// the request's number, a dot, and text that is new with every message; our own servers know only the number. 1.2.2
// dropped every choice of a real game over this, and no local test could see it. So every run through this page uses
// that form: the page's own `app.send` (the one path the client's buttons, and this harness, send through) adds a dot and
// RANDOM text to the request id of every choice and undo, and it is taken off again between the page and our server.
// The text is made here and nowhere else; a real one is never copied, kept or reused.
const SUFFIX_ON_THE_WIRE = /(\|\/(?:choose|move|switch|undo|team)\b[^|"\\]*\|\d+)\.[0-9a-f]{16}(?=["\\]|$)/g;
export const stripSuffix = (frame) => (typeof frame === 'string' ? frame.replace(SUFFIX_ON_THE_WIRE, '$1') : frame);

/** The Showdown client's own page (its static files come from the public site), talking to our server on `port`.
 *  `p.sent` and `p.received`: every frame the page sent (as the page sent it, suffix and all) and was sent.
 *  `client`: 'older' (the site's own page, `window.app`) or 'newer' (the Preact client at `/preactalpha`, `window.PS`).
 *  The helpers below (`battleRooms`, `challenge`, `focusRoom`, `choose`, `battleOver`) work on either. */
export async function showdown(b, { port, name, before = () => {}, suffix = true, client = 'older' }) {
	const origin = `https://localhost--${port}.psim.us`;
	await b.ctx.grantPermissions(['local-network-access'], { origin });
	const p = await b.ctx.newPage();
	p.sent = [];
	p.received = [];
	// (`p.hold = true`: the choices the page sends, and its take-backs, are kept in `p.held` and never reach the server, so
	// that a test can click every button of one decision for real, each followed by the client's own Cancel)
	p.hold = false;
	p.held = [];
	await p.routeWebSocket(/\/showdown\//, (ws) => {
		const server = ws.connectToServer();
		ws.onMessage((m) => {
			p.sent.push(String(m));
			if (p.hold && /\|\/(choose|undo|cancel)\b/.test(String(m))) {
				p.held.push(String(m));
				return;
			}
			server.send(stripSuffix(m));
		});
		server.onMessage((m) => {
			p.received.push(String(m));
			ws.send(m);
		});
	});
	// the public client's page is loaded for its static files only: no analytics, no ads, and no login server
	await p.route(/google-analytics|googletagmanager|intergient|venatus|doubleclick|googlesyndication|amazon-adsystem|action\.php|\/api\/login/, (r) => r.abort());
	// (on the page, not the context: a context route also stalls the extension's own background page)
	before(p);
	// (in every load of the page, a reload included: the client's `app.send` is wrapped as soon as the client has made it)
	if (suffix) {
		await p.addInitScript(() => {
			const random = () => Array.from(crypto.getRandomValues(new Uint8Array(8)), (x) => x.toString(16).padStart(2, '0')).join('');
			const wrap = setInterval(() => {
				const app = window.app || window.PS;         // (the older client's object, or the newer one's: both send through `send(text, room)`)
				if (!app?.send || app.send.suffixed) return;
				const send = app.send.bind(app);
				app.send = (data, room) => send(typeof data === 'string' ? data.replace(/^(\/(?:choose|move|switch|undo|team)\b[^|]*\|\d+)$/, (all) => `${all}.${random()}`) : data, room);
				app.send.suffixed = true;
				clearInterval(wrap);
			}, 20);
		});
	}
	p.errors = [];
	p.on('pageerror', (e) => p.errors.push(String(e)));
	p.client = client;
	if (client === 'newer') {
		await p.goto(`${origin}/preactalpha`, { waitUntil: 'domcontentloaded' });
		await p.waitForFunction(() => !!window.PS?.connection?.connected, null, { timeout: 60000 });
		await p.evaluate((n) => window.PS.send(`/trn ${n},0,`), name);
		await p.waitForFunction((n) => window.PS.user.name === n, name, { timeout: 20000 });
		return p;
	}
	await p.goto(`${origin}/`, { waitUntil: 'domcontentloaded' });
	await p.waitForFunction(() => window.app?.socket?.readyState === 1 && window.app.user?.get('userid'), null, { timeout: 60000 });
	// a local name on a --no-security server: no login server is involved
	await p.evaluate((n) => window.app.send(`/trn ${n},0,`), name);
	await p.waitForFunction((n) => window.app.user.get('name') === n, name, { timeout: 20000 });
	return p;
}

export async function challenge(p, { opponent, team }) {
	await p.evaluate(({ o, t }) => {
		const c = window.app || window.PS;
		c.send(`/utm ${t}`);
		c.send(`/challenge ${o}, gen3ou`);
	}, { o: opponent, t: team });
}
/** Bring a battle's room to the front, as a click on its tab does. */
export const focusRoom = (p, room) => p.evaluate((r) => (window.app || window.PS).focusRoom(r), room);
/** A choice as the harness sends it, through the client's own `send` (so with the request id in the real site's form). */
export const choose = (p, room, token) => p.evaluate(({ r, t }) => {
	const c = window.app || window.PS;
	c.send(`/choose ${t}|${c.rooms[r].request.rqid}`, r);
}, { r: room, t: token });
/** Whether the page still holds this battle as one that is going on. */
export const battleOn = (p, room) => p.evaluate((r) => {
	const rm = (window.app || window.PS).rooms[r];
	return !!rm && !(rm.battleEnded || rm.battle?.ended);
}, room);

/** A scripted opponent of our own (`bot.py`), stopped with this process. */
export async function startBot({ port, name, games = 1, seed = 1, team = null, script = null, challenge: who = null, python = process.env.PY || 'python3' }) {
	const c = spawn(python, ['-m', 'main.assist.e2e.bot', '--port', port, '--name', name, '--games', games, '--seed', seed, ...(team ? ['--team', team] : []),
		...(script ? ['--script', script] : []), ...(who ? ['--challenge', who] : [])].map(String), { stdio: ['ignore', 'pipe', 'inherit'] });
	const out = [];
	c.stdout.on('data', (d) => out.push(...String(d).split('\n').filter(Boolean)));
	process.on('exit', () => c.kill());
	await until(() => out.includes('ready'), 60000, `the bot ${name}`);
	return { out, stop: () => c.kill() };
}

/** The panel as text and parts (its shadow root is open). */
export const panel = (p) => p.evaluate(() => {
	const r = document.getElementById('gen3ai-panel')?.shadowRoot;
	return r ? { room: r.querySelector('.p').dataset.room, id: r.querySelector('.p').dataset.decision, text: r.querySelector('.p').innerText, auto: !!r.querySelector('button.stop'), rows: r.querySelectorAll('.mine .n').length,
		detail: r.querySelector('[data-detail]')?.title || null } : null;
});
export const clickPanel = (p, text) => p.evaluate((t) => {
	const r = document.getElementById('gen3ai-panel').shadowRoot;
	const b = [...r.querySelectorAll('button')].find((x) => x.textContent.trim() === t);
	if (!b) throw new Error(`no button ${t}`);
	b.click();
}, text);
export const until = async (fn, ms, what, every = 200) => {
	const end = Date.now() + ms;
	for (;;) {
		const v = await fn();
		if (v) return v;
		if (Date.now() > end) throw new Error(`timed out waiting for ${what}`);
		await sleep(every);
	}
};
export const battleRooms = (p) => p.evaluate(() => Object.keys((window.app || window.PS).rooms).filter((r) => r.startsWith('battle-')));
export const ended = (p, room) => p.evaluate((r) => !!window.app.rooms[r]?.battle?.ended || !!window.app.rooms[r]?.battleEnded, room);

/**
 * Our pick on the client's OWN buttons (`extension/buttons.js`), read from outside the add-on: what its layer holds now
 * (rings, ranks) and the client's own move and switch buttons that are on screen, each with the token the panel would
 * name it by. Either public client.
 */
export const onButtons = (p, room) => p.evaluate((r) => {
	const rect = (e) => { const b = e.getBoundingClientRect(); return { x: b.x, y: b.y, w: b.width, h: b.height }; };
	const id = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '');
	const root = document.getElementById('gen3ai-buttons')?.shadowRoot;
	const rm = document.getElementById(`room-${r}`);
	const own = [...(rm?.querySelectorAll('.movemenu button, .switchmenu button') || [])].filter((b) => b.getClientRects().length).map((b) => {
		const mv = /^move\|(.*)\|\d+$/.exec(b.getAttribute('data-tooltip') || '');
		return { token: mv ? `move ${id(mv[1])}` : `switch ${b.textContent.trim()}`, off: b.disabled || /\bdisabled\b/.test(b.className) || b.getAttribute('aria-disabled') === 'true', rect: rect(b) };
	});
	// where the client's own words stand in its controls: a rank must cover none of them
	const words = [];
	const box = rm?.querySelector('.battle-controls');
	if (box) {
		const walk = document.createTreeWalker(box, NodeFilter.SHOW_TEXT);
		const range = document.createRange();
		for (let n = walk.nextNode(); n; n = walk.nextNode()) {
			if (!n.nodeValue.trim()) continue;
			range.selectNodeContents(n);
			for (const b of range.getClientRects()) if (b.width > 0 && b.height > 0) words.push({ x: b.x, y: b.y, w: b.width, h: b.height });
		}
	}
	return { own, words, h: innerHeight, space: !!document.querySelector('style[data-gen3ai=space]'), rings: [...(root?.querySelectorAll('.ring') || [])].map((e) => ({ token: e.dataset.token, dashed: e.classList.contains('dashed'), rect: rect(e) })),
		ranks: [...(root?.querySelectorAll('.rank') || [])].map((e) => ({ token: e.dataset.token, n: Number(e.querySelector('span')?.textContent), text: e.textContent, through: e.classList.contains('through'), title: e.title, rect: rect(e) })) };
}, room);

/**
 * What is wrong with what `onButtons` saw, given the panel's picks in the order it lists them (`tokens`): [] when the
 * ring is on the client's button for the first pick and nowhere else (no ring when that button cannot be pressed),
 * every rank stands for the pick of that number (as far as the panel lists them: it folds the lower ones away in a
 * small window), just above or below its own button and over no button and no words of the client's.
 */
export function outlineProblems(x, tokens) {
	const out = [];
	// the room the add-on puts between the client's buttons never breaks a row or pushes a button out of view
	for (const kind of ['move ', 'switch ']) {
		const row = x.own.filter((b) => b.token.startsWith(kind));
		if (row.some((b) => Math.abs(b.rect.y - row[0].rect.y) > 0.6)) out.push(`the client's ${kind}buttons are not in one row`);
	}
	if (x.space && x.h >= 700 && x.own.some((b) => b.rect.y + b.rect.h > x.h + 0.5)) out.push('a button of the client\'s is out of view');
	// (the request names Return and Frustration with their power, and the client's button carries that name: "Return 102")
	const bare = (t) => t.replace(/^(move (?:return|frustration))\d+$/, '$1');
	const same = (a, b) => bare(a) === bare(b) || (a.startsWith('move hiddenpower') && b.startsWith('move hiddenpower'));
	const button = (t) => x.own.find((b) => !b.off && same(b.token, t));
	const first = tokens[0] && button(tokens[0]);
	if (first) {
		const g = x.rings[0]?.rect;
		const b = first.rect;
		if (x.rings.length !== 1 || !same(x.rings[0].token, tokens[0])) out.push(`${x.rings.length} rings (${x.rings.map((q) => q.token)}), the first pick is ${tokens[0]}`);
		else {
			// round the button where the page has the room for it, else inside the button's own edge
			const o = x.space ? 3 : 0;
			if (Math.abs(g.x - (b.x - o)) > 1 || Math.abs(g.y - (b.y - o)) > 1 || Math.abs(g.w - (b.w + 2 * o)) > 1 || Math.abs(g.h - (b.h + 2 * o)) > 1) out.push(`the ring is not ${o ? 'round' : 'on the edge of'} the button of ${tokens[0]}`);
		}
	} else if (x.rings.length) out.push(`a ring (${x.rings[0].token}) though the first pick (${tokens[0]}) has no button that can be pressed`);
	for (const q of x.ranks) {
		const b = button(q.token)?.rect;
		const hits = (o) => q.rect.x < o.x + o.w && q.rect.x + q.rect.w > o.x && q.rect.y < o.y + o.h && q.rect.y + q.rect.h > o.y;
		if (![1, 2, 3].includes(q.n) || (tokens[q.n - 1] ? !same(tokens[q.n - 1], q.token) : tokens.includes(q.token))) out.push(`rank ${q.n} on ${q.token}, the panel lists ${tokens.slice(0, 3)}`);
		else if (!b) out.push(`rank ${q.n} (${q.token}) has no button`);
		else if ((q.rect.y + q.rect.h > b.y + 0.5 && q.rect.y < b.y + b.h - 0.5) || q.rect.x < b.x - 0.5 || q.rect.x + q.rect.w > b.x + b.w + 0.5) out.push(`rank ${q.n} is not just above or below its own button`);
		else if (x.own.some((o) => hits(o.rect))) out.push(`rank ${q.n} lies over a button`);
		else if ((x.words || []).some(hits)) out.push(`rank ${q.n} covers words of the client's`);
		if (!/A preference, not a chance of winning\./.test(q.title)) out.push(`rank ${q.n} does not say what it is`);
	}
	return out;
}
