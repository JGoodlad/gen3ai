// The browser half of the add-on's proof: a real Chromium with the extension loaded, on a LOCAL Showdown server.
// Needs Playwright beside it (never in the repo or the shared environment): run with NODE_PATH / a cwd that has it.
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(path.join(process.cwd(), 'x.js'));
const { chromium } = require('playwright');
// ASSIST_EXT: the add-on to load (the unzipped zip, to test what is shipped). ASSIST_CHROME_ARGS: more Chromium flags (a proxy
// in front of the browser lets a test serve the demo's fixed ports from ports of its own).
export const EXT = process.env.ASSIST_EXT || path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../extension');
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export async function browser({ profile, ext = EXT, headless = true, viewport = { width: 1500, height: 900 }, args = [], video = null }) {
	const ctx = await chromium.launchPersistentContext(profile, { channel: 'chromium', headless, viewport, ...(video ? { recordVideo: { dir: video, size: viewport } } : {}),
		args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, ...args, ...(process.env.ASSIST_CHROME_ARGS || '').split(' ').filter(Boolean)] });
	const sw = ctx.serviceWorkers()[0] || await ctx.waitForEvent('serviceworker', { timeout: 20000 });
	return { ctx, id: new URL(sw.url()).host, close: () => ctx.close() };
}

/** Fill in the settings page as a person would. */
export async function configure(b, { url, token }) {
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
	return { page: p, status };
}

/** The Showdown client's own page (its static files come from the public site), talking to our server on `port`. */
export async function showdown(b, { port, name, before = () => {} }) {
	const origin = `https://localhost--${port}.psim.us`;
	await b.ctx.grantPermissions(['local-network-access'], { origin });
	const p = await b.ctx.newPage();
	// the public client's page is loaded for its static files only: no analytics, no ads, and no login server
	await p.route(/google-analytics|googletagmanager|intergient|venatus|doubleclick|googlesyndication|amazon-adsystem|action\.php|\/api\/login/, (r) => r.abort());
	// (on the page, not the context: a context route also stalls the extension's own background page)
	before(p);
	p.errors = [];
	p.on('pageerror', (e) => p.errors.push(String(e)));
	await p.goto(`${origin}/`, { waitUntil: 'domcontentloaded' });
	await p.waitForFunction(() => window.app?.socket?.readyState === 1 && window.app.user?.get('userid'), null, { timeout: 60000 });
	// a local name on a --no-security server: no login server is involved
	await p.evaluate((n) => window.app.send(`/trn ${n},0,`), name);
	await p.waitForFunction((n) => window.app.user.get('name') === n, name, { timeout: 20000 });
	return p;
}

export async function challenge(p, { opponent, team }) {
	await p.evaluate(({ o, t }) => {
		window.app.send(`/utm ${t}`);
		window.app.send(`/challenge ${o}, gen3ou`);
	}, { o: opponent, t: team });
}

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
	return r ? { room: r.querySelector('.p').dataset.room, id: r.querySelector('.p').dataset.decision, text: r.querySelector('.p').innerText, auto: !!r.querySelector('button.stop'), rows: r.querySelectorAll('.mine .n').length } : null;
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
export const battleRooms = (p) => p.evaluate(() => Object.keys(window.app.rooms).filter((r) => r.startsWith('battle-')));
export const ended = (p, room) => p.evaluate((r) => !!window.app.rooms[r]?.battle?.ended || !!window.app.rooms[r]?.battleEnded, room);
