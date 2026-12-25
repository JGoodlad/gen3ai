// The demo as its audience uses it: the page `scripts/assist_demo.sh` prints, the three buttons, the packaged add-on.
//   node demo.mjs --page=http://IP:9722/ --url=http://IP:9371 --token=FILE --profile=DIR --shots=DIR [--only=watch,play,guess] [--video=DIR] [--plays=1]
import fs from 'node:fs';
import { browser, clickPanel, configure, panel, sleep, until } from './lib.mjs';

const o = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const OVER = /\bwon\.|ended in a tie/;
let failed = 0;
const say = (x) => {
	console.log(JSON.stringify(x));
	if (!x.ok) failed++;
};
const b = await browser({ profile: o.profile, viewport: { width: 1440, height: 860 }, video: o.video });
const cfg = await configure(b, { url: o.url, token: fs.readFileSync(o.token, 'utf8').trim() });
console.log('settings:', cfg.status);
const outside = [];
const ms = [];
const view = async (p) => {
	const v = (await panel(p)) || { text: '', rows: 0 };
	if (await p.evaluate(() => document.querySelectorAll('.ps-popup, .ps-overlay').length)) throw new Error('a popup of the client covers the game');
	const t = /, (\d+) ms/.exec(v.text);
	if (t && v.id && ms.at(-1)?.id !== v.id) ms.push({ id: v.id, ms: Number(t[1]) });
	return v;
};

async function open() {
	const p = await b.ctx.newPage();
	p.errors = [];
	p.on('pageerror', (e) => p.errors.push(String(e)));
	p.on('request', (r) => {
		const h = new URL(r.url()).host;
		if (/^http|^ws/.test(r.url()) && !h.startsWith(new URL(o.page).hostname)) outside.push(r.url());
	});
	await p.goto(o.page, { waitUntil: 'domcontentloaded' });
	await until(async () => /Everything is ready/.test(await p.textContent('#gd .st')), 30000, 'the page to be ready').catch(async (e) => {
		throw new Error(`${e.message}: ${await p.textContent('#gd .st')}`);
	});
	return p;
}
/** The panel's buttons: Autoplay must exist in the Watch scene and nowhere else. */
const autoplayButton = (p) => p.evaluate(() => [...(document.getElementById('gen3ai-panel')?.shadowRoot?.querySelectorAll('button') || [])].some((x) => /autoplay/i.test(x.textContent)));
const room = (p) => p.evaluate(() => Object.keys(window.app.rooms).find((r) => r.startsWith('battle-')));
/** Click one of the client's own buttons, the way a person does. */
const click = (p, i) => until(() => p.evaluate((n) => {
	const rm = Object.entries(window.app.rooms).find(([r]) => r.startsWith('battle-'))[1];
	rm.battle?.seekTurn?.(Infinity);
	const bs = [...rm.el.querySelectorAll('button[name=chooseMove]:not([disabled]):not(.disabled), button[name=chooseSwitch]:not([disabled]):not(.disabled)')].filter((x) => x.offsetParent);
	if (!bs.length) return null;
	bs[n % bs.length].click();
	return true;
}, i), 30000, 'the move buttons', 150);

const scenes = {
	async watch(p, n) {
		await p.click('#gd .card:nth-child(1)');
		await until(async () => /What we think/.test((await view(p)).text), 40000, 'the panel');
		await sleep(1500);
		await clickPanel(p, 'Autoplay');
		await p.mouse.move(700, 700);                                     // no tooltip over the picture
		const t0 = Date.now();
		let shot = false;
		let behind = null;
		const v = await until(async () => {
			const x = await view(p);
			if (!shot && /Turn [6-9]\b/.test(x.text)) {
				shot = true;
				await sleep(2500);
				await p.screenshot({ path: `${o.shots}/demo_watch.png` });
				// the picture must not fall behind what the panel is talking about
				const shown = await p.evaluate(() => Math.max(...[...document.querySelectorAll('.battle .turn')].map((t) => Number(/\d+/.exec(t.textContent)?.[0] || 0))));
				behind = Number(/Turn (\d+)/.exec((await view(p)).text)[1]) - shown;
			}
			return OVER.test(x.text) && x;
		}, 900000, 'the game to end', 250);
		const turns = Number(/Turn (\d+)/.exec(v.text)[1]);
		const s = (Date.now() - t0) / 1000;
		await sleep(5000);
		return { turns, seconds: Math.round(s), behind, seconds_a_turn: Math.round((10 * s) / turns) / 10, end: v.text.slice(0, 90), n };
	},
	async play(p) {
		await p.click('#gd .card:nth-child(2)');
		let turns = 0;
		let done = null;
		for (let k = 0; k < 300; k++) {
			const v = await until(async () => {
				const x = await view(p);
				return (OVER.test(x.text) || (/What we'd do/.test(x.text) && x.id && x.id !== done)) && x;
			}, 60000, 'the next turn');
			if (OVER.test(v.text)) return { turns, end: v.text.slice(0, 90) };
			if (await autoplayButton(p)) throw new Error('an Autoplay button outside the Watch scene');
			if (turns === 4) await p.screenshot({ path: `${o.shots}/demo_play.png` });
			if (turns === 6) {
				await p.reload({ waitUntil: 'domcontentloaded' });       // someone always presses reload
				await until(async () => (await view(p)).id, 30000, 'the game back after a reload');
			}
			done = v.id;
			await click(p, k * 3);
			turns++;
		}
		throw new Error('the game never ended');
	},
	async guess(p) {
		await p.click('#gd .card:nth-child(3)');
		let guesses = 0;
		let done = null;
		for (let k = 0; k < 400; k++) {
			const v = await until(async () => {
				const x = await view(p);
				return (OVER.test(x.text) || /What do you expect/.test(x.text) || (/What we'd do/.test(x.text) && !/Shown after/.test(x.text) && x.id && x.id !== done)) && x;
			}, 60000, 'the next turn');
			if (OVER.test(v.text)) return { guesses, tally: /You: \d+ right\s+Computer: \d+ right/.exec(v.text)?.[0], end: v.text.slice(0, 90) };
			if (await autoplayButton(p)) throw new Error('an Autoplay button outside the Watch scene');
			if (/What do you expect/.test(v.text)) {
				if (guesses === 2) await p.screenshot({ path: `${o.shots}/demo_guess.png` });
				await p.evaluate((i) => {
					const bs = document.getElementById('gen3ai-panel').shadowRoot.querySelectorAll('.opts button');
					if (bs.length) bs[i % (bs.length - 1)].click();
				}, guesses++);
				await sleep(150);
				if (guesses === 5) await p.screenshot({ path: `${o.shots}/demo_guess_after.png` });
				continue;
			}
			done = v.id;
			await click(p, k * 5);
			if (guesses >= Number(o.guesses || 25)) {
				const tally = /You: \d+ right\s+Computer: \d+ right/.exec((await view(p)).text)?.[0];
				await p.click('#gdbar button');                          // "End this game" goes back to the three buttons
				await until(async () => p.evaluate(() => !document.getElementById('gd').hidden && document.getElementById('gen3ai-panel').style.display === 'none'), 5000, 'the home page alone');
				return { guesses, tally, end: 'ended by the button' };
			}
		}
		throw new Error('the game never ended');
	},
};
try {
	for (const s of (o.only || 'watch,play,guess').split(',')) {
		for (let n = 0; n < (s === 'watch' ? Number(o.plays || 1) : 1); n++) {
			const p = await open();
			if (s === 'watch' && !n) await p.screenshot({ path: `${o.shots}/demo_home.png` });
			try {
				const r = await scenes[s](p, n);
				const popups = await p.evaluate(() => document.querySelectorAll('.ps-popup').length);
				say({ scene: s, popups, ok: !popups && p.errors.filter((e) => !/play\(\) request|NotAllowed|NotSupported/.test(e)).length === 0, ...r, errors: p.errors.slice(0, 3), video: o.video ? await p.video()?.path() : undefined });
			} catch (e) {
				await p.screenshot({ path: `${o.shots}/demo_fail_${s}.png` });
				say({ scene: s, ok: false, error: String(e), panel: (await view(p)).text.slice(0, 400) });
			}
			await p.close();
		}
	}
} finally {
	await b.close();
}
const t = ms.map((x) => x.ms).sort((x, y) => x - y);
console.log(JSON.stringify({ decisions: t.length, ms_median: t[t.length >> 1], ms_p95: t[Math.floor(t.length * 0.95)], ms_max: t.at(-1), outside: [...new Set(outside.map((u) => new URL(u).host))], n_outside: outside.length }));
process.exit(failed || outside.length ? 1 : 0);
