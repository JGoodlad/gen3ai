// The browser proof (README.md "For developers"). One Chromium, our own Showdown server, our own scripted opponents.
//   node proof.mjs --port=9721 --url=… --token=FILE --teams=FILE --profile=DIR --shots=DIR --out=FILE [--only=a,b] [--games=20]
// --backend=browser|box (default browser); --stopbox=PID stops the box once the model is stored.
// Scenarios: autoplay (N whole games), advise (a whole game clicked by hand), reload (mid-battle), two (battles at once),
// guess (guess-first mode). Each prints one JSON line; any page error, dead battle or missing advice fails it.
import fs from 'node:fs';
import { battleRooms, browser, challenge, clickPanel, configure, panel, showdown, sleep, startBot, until } from './lib.mjs';

const o = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const teams = JSON.parse(fs.readFileSync(o.teams));
const want = o.only ? o.only.split(',') : ['autoplay', 'advise', 'reload', 'two', 'guess'];
const tag = Date.now().toString(36).slice(-6);
let nBot = 0;
let failed = 0;
const taps = [];
const say = (x) => {
	console.log(JSON.stringify(x));
	if (o.out) fs.appendFileSync(o.out, `${JSON.stringify(x)}\n`);
	if (!x.ok) failed++;
};
const OVER = /\bwon\.|ended in a tie/;
const BAD = /cannot|can no longer|halted|did not see|stopped|failed on this|not answer/;

/** Every websocket frame the page itself got and sent, seen from outside the extension. */
function tap(p, sink) {
	taps.push(sink);
	p.on('websocket', (ws) => {
		ws.on('framereceived', (f) => sink.push({ in: String(f.payload) }));
		ws.on('framesent', (f) => sink.push({ out: String(f.payload) }));
	});
}
const newBot = async (games = 1) => {
	const name = `asb${tag}${nBot++}`;
	return { name, ...(await startBot({ port: o.port, name, games, seed: nBot })) };
};
const newRoom = async (p, before) => until(async () => (await battleRooms(p)).find((r) => !before.includes(r)), 60000, 'a battle to start');
const show = (p, room) => p.evaluate((r) => window.app.focusRoom(r), room);
const view = async (p) => (await panel(p)) || { text: '', rows: 0 };
// ad iframes and the client's own sound errors are not ours
const pageErrors = (p) => p.errors.filter((e) => !/AbortError: The play|NotAllowedError|NotSupportedError/.test(e));

const b = await browser({ profile: o.profile, args: o.lan ? ['--allow-running-insecure-content', '--disable-web-security'] : [] });
const cfg = await configure(b, { url: o.url, token: fs.readFileSync(o.token, 'utf8').trim() });
if (!/^Connected/.test(cfg.status)) throw new Error(`settings: ${cfg.status}`);
await cfg.page.screenshot({ path: `${o.shots}/options.png`, fullPage: true });
const BACKEND = o.backend || 'browser';
await cfg.page.evaluate((v) => document.querySelector(`#b-${v}`).click(), BACKEND);
await cfg.page.fill('#delay', '0');              // the proof plays at full speed; people get a pause
await cfg.page.press('#delay', 'Tab');
await sleep(500);
if (BACKEND === 'browser') {
	const t = Date.now();
	await until(async () => /In this browser \(/.test(await cfg.page.textContent('#models')), 120000, 'the model to be downloaded');
	console.log(`model stored after ${Date.now() - t} ms`);
	await cfg.page.screenshot({ path: `${o.shots}/options_browser.png`, fullPage: true });
}
if (o.stopbox) {
	// the box goes away: everything after this is the browser alone
	process.kill(Number(o.stopbox), 'SIGTERM');
	await sleep(1500);
	console.log(`box stopped: ${await fetch(o.url).then(() => 'STILL ANSWERS', () => 'no answer')}`);
}

const run = {
	// A line the reader does not know (planted on the page's own socket) stops all advice, in the next battle too, until
	// the box's halt is cleared. --halt=FILE is the service's $GEN3AI_LIVE_HALT_FILE, a test file of its own.
	async halt() {
		const bots = [await newBot(), await newBot(), await newBot()];
		const p = await showdown(b, { port: o.port, name: `asu${tag}h` });
		const start = async (i, seen) => {
			await challenge(p, { opponent: bots[i].name, team: teams[10 + i] });
			const room = await newRoom(p, seen);
			await show(p, room);
			return room;
		};
		const shows = (room, re, what) => until(async () => {
			const x = await view(p);
			return x.room === room && re.test(x.text) && x;
		}, 60000, what);
		const r1 = await start(0, []);
		await until(async () => (await view(p)).rows, 60000, 'advice');
		await p.evaluate((r) => window.app.socket.dispatchEvent(new MessageEvent('message', { data: `>${r}\n|zzplanted|p2a: X` })), r1);
		const v1 = await shows(r1, /zzplanted/, 'the refusal');
		await p.screenshot({ path: `${o.shots}/halt_${BACKEND}.png` });
		const r2 = await start(1, [r1]);
		const v2 = await shows(r2, /All advice is off/, 'the next battle refused');
		const marker = JSON.parse(fs.readFileSync(o.halt, 'utf8'));
		fs.unlinkSync(o.halt);                                    // what `main.live.halt clear` does once the fix is in
		await cfg.page.bringToFront();
		await cfg.page.click('#check');
		await until(async () => !/halted/.test(await cfg.page.textContent('#status')), 20000, 'the halt to clear');
		await p.bringToFront();
		const r3 = await start(2, [r1, r2]);
		const v3 = await until(async () => {
			const x = await view(p);
			return x.room === r3 && x.rows && x;
		}, 60000, 'advice after the clear');
		bots.forEach((x) => x.stop());
		say({ scenario: 'halt', backend: BACKEND, ok: !v1.rows && !v2.rows && v3.rows > 0 && marker.battle_id === r1 && marker.offending_lines.includes('|zzplanted|p2a: X'),
			entry: marker.entry_point, lines: marker.stream_total_lines });
		await p.close();
	},

	// "Best available" follows the box's hand-set file. --catalogue=FILE is the service's $GEN3AI_ASSIST_CATALOGUE.
	async catalogue() {
		const was = fs.readFileSync(o.catalogue, 'utf8');
		const obj = JSON.parse(was);
		const other = obj.models.find((m) => m.id !== obj.best);
		fs.writeFileSync(o.catalogue, JSON.stringify({ ...obj, best: other.id }));
		await cfg.page.bringToFront();
		await cfg.page.click('#check');
		const t = await until(async () => {
			const x = await cfg.page.textContent('#models');
			return x.includes(`now ${other.name}.`) && (BACKEND === 'box' || (x.match(/In this browser \(/g) || []).length === 2) && x;
		}, 120000, 'the new best to arrive');
		const bot = await newBot();
		const p = await showdown(b, { port: o.port, name: `asu${tag}c` });
		await challenge(p, { opponent: bot.name, team: teams[12] });
		const v = await until(async () => {
			const x = await view(p);
			return x.rows && x;
		}, 60000, 'advice from the new best');
		fs.writeFileSync(o.catalogue, was);
		bot.stop();
		say({ scenario: 'catalogue', backend: BACKEND, ok: v.text.includes(`${other.name}, `) && !!t, now: other.name });
		await p.close();
	},

	// the newer Showdown client, whose socket lives in a worker
	async newclient() {
		const bot = await newBot();
		const name = `asu${tag}n`;
		const origin = `https://localhost--${o.port}.psim.us`;
		await b.ctx.grantPermissions(['local-network-access'], { origin });
		const p = await b.ctx.newPage();
		p.errors = [];
		p.on('pageerror', (e) => p.errors.push(String(e)));
		await p.route(/google-analytics|googletagmanager|intergient|venatus|doubleclick|googlesyndication|amazon-adsystem|action\.php|\/api\/login/, (r) => r.abort());
		await p.goto(`${origin}/newclient`, { waitUntil: 'domcontentloaded' });
		await p.waitForFunction(() => window.PS?.connection?.connected && window.PS.user?.userid, null, { timeout: 60000 });
		await p.evaluate((n) => window.PS.send(`/trn ${n},0,`), name);
		await p.waitForFunction((n) => window.PS.user.name === n, name, { timeout: 20000 });
		const how = await p.evaluate(() => (window.PS.connection.worker ? 'worker' : 'page'));
		await p.evaluate(({ o: opp, t }) => {
			window.PS.send(`/utm ${t}`);
			window.PS.send(`/challenge ${opp}, gen3ou`);
		}, { o: bot.name, t: teams[9] });
		await until(async () => (await view(p)).rows, 60000, `advice (${(await view(p)).text.slice(0, 200)})`);
		await p.screenshot({ path: `${o.shots}/newclient.png` });
		await clickPanel(p, 'Autoplay');
		const v = await until(async () => {
			const x = await view(p);
			return (OVER.test(x.text) || BAD.test(x.text)) && x;
		}, 300000, 'the game to end');
		bot.stop();
		say({ scenario: 'newclient', backend: BACKEND, socket: how, ok: OVER.test(v.text), end: v.text.slice(0, 120), errors: p.errors.slice(0, 3) });
		await p.close();
	},

	// A server that is not this machine counts as public: the rules are shown once, advice works, autoplay is refused.
	// (Our own server under its network address; the real public site is never logged in to.)
	async public() {
		const bot = await newBot();
		const name = `asu${tag}p`;
		const p = await showdown(b, { port: o.port, name, before: (q) => q.route(/oldclient\/client\.js/, async (r) => {
			const res = await r.fetch();
			await r.fulfill({ response: res, body: (await res.text()).replace("'ws://' + Config.server.host", `'ws://${o.lan}'`) });
		}) });
		await challenge(p, { opponent: bot.name, team: teams[7] });
		await newRoom(p, []);
		let v = await until(async () => {
			const x = await view(p);
			return /Before you use this/.test(x.text) && x;
		}, 60000, 'the rules');
		await p.screenshot({ path: `${o.shots}/public_rules.png` });
		const hidden = !v.rows && /ghosting/.test(v.text);
		await clickPanel(p, 'I have read this');
		v = await until(async () => {
			const x = await view(p);
			return x.rows && x;
		}, 30000, 'advice after the rules');
		await clickPanel(p, 'Autoplay');
		v = await until(async () => {
			const x = await view(p);
			return /Autoplay is off/.test(x.text) && x;
		}, 30000, 'the refusal');
		await p.screenshot({ path: `${o.shots}/public_refused.png` });
		const sent = await p.evaluate(() => window.app.curRoom.choice?.waiting || false);
		await p.reload({ waitUntil: 'domcontentloaded' });
		bot.stop();
		say({ scenario: 'public', ok: hidden && !v.auto && v.rows > 0 && !sent && /responsibility/.test(v.text), refusal: /Autoplay is off[^\n]*/.exec(v.text)[0].slice(0, 400) });
		await p.close();
	},

	async autoplay() {
		const games = Number(o.games || 20);
		const bot = await newBot(games);
		const name = `asu${tag}a`;
		const frames = [];
		const p = await showdown(b, { port: o.port, name, before: (q) => tap(q, frames) });
		const res = [];
		let left = await battleRooms(p);
		for (let g = 0; g < games; g++) {
			const t0 = Date.now();
			await challenge(p, { opponent: bot.name, team: teams[g % teams.length] });
			const room = await newRoom(p, left);
			left = await battleRooms(p);
			// from the second game on autoplay is already running, and may be done before this script looks
			await until(async () => {
				const x = await view(p);
				return x.room === room && (x.rows || OVER.test(x.text));
			}, 60000, 'the first advice');
			if (g === 0) await clickPanel(p, 'Autoplay');
			let v;
			let shot = false;
			await until(async () => {
				v = await view(p);
				if (!shot && /Turn (1\d|2\d)/.test(v.text) && v.rows) {
					shot = true;
					await p.screenshot({ path: `${o.shots}/autoplay_${BACKEND}.png` });
				}
				return v.room === room && (OVER.test(v.text) || BAD.test(v.text));
			}, 400000, `game ${g + 1} to end`, 100);
			res.push({ room, over: OVER.test(v.text), won: v.text.includes(`${name} won.`), turn: Number(/Turn (\d+)/.exec(v.text)?.[1]), s: Math.round((Date.now() - t0) / 100) / 10,
				...(OVER.test(v.text) ? {} : { text: v.text.slice(0, 300) }) });
			if (!OVER.test(v.text)) break;
		}
		bot.stop();
		if (o.frames) fs.writeFileSync(o.frames, JSON.stringify({ name, frames }));
		say({ scenario: 'autoplay', backend: BACKEND, ok: res.length === games && res.every((r) => r.over) && !pageErrors(p).length, games: res.length,
			won: res.filter((r) => r.won).length, turns: res.reduce((s, r) => s + (r.turn || 0), 0), errors: pageErrors(p), res });
		await p.close();
	},

	// the player clicks the client's own buttons; the add-on only advises
	async advise({ reload = false, guess = false, name: label = 'advise' } = {}) {
		const bot = await newBot();
		const name = `asu${tag}${label[0]}`;
		const frames = [];
		let p = await showdown(b, { port: o.port, name, before: (q) => tap(q, frames) });
		await challenge(p, { opponent: bot.name, team: teams[3] });
		const room = await newRoom(p, []);
		let advised = 0;
		let clicks = 0;
		let reloads = 0;
		let guesses = 0;
		let last = '';
		let done = null;                       // the decision already answered: its advice may still be on screen for a moment
		let v = await until(async () => {
			const x = await view(p);
			return x.text && x;
		}, 60000, 'the panel');
		if (guess) await p.evaluate(() => document.getElementById('gen3ai-panel').shadowRoot.querySelector('.foot input[data-key=guess]').click());
		for (let k = 0; k < 400; k++) {
			v = await until(async () => {
				const x = await view(p);
				if (OVER.test(x.text) || BAD.test(x.text)) return x;
				if (guess && /What do you expect/.test(x.text)) return x;
				return x.rows && x.id !== done && !/You have chosen/.test(x.text) ? x : null;
			}, 60000, `advice after ${advised} turns (${(await view(p)).text.slice(0, 200)})`, 60);
			if (OVER.test(v.text) || BAD.test(v.text)) break;
			if (guess && /What do you expect/.test(v.text)) {
				if (guesses === 2) await p.screenshot({ path: `${o.shots}/guess_first.png` });
				if (/a guess|% a move/.test(v.text)) throw new Error('the prediction is visible before the guess');
				await p.evaluate((i) => {
					const bs = document.getElementById('gen3ai-panel').shadowRoot.querySelectorAll('.opts button');
					if (bs.length) bs[i % (bs.length - 1)].click();
				}, guesses);
				guesses++;
				continue;
			}
			advised++;
			if (advised === 9) await p.screenshot({ path: `${o.shots}/${label}_mid.png` });
			if (guess && advised === 12) await p.screenshot({ path: `${o.shots}/guess_after.png` });
			if (reload && [4, 9].includes(advised)) {
				await p.reload({ waitUntil: 'domcontentloaded' });
				await p.waitForFunction(() => window.app?.socket?.readyState === 1 && window.app.user?.get('userid'), null, { timeout: 60000 });
				await sleep(1200);                 // the page has joined the room as a guest by now, as a real reload does
				await p.evaluate((n) => window.app.send(`/trn ${n},0,`), name);
				await p.waitForFunction((n) => window.app.user.get('name') === n, name, { timeout: 20000 });
				reloads++;
				await until(async () => (await view(p)).rows, 30000, `advice after reload ${reloads}: ${(await view(p)).text.slice(0, 300)}`);
				await p.screenshot({ path: `${o.shots}/after_reload.png` });
			}
			// click one of the client's own buttons, as a player would
			const clicked = await until(() => p.evaluate(({ r, i }) => {
				const rm = window.app.rooms[r];
				rm.battle?.seekTurn?.(Infinity);
				const bs = [...rm.el.querySelectorAll('button[name=chooseMove]:not([disabled]):not(.disabled), button[name=chooseSwitch]:not([disabled]):not(.disabled)')].filter((x) => x.offsetParent);
				if (!bs.length) return null;
				const x = bs[i % bs.length];
				x.click();
				return x.textContent.trim();
			}, { r: room, i: k * 7 }), 30000, 'the client\'s buttons', 100);
			clicks++;
			done = v.id;
			last = clicked;
		}
		await p.screenshot({ path: `${o.shots}/${label}_end.png` });
		const sent = frames.filter((f) => f.out && f.out.includes('/choose')).length;
		if (o.frames) fs.writeFileSync(`${o.frames}.${label}`, JSON.stringify({ name, frames }));
		bot.stop();
		// a click the server turned down (trapped) is clicked again, so clicks may exceed decisions; the add-on sent none itself
		say({ scenario: label, backend: BACKEND, ok: OVER.test(v.text) && sent === clicks && !pageErrors(p).length && (!reload || reloads === 2) && (!guess || guesses > 3), room, advised, clicks, sent, reloads,
			guesses, end: v.text.slice(0, 260), last, errors: pageErrors(p) });
		if (guess) await p.evaluate(() => document.getElementById('gen3ai-panel').shadowRoot.querySelector('.foot input[data-key=guess]').click());
		await p.close();
	},
	reload() { return this.advise({ reload: true, name: 'reload' }); },
	guess() { return this.advise({ guess: true, name: 'guess' }); },

	async two() {
		const bots = [await newBot(), await newBot()];
		const name = `asu${tag}t`;
		const p = await showdown(b, { port: o.port, name });
		await challenge(p, { opponent: bots[0].name, team: teams[5] });
		const r1 = await newRoom(p, []);
		await challenge(p, { opponent: bots[1].name, team: teams[6] });
		const r2 = await newRoom(p, [r1]);
		const text = {};
		for (const r of [r1, r2]) {
			await show(p, r);
			await until(async () => {
				const v = await view(p);
				return v.rows && v.text.includes(r === r1 ? bots[0].name : bots[1].name);
			}, 60000, `advice in ${r}`);
			text[r] = (await view(p)).text;
		}
		await p.screenshot({ path: `${o.shots}/two.png` });
		const own = text[r1].includes(bots[0].name) && text[r2].includes(bots[1].name);
		await clickPanel(p, 'Autoplay');
		const end = {};
		for (const r of [r1, r2]) {
			await show(p, r);
			end[r] = await until(async () => {
				const v = await view(p);
				return v.text.includes(r === r1 ? bots[0].name : bots[1].name) && (OVER.test(v.text) || BAD.test(v.text)) && v.text;
			}, 400000, `${r} to end`);
		}
		bots.forEach((x) => x.stop());
		say({ scenario: 'two', backend: BACKEND, ok: own && [r1, r2].every((r) => OVER.test(end[r])) && !pageErrors(p).length, rooms: [r1, r2], end: Object.values(end).map((x) => x.slice(0, 120)), errors: pageErrors(p) });
		await p.close();
	},
};
try {
	for (const s of want) {
		try {
			await run[s]();
		} catch (e) {
			const pg = b.ctx.pages().at(-1);
			await pg.screenshot({ path: `${o.shots}/fail_${s}.png` }).catch(() => {});
			say({ scenario: s, ok: false, error: String(e), panel: (await panel(pg).catch(() => null))?.text?.slice(0, 500) });
		}
	}
} finally {
	if (o.frames) fs.writeFileSync(`${o.frames}.all`, JSON.stringify(taps));
	await b.close();
}
process.exit(failed ? 1 : 0);
