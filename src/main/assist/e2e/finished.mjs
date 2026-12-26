// A FINISHED battle left open in its tab (the owner often leaves them): on the Home screen the panel is "Ready", with
// the last game in it; back on the battle's tab it is the finished game again. One real browser, our own server.
//   node finished.mjs --port=9741 --url=… --token=FILE --teams=FILE --profile=DIR --shots=DIR --out=FILE [--client=newer]
// The game is forfeited through the client's own popup with the room kept open (the older client's "Close after
// forfeiting" unticked; the newer one's plain Forfeit). Exit 1 when one of the three looks is wrong.
import fs from 'node:fs';
import { battleRooms, browser, challenge, configure, focusRoom, panel, showdown, sleep, startBot, until } from './lib.mjs';

const o = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const client = o.client || 'older';
const teams = JSON.parse(fs.readFileSync(o.teams));
const b = await browser({ profile: o.profile });
await configure(b, { url: o.url, token: fs.readFileSync(o.token, 'utf8').trim() });
const tag = Date.now().toString(36).slice(-5);
const p = await showdown(b, { port: o.port, name: `fin${tag}`, client });
const bot = await startBot({ port: o.port, name: `fbt${tag}`, games: 1, seed: 1 });
const out = { scenario: 'finished', client, ok: false, problems: [], pageErrors: [] };
try {
	await challenge(p, { opponent: `fbt${tag}`, team: teams[3] });
	const room = await until(async () => (await battleRooms(p))[0], 60000, 'a battle');
	await focusRoom(p, room);
	const move = client === 'newer' ? `#room-${room} .movemenu button:not(.disabled)` : `#room-${room} button[name=chooseMove]`;
	let id = null;
	for (let turn = 1; turn <= 2; turn++) {
		id = await until(async () => {
			await p.evaluate((r) => (window.app || window.PS).rooms[r].battle?.seekTurn?.(Infinity), room);
			const v = await panel(p);
			return v && v.rows > 0 && v.id !== id && (await p.$(move)) && v.id;
		}, 60000, 'advice and the client\'s buttons', 150);
		await sleep(500);
		if (turn < 2) await (await p.$(move)).click();
	}
	await p.evaluate((r) => document.querySelector(`[name=closeRoom][value="${r}"]`).click(), room);
	await p.waitForSelector('.ps-popup', { timeout: 10000 });
	if (client === 'older') {
		await p.uncheck('.ps-popup input[name=closeroom]');
		await p.click('.ps-popup button[type=submit]');
	} else await p.click('.ps-popup button[data-cmd="/closeand /inopener /forfeit"]');
	const look = () => p.evaluate(() => {
		const el = document.getElementById('gen3ai-panel')?.shadowRoot.querySelector('.p');
		return el ? { home: el.dataset.home === '1', room: el.dataset.room || null, text: el.innerText.replace(/\s+/g, ' ').slice(0, 200) } : null;
	});
	const is = (what, test) => until(async () => {
		const x = await look();
		return x && test(x) && x;
	}, 20000, what).catch(async () => {
		out.problems.push(`${what}: ${JSON.stringify(await look())}`);
		return null;
	});
	out.roomStillOpen = (await battleRooms(p)).includes(room);
	if (!out.roomStillOpen) out.problems.push('the finished battle\'s room did not stay open');
	out.onItsTab = await is('on the finished battle\'s tab, the finished game', (x) => !x.home && x.room === room && /You forfeited this game/.test(x.text));
	await p.screenshot({ path: `${o.shots}/finished_${client}_1_on_its_tab.png` });
	await p.evaluate(() => (window.app || window.PS).focusRoom(''));
	out.onHome = await is('on Home, with the finished battle still open: "Ready" with the last game', (x) => x.home && /Ready/.test(x.text) && /Last game: lost, you forfeited/.test(x.text));
	await p.screenshot({ path: `${o.shots}/finished_${client}_2_home.png` });
	await focusRoom(p, room);
	out.back = await is('back on the battle\'s tab, the finished game again', (x) => !x.home && x.room === room && /You forfeited this game/.test(x.text));
	await p.screenshot({ path: `${o.shots}/finished_${client}_3_back.png` });
} catch (e) {
	out.problems.push(String(e).slice(0, 400));
}
out.pageErrors = p.errors.filter((e) => !/AbortError: The play|NotAllowedError|NotSupportedError/.test(e));
out.ok = !out.problems.length && !out.pageErrors.length;
console.log(JSON.stringify(out));
if (o.out) fs.writeFileSync(o.out, JSON.stringify([out], null, 1));
bot.stop();
await b.close();
process.exit(out.ok ? 0 : 1);
