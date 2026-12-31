// The part of the panel that never scrolls must FIT, whatever a turn has to say, and the panel must stand BESIDE the
// battle, never on it: the panel's own code in a real Chromium (no add-on, no server), drawn from the fullest decision
// this add-on can produce, on a stand-in page with a battle picture and controls of the real sizes, at every window size a
// person uses: a large and a tall window, the sizes a 125% and a 150% zoom give the page, a short window, a short window zoomed.
//   node fit.mjs --shots=DIR [--ext=DIR]
// For each size: our pick and their expected action are there with a figure, nothing in that part needs scrolling, it
// ends inside the window, the panel's box meets neither the battle nor its controls, it has two columns where the rule
// says two and one where it says one; the same again with a stand-in for Showdex's panel at the right, which it must
// not meet either. Then: a window with no room (the title bar alone, opened by a click), a panel dragged by hand and put
// back by a double click. Then THE LOOK-BACK at the same sizes: the win estimate's line as tall as the window allows and
// gone before the decision is cut, and its dot dragged with the mouse and with a finger. Exit 1 with the size and the measure when one does not.
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const o = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const require = createRequire(path.join(process.cwd(), 'x.js'));
const { chromium } = require('playwright');
const EXT = o.ext || process.env.ASSIST_EXT || path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../extension');
const code = ['numbers.js', 'rules.js', 'health.js', 'lookback.js', 'panel.js'].map((f) => fs.readFileSync(path.join(EXT, f), 'utf8'));

const move = (id, name, pct, x = {}) => ({ id, name, src: 'ours', priority: 0, kind: 'damage', pct, dmg: [150, 180], hp: 300, max_hp: 300, crit_pct: [pct[0] * 2, pct[1] * 2], crit_in: 16, acc: 85, notes: ['fails if the user is hit first'],
	hp_exact: false, ko: { one: 0.3, two: 1, crit: 1 }, range: { pct: [pct[0] - 9, pct[1] + 11], ko_one: [0.1, 0.69], sets: 36, no_damage: 0, fails: 0 }, ...x });
const status = (id, name, effect, x = {}) => ({ id, name, src: 'ours', priority: 0, kind: 'status', acc: 75, notes: [], effect, range: { pct: [0, 0], ko_one: [0, 0], sets: 36, no_damage: 36, fails: effect?.fails ? 36 : 0 }, ...x });
const hp = move('hiddenpowergrass', 'Hidden Power Grass', [48, 88], { src: 'seen', types: [{ type: 'Grass', p: 0.12, kind: 'damage', eff: 4, pct: [48, 88], ko_one: [0, 0.4] }, { type: 'Rock', p: 0.55, kind: 'damage', eff: 1, pct: [5.7, 7], ko_one: [0, 0] },
	{ type: 'Fire', p: 0.1, kind: 'damage', eff: 0.5, pct: [2, 3], ko_one: [0, 0] }], types_range: { pct: [2, 99], ko_one: [0, 0.4] } });
/** The fullest decision: a last turn with long names on both lines, a state line for each side, a pick that does nothing
 *  and is for the switch, a status move they can cure again (they have shown Refresh), a protecting move at half odds, Endure against a KO, a likely trap on us and a certain one on
 *  them, their moves that can KO and one that cannot be used, a Hidden Power by type, the note about calls against people. */
const view = (x = {}) => ({
	room: 'battle-gen3ou-1', status: 'ready', id: 'battle-gen3ou-1#7', turn: 47, simple: false, forced: false, hidden: false, win: 0.57, chosen: null, guess: null, options: [], tally: { turns: 0 }, guessFirst: false, saving: { state: 'saving', text: 'x' },
	model: { name: 'X74 round 4', sha256: 'x' }, backend: 'box', ms: 12, opponent: 'someone with a long name',
	last: { turn: 46, theirs: { text: 'used Hidden Power', model: 'Switch to Tyranitar', modelHit: false, modelP: 0.18 }, ours: { pick: 'Hidden Power Grass', pickP: 0.7, chose: 'switch to Skarmory (Skarm)', same: false, refused: true } },
	held: { ours: { verdict: 'likely', p: 0.9992, by: 'Magnet Pull', request: 'maybe', removed: 0, marked: 0.34 }, theirs: { verdict: 'certain', p: null, by: 'Arena Trap', request: null, removed: 0.22 } },
	usual: { ids: ['explosion'], hp: 'at 34–67%', uses: 8646, turns: 76142, per100: 11 },
	intent: [{ kind: 'move', id: 'hiddenpowergrass', label: 'Hidden Power', seen: true, p: 0.4, people: { kind: 'move', right: 77.1, n: 218 } }, { kind: 'move', id: 'earthquake', label: 'Earthquake', seen: false, p: 0.25, chance: 0.5 },
		{ kind: 'move', id: 'rockslide', label: 'Rock Slide', seen: false, p: 0.15 }, { kind: 'other_move', id: '', label: 'Any other move', seen: false, p: 0.15 },
		{ kind: 'move', id: 'calmmind', label: 'Calm Mind', seen: true, p: 0.05, mark: { kind: 'cannot', why: 'Taunt', p: 1 } }],
	pick: [{ idx: 8, token: 'move leechseed', label: 'Leech Seed', id: 'leechseed', nick: null, kind: 'move', p: 0.5, dead: { why: 'already seeded', fails: 36, sets: 36, all: true }, swap: { id: 'skarmory', to: 'Skarmory', p: 0.93, total: 0.93, people: { kind: 'switch', right: 71, n: 31 } }, unsure: true },
		{ idx: 9, token: 'move thunderwave', label: 'Thunder Wave', id: 'thunderwave', nick: null, kind: 'move', p: 0.3, cure: { by: 'refresh', sure: true, p: 1 }, swap: { id: 'skarmory', to: 'Skarmory', p: 0.93, total: 0.93, people: { kind: 'switch', right: 71, n: 31 } } },
		{ idx: 6, token: 'move protect', label: 'Protect', id: 'protect', nick: null, kind: 'move', p: 0.1, chance: 0.5, unsure: true },
		{ idx: 7, token: 'move focuspunch', label: 'Focus Punch', id: 'focuspunch', nick: null, kind: 'move', p: 0.06, endure: { shown: false, p: 0.62, chance: 0.5 }, swap: { id: 'skarmory', to: 'Skarmory', p: 0.93, total: 0.93 } },
		{ idx: 0, token: 'switch Skarm', label: 'Switch to Skarmory (Skarm)', id: null, nick: 'Skarm', kind: 'switch', p: 0.04, mark: { kind: 'trapped', verdict: 'likely', by: 'Magnet Pull', p: 0.9992 }, unsure: true }],
	team: { hidden: 1, rows: [{ id: 'celebi', species: 'Celebi', p: 0.99 }, { id: 'gengar', species: 'Gengar', p: 0.3 }] },
	mons: [{ slot: 0, id: 'tyranitar', species: 'Tyranitar', active: true, fainted: false, seen: [{ id: 'earthquake', name: 'Earthquake' }, { id: 'refresh', name: 'Refresh' }], open: 2, guesses: [{ id: 'rockslide', name: 'Rock Slide', p: 0.9 }],
		item: { seen: true, name: 'Leftovers' }, nature: [{ name: 'Adamant', p: 0.6 }], stats: { atk: 400, def: 250, spa: 200, spd: 240, spe: 180 }, range: { spe: [142, 243] } }],
	calc: {
		us: [{ key: 'p1: Pert', id: 'swampert', species: 'Swampert', active: true, fainted: false, hp: [300, 404], sub: [40, 101, 101], said: ['confused: half the time it hits itself instead of moving', 'taunted: no status moves this turn (the Taunt ends after it)'] },
			{ key: 'p1: Skarm', id: 'skarmory', species: 'Skarmory', active: false, fainted: false, hp: [334, 334] }, { key: 'p1: Bliss', id: 'blissey', species: 'Blissey', active: false, fainted: false, hp: [600, 714] }],
		them: [{ id: 'tyranitar', species: 'Tyranitar', active: true, fainted: false, sets: 36, assumed: { weight: 0.3 }, spread: { nature: 'Adamant', evs: [252, 252, 0, 0, 4, 0], src: 'assumed' }, sub: [1, 99, 99],
			item: { id: 'leftovers', name: 'Leftovers', src: 'known' }, ability: { id: 'sandstream', name: 'Sand Stream', src: 'known' }, said: ['locked into Earthquake if it holds a Choice Band (96% of Tyranitar do, by Smogon\'s usage)', 'encored: only Earthquake can be chosen'] },
		{ id: 'skarmory', species: 'Skarmory', active: false, fainted: false, sets: 12, spread: { nature: 'Careful', evs: [252, 0, 0, 0, 252, 4], src: 'assumed' }, item: { id: 'leftovers', name: 'Leftovers', src: 'assumed' }, ability: { id: 'keeneye', name: 'Keen Eye', src: 'assumed' } }],
		out: [{ to: 'tyranitar', active: true, moves: [status('leechseed', 'Leech Seed', { does: 'seeds', fails: 'already seeded' }, { acc: 90 }), status('thunderwave', 'Thunder Wave', { does: 'paralyses', fails: null }, { acc: 100, cures: ['refresh', 'rest', 'naturalcure'] }), status('protect', 'Protect', undefined, { chance: 0.5, acc: null }), move('focuspunch', 'Focus Punch', [61, 115])] },
			{ to: 'skarmory', active: false, moves: [status('leechseed', 'Leech Seed', { does: 'seeds', fails: null }, { acc: 90 }), status('thunderwave', 'Thunder Wave', { does: 'paralyses', fails: null }, { acc: 100, cures: ['refresh', 'rest', 'naturalcure'] }), status('protect', 'Protect', undefined, { acc: null }), move('focuspunch', 'Focus Punch', [20, 31])] }],
		in: [{ to: 'p1: Pert', active: true, spikes: 0, moves: [hp, move('earthquake', 'Earthquake', [61.2, 96.9], { src: 'likely', chance: 0.5 }), move('rockslide', 'Rock Slide', [40.1, 63.8], { src: 'likely' }), move('explosion', 'Explosion', [80, 140], { src: 'likely' }),
			status('calmmind', 'Calm Mind', undefined, { src: 'seen', cannot: { why: 'Taunt', p: 1 } })] },
		{ to: 'p1: Skarm', active: false, spikes: 41, moves: [hp, move('earthquake', 'Earthquake', [0, 0], { src: 'likely', kind: 'immune', why: 'its type' }), move('rockslide', 'Rock Slide', [6.1, 7.5], { src: 'likely' }), move('explosion', 'Explosion', [30, 40], { src: 'likely' }), status('calmmind', 'Calm Mind', undefined, { src: 'seen' })] },
		{ to: 'p1: Bliss', active: false, spikes: 41, moves: [hp, move('earthquake', 'Earthquake', [60, 80], { src: 'likely' }), move('rockslide', 'Rock Slide', [46.1, 57.5], { src: 'likely' }), move('explosion', 'Explosion', [130, 150], { src: 'likely' }), status('calmmind', 'Calm Mind', undefined, { src: 'seen' })] }],
		speed: { ours: 219, theirs: 158, likely: [158, 243], possible: [142, 243], p_faster: 0.2, p_tie: 0.1, weighted: true, our_stage: -1, their_stage: 2, our_par: true, their_par: false, quick_claw: [false, true] },
		trap: {}, protect: { ours: { n: 1, chance: 0.5 }, theirs: { n: 1, chance: 0.5 } },
	},
	...x });

/** Their moves when all but one would be locked out by a Choice Band they have not shown: long names, one a guess. */
const band = [['dynamicpunch', 'Dynamic Punch', false, 0.31], ['earthquake', 'Earthquake', true, 0.28], ['doubleedge', 'Double-Edge', false, 0.17], ['rockslide', 'Rock Slide', true, 0.12]].map(([id, label, seen, p]) => ({ kind: 'move', id, label, seen, p, mark: { kind: 'cannot', why: 'Choice Band', p: 0.9583 } }))
	.concat([{ kind: 'move', id: 'substitute', label: 'Substitute', seen: true, p: 0.12 }]);
/** Switches of ours that their ability may hold in, beside the longest names there are. */
const stuck = [{ idx: 8, token: 'move surf', label: 'Surf', id: 'surf', nick: null, kind: 'move', p: 0.5 }]
	.concat([['Exeggutor', 'Longnicknames eight'], ['Skarmory', 'Skarm'], ['Metagross', 'WWWWWWWWWWWWWWWWWW']].map(([species, nick], i) => ({ idx: i, token: `switch ${nick}`, label: `Switch to ${species} (${nick})`, id: null, nick, kind: 'switch', p: 0.2 - i / 20,
		mark: { kind: 'trapped', verdict: 'likely', by: 'Magnet Pull', p: 0.9992 }, unsure: true })));

// The battle's room as both public clients lay it out in a window wider than about 950 px (measured in each on 2026-12-25:
// the picture at 0,56 to 640,417; the controls under it from 426, 640 wide, as tall as their buttons, about 145 to 235).
const PAGE = `<!doctype html><html><body style="margin:0;background:#888;overflow:hidden">
<div id="room-battle-gen3ou-1" style="position:absolute;left:0;top:56px;right:0;bottom:0">
<div class="battle" style="position:absolute;left:0;top:0;width:640px;height:361px;background:#9c9"></div>
<div class="battle-controls" style="position:absolute;left:0;top:370px;width:640px;height:200px;background:#cc9"></div>
<div class="battle-log" style="position:absolute;left:640px;top:0;right:0;bottom:40px;background:#ddd"></div></div>
<div id="room-lobby" class="ps-room" hidden style="position:absolute;top:56px;right:0;bottom:0;left:1181px;background:#bbd"></div>
<div id="room-view-calcdex-battle-gen3ou-1" class="ps-room" hidden style="position:absolute;top:56px;right:0;bottom:0;width:432px;background:#99c"><div class="showdex-module" style="height:100%"></div></div>
</body></html>`;
// [name, width, height, columns with no other panel, columns beside the stand-in for Showdex's]
// (640 + 8 at the left and 12 at the right: 1260 px are left of 1920, 840 of 1500, 540 of 1200, 340 of 1000; with
// Showdex's 432 px panel at the right, 8 px more off: 820, 400, 100 (no room: the title bar alone), none)
const SIZES = [['large', 1920, 1080, 2, 2], ['tall', 1500, 1392, 2, 1], ['100', 1500, 900, 2, 1], ['125', 1200, 720, 1, 0], ['150', 1000, 600, 1, 0], ['short', 1500, 560, 2, 1], ['150short', 1000, 440, 1, 0]];
const browser = await chromium.launch({ channel: 'chromium', headless: true });
const page = await browser.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));
// (served from an address of its own, answered here and nowhere else, so that the page has a localStorage: the panel
// keeps its place and size there)
await page.route('http://fit.invalid/', (r) => r.fulfill({ contentType: 'text/html', body: PAGE }));
await page.goto('http://fit.invalid/');
for (const c of code) await page.addScriptTag({ content: c });
const out = [];
let failed = 0;
/** Draw `v` in a new panel and measure it. */
const measure = (v, dex) => page.evaluate(({ x, other }) => {
	// (the panel before is taken off the page for good: one that still held a view would draw itself again at the next resize)
	if (globalThis.panel) {
		globalThis.panel.views.clear();
		clearInterval(globalThis.panel.timer);
	}
	document.getElementById('gen3ai-panel')?.remove();
	document.getElementById('room-view-calcdex-battle-gen3ou-1').hidden = !other;
	try {
		localStorage.clear();
	} catch { /* no storage on this page */ }
	const p = new globalThis.Gen3Panel({ set() {}, guess() {}, rulesSeen() {}, auto() {} });
	globalThis.panel = p;
	p.view(x);
	const n = p.shadow.querySelector('.now');
	const body = p.shadow.querySelector('.body');
	const box = p.el.getBoundingClientRect();
	const meets = (sel) => [...document.querySelectorAll(sel)].some((e) => {
		const r = e.getBoundingClientRect();
		return r.width > 0 && r.height > 0 && r.left < box.right && box.left < r.right && r.top < box.bottom && box.top < r.bottom;
	});
	const at = n?.getBoundingClientRect();
	return { dense: p.dense, min: p.min, cols: p.min ? 0 : Number(p.el.dataset.cols), box: [box.left, box.top, box.right, box.bottom].map(Math.round), window: [innerWidth, innerHeight],
		inside: box.left >= 0 && box.top >= 0 && box.right <= innerWidth + 0.5 && box.bottom <= innerHeight + 0.5,
		onBattle: meets('#room-battle-gen3ou-1 .battle'), onControls: meets('#room-battle-gen3ou-1 .battle-controls'), onOther: meets('.showdex-module'),
		// (two columns: side by side, the decision at the left, each with its own scrolling)
		sideBySide: !!n && at.right <= body.getBoundingClientRect().left + 1 && Math.abs(at.top - body.getBoundingClientRect().top) < 1,
		fits: !!n && n.scrollHeight <= n.clientHeight + 1 && at.bottom <= innerHeight + 0.5 && at.top >= 0, needs: n?.scrollHeight, has: n?.clientHeight,
		picks: n?.querySelectorAll('.mine .n').length, theirs: n?.querySelectorAll('.row:not(.mine)').length, figures: n?.querySelectorAll('.sub').length,
		leftHas: [...(n?.querySelectorAll('h3') || [])].map((e) => e.firstChild.textContent), rightHas: [...body.querySelectorAll('h3')].map((e) => e.firstChild.textContent), grid: body.querySelectorAll('.grid .c').length,
		// (a tag that says IF must be there to its last letter: none of it past the end of its row's name, or under it)
		tags: n?.querySelectorAll('.n.whole .tag.no').length, cut: [...(n?.querySelectorAll('.n.whole') || [])].filter((e) => {
			const r = e.getBoundingClientRect();
			return e.scrollWidth > e.clientWidth || [...e.querySelectorAll('.tag')].some((t) => { const q = t.getBoundingClientRect(); return t.scrollWidth > t.clientWidth || q.right > r.right + 0.5 || q.bottom > r.bottom + 0.5; });
		}).map((e) => e.textContent),
		long: (n?.innerText.match(/likeliest set|crit \(/g) || []).length, usual: /usual rate/.test(n?.innerText || ''), cure: /they have shown Refresh and can cure it/.test(n?.innerText || ''), text: (n?.innerText || '').replace(/\s+/g, ' ').slice(0, 200) };
}, { x: v, other: dex });
const shot = (name) => (o.shots ? page.screenshot({ path: path.join(o.shots, `${name}.png`) }) : null);
for (const [what, v] of [['the fullest decision', view()], ['the same, on the public site, replacing a fainted Pokemon', view({ forced: true, public: true, last: null })], ['an ordinary decision', view({ held: null, last: null })],
	['a decision with a Choice Band they may hold', view({ held: null, last: null, intent: band })], ['the longest names, likely trapped', view({ last: null, pick: stuck })]]) {
	for (const [name, width, height, alone, beside] of SIZES) {
		await page.setViewportSize({ width, height });
		for (const dex of [false, true]) {
			const r = await measure(v, dex);
			const want = dex ? beside : alone;
			const why = [r.cols !== want && `${r.cols} columns, the rule says ${want}`, r.onBattle && 'on the battle', r.onControls && 'on the battle\'s controls', r.onOther && 'on the other add-on\'s panel', !r.inside && 'not inside the window',
				want === 0 && !r.min && 'not shrunk to its title bar where it has no room', want === 2 && !r.sideBySide && 'the columns are not side by side',
				want > 0 && !r.fits && `the decision does not fit (${r.needs} of ${r.has}px)`, want > 0 && r.picks < 1 && 'no pick', want > 0 && !v.forced && r.theirs < 1 && 'no expected action', want > 0 && r.figures < 1 && 'no figure',
				want > 0 && r.cut.length > 0 && `cut off: ${r.cut.join(' / ')}`, want > 0 && v.intent === band && r.tags < 1 && 'NOT REACHED: no row says that it is locked out',
				want > 0 && v.pick === stuck && r.dense !== 'bare' && r.tags < 1 && 'NOT REACHED: no row says that it is likely trapped',
				want > 0 && !v.forced && r.dense !== 'bare' && !r.usual && 'how often strong players use their Explosion is not said',
				want > 0 && r.long > 0 && 'a long grey line ("likeliest set …", "crit …") on screen',
				// (with the most room there is, the line under a status move they can cure again is on screen)
				name === 'large' && !dex && !v.forced && !!v.held && v.pick !== stuck && !r.cure && 'the line under a status move they can cure is not on screen',
				want > 0 && JSON.stringify(r.leftHas) !== JSON.stringify(['Our pick', 'What they will do this turn']) && `the decision's column holds ${r.leftHas}`,
				want > 0 && JSON.stringify(r.rightHas) !== JSON.stringify(['Their team', 'Their sets']) && `the reference's column holds ${r.rightHas}`,
				want === 2 && !v.forced && r.grid < 1 && 'the switch-in table is not open in its column'].filter(Boolean);
			failed += why.length > 0;
			out.push({ what, size: name, width, height, beside: dex ? 'a panel of Showdex\'s size' : null, ok: !why.length, why, ...r });
			await shot(`fit_${what.split(/[ ,]/)[1] || 'x'}_${name}${dex ? '_beside' : ''}`);
		}
	}
}

// A window with no room beside the battle (900 px wide: 240 left): the title bar alone, beside the battle; a click opens
// the panel (the person's choice: it may then cover the battle), another shrinks it again.
{
	await page.setViewportSize({ width: 900, height: 700 });
	const shrunk = await measure(view(), false);
	await shot('fit_narrow_shrunk');
	const press = () => page.evaluate(() => {
		const p = globalThis.panel;
		p.shadow.querySelector('.bar button').click();
		const box = p.el.getBoundingClientRect();
		return { min: p.min, box: [box.left, box.top, box.right, box.bottom].map(Math.round), picks: p.shadow.querySelectorAll('.now .mine .n').length, shown: !!p.shadow.querySelector('.now')?.offsetParent };
	});
	const opened = await press();
	await shot('fit_narrow_opened');
	const again = await press();
	const why = [!shrunk.min && 'not shrunk', (shrunk.onBattle || shrunk.onControls) && 'the title bar is on the battle', !shrunk.inside && 'the title bar is not inside the window', shrunk.box[3] - shrunk.box[1] > 50 && 'more than the title bar is drawn',
		opened.min && 'a click did not open it', (!opened.shown || opened.picks < 1) && 'opened, it shows no pick', opened.box[2] !== 888 && 'opened, it is not at the window\'s edge', !again.min && 'a second click did not shrink it'].filter(Boolean);
	failed += why.length > 0;
	out.push({ what: 'no room beside the battle', size: 'narrow', width: 900, height: 700, ok: !why.length, why, shrunk: shrunk.box, opened: opened.box, again: again.box });
}

// Dragged by hand: the spot wins over the rule, is kept for the next page load, and a double click on the title bar puts
// the panel back. (Let go over the battle's BUTTONS it is moved off them: the section after this one.)
{
	await page.setViewportSize({ width: 1500, height: 900 });
	const before = await measure(view(), false);
	const at = () => page.evaluate(() => {
		const box = globalThis.panel.el.getBoundingClientRect();
		let kept = null;
		try {
			kept = JSON.parse(localStorage.getItem('gen3ai-panel-at') || 'null');
		} catch { /* no storage on this page */ }
		return { box: [box.left, box.top, box.right, box.bottom].map(Math.round), cols: Number(globalThis.panel.el.dataset.cols), kept, dragged: !!globalThis.panel.at };
	});
	// (the title bar's own text, away from its button)
	await page.mouse.move(before.box[0] + 150, before.box[1] + 20);
	await page.mouse.down();
	await page.mouse.move(before.box[0] + 50, before.box[1] + 120, { steps: 4 });
	await page.mouse.up();
	const dragged = await at();
	await shot('fit_dragged');
	// a new turn's view does not move it back
	await page.evaluate((x) => globalThis.panel.view(x), view({ id: 'battle-gen3ou-1#8', turn: 48 }));
	const next = await at();
	await page.mouse.dblclick(dragged.box[0] + 150, dragged.box[1] + 20);
	const back = await at();
	const why = [dragged.box[0] !== before.box[0] - 100 && `dragged 100 px left, it stands at ${dragged.box[0]} (from ${before.box[0]})`, dragged.box[1] !== before.box[1] + 100 && 'dragged 100 px down, it did not follow', dragged.cols !== 2 && 'dragged, it lost its columns',
		JSON.stringify(next.box.slice(0, 2)) !== JSON.stringify(dragged.box.slice(0, 2)) && 'the next turn moved it back',
		JSON.stringify(back.box) !== JSON.stringify(before.box) && `a double click on the title bar did not put it back (${back.box} against ${before.box})`, back.dragged && 'the spot is still held'].filter(Boolean);
	failed += why.length > 0;
	out.push({ what: 'dragged by hand, and put back', size: '100', width: 1500, height: 900, ok: !why.length, why, before: before.box, dragged, back });
}
// THE OWNER'S WINDOW: 2560 x 1392 with the Lobby open beside the battle (the battle's room 1180 px, its log 540 of
// them, the Lobby the rest). The panel starts at the log's right edge, over the Lobby. It is resized by its edges and a
// corner. Dragged over the log it covers the buttons (the log's column is narrower than the panel): let go there, it
// goes onto the log's column, narrowed to it; let go there a second time, it stays, and is remembered so. A drag near
// the column offers the column. A double click puts place and size back. Nothing under the pointer is ever clicked.
{
	await page.setViewportSize({ width: 2560, height: 1392 });
	const fresh = (keep, { v = view({ held: null, last: null }), roomWidth = 1180, home = false } = {}) => page.evaluate(({ x, keepStore, roomWidth: rw, home: asHome }) => {
		if (globalThis.panel) {
			globalThis.panel.views.clear();
			clearInterval(globalThis.panel.timer);
		}
		document.getElementById('gen3ai-panel')?.remove();
		document.getElementById('room-view-calcdex-battle-gen3ou-1').hidden = true;
		document.getElementById('room-lobby').hidden = false;
		const room = document.getElementById('room-battle-gen3ou-1');
		room.classList.add('ps-room');
		Object.assign(room.style, { right: 'auto', width: `${rw}px` });
		document.getElementById('room-lobby').style.left = `${rw + 1}px`;
		if (!keepStore) localStorage.clear();
		if (!globalThis.beneath) {
			globalThis.beneath = [];
			// (a click that lands on the page itself, on no element of it, presses nothing: a drag let go outside the window ends so)
			document.addEventListener('click', (e) => { if (e.target.id !== 'gen3ai-panel' && e.target !== document.documentElement && e.target !== document.body) globalThis.beneath.push(e.target.className || e.target.id || e.target.tagName); }, true);
		}
		const p = new globalThis.Gen3Panel({ set() {}, guess() {}, rulesSeen() {}, auto() {}, home() {} }, null, { home: asHome });
		globalThis.panel = p;
		if (asHome) {
			// (no battle on screen: the home panel)
			room.style.display = 'none';
			p.draw();
		} else {
			room.style.display = '';
			p.view(x);
		}
	}, { x: v, keepStore: !!keep, roomWidth, home });
	const at = () => page.evaluate(() => {
		const p = globalThis.panel;
		const r = (e) => { const b = e.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom].map(Math.round); };
		const box = p.el.getBoundingClientRect();
		const meets = (sel) => [...document.querySelectorAll(sel)].some((e) => { const q = e.getBoundingClientRect(); return q.width > 0 && q.left < box.right && box.left < q.right && q.top < box.bottom && box.top < q.bottom; });
		const n = p.shadow.querySelector('.now');
		return { box: r(p.el), cols: Number(p.el.dataset.cols), onControls: meets('.battle-controls'), onBattle: meets('.battle'), onLog: meets('.battle-log'), fits: !!n && n.scrollHeight <= n.clientHeight + 1 && n.getBoundingClientRect().bottom <= innerHeight + 0.5,
			picks: n?.querySelectorAll('.mine .n').length, bar: r(p.shadow.querySelector('.bar')), handles: Object.fromEntries([...p.shadow.querySelectorAll('.rz')].map((e) => [e.className.replace('rz ', ''), r(e)])),
			ghost: p.shadow.querySelector('.snap') ? r(p.shadow.querySelector('.snap')) : null, kept: JSON.parse(localStorage.getItem('gen3ai-panel-at') || 'null'), beneath: [...globalThis.beneath] };
	});
	const mid = ([l, t, r, b]) => [(l + r) / 2, (t + b) / 2];
	const dragTo = async (from, to, before = null) => {
		await page.mouse.move(...from);
		await page.mouse.down();
		await page.mouse.move((from[0] + to[0]) / 2, (from[1] + to[1]) / 2, { steps: 3 });
		// (the add-on's core sends the panel a new view at any moment, also in the middle of a drag: the hand keeps the panel)
		await page.evaluate(() => { const now = globalThis.panel.views.get(globalThis.panel.latest); if (now) globalThis.panel.view(now); else globalThis.panel.draw(); });
		await page.mouse.move(...to, { steps: 3 });
		const during = before ? await before() : null;
		await page.mouse.up();
		await new Promise((r) => setTimeout(r, 80));
		return during;
	};
	const why = [];
	const say = (bad, words) => { if (bad) why.push(words); };

	await fresh();
	let x = await at();
	const auto = x.box;
	say(x.box[0] !== 1188 || x.cols !== 2 || x.onLog || x.onControls, `with the Lobby open it does not start at the log's right edge in two columns (box ${x.box}, ${x.cols} columns, on the log: ${x.onLog})`);
	await shot('fit_lobby_auto');

	// resized by its right edge and by its lower right corner: the size follows the pointer
	await dragTo(mid(x.handles.r), [x.box[0] + 865, mid(x.handles.r)[1]]);
	x = await at();
	say(Math.abs(x.box[2] - x.box[0] - 865) > 3, `its right edge dragged to 865 px wide, it is ${x.box[2] - x.box[0]}`);
	await dragTo(mid(x.handles.br), [x.box[2], x.box[1] + 960]);
	x = await at();
	say(Math.abs(x.box[3] - x.box[1] - 960) > 4 || x.cols !== 2 || !x.fits, `its corner dragged to 960 px high, it is ${x.box[3] - x.box[1]} high with ${x.cols} columns (the decision fits: ${x.fits})`);
	say(!(x.kept && x.kept.w && x.kept.h), 'the size is not kept for the next load');
	await shot('fit_lobby_resized');

	// dragged off the Lobby and over the log: 865 px do not fit the log's 532, so it lies over the buttons while dragged...
	const grab = [x.bar[0] + 150, x.bar[1] + 18];
	const over = await dragTo(grab, [420 + 150, 300 + 18], at);
	say(!over.onControls, 'the test did not drag it over the buttons');
	x = await at();
	// ...and let go, it is on the log's column, narrowed to it, the buttons free and the decision complete
	say(x.onControls || x.onBattle || x.box[0] !== 648 || x.box[2] > 1181 || x.box[2] - x.box[0] < 330, `let go over the buttons it is not on the log's column (box ${x.box}, on the buttons: ${x.onControls})`);
	say(x.cols !== 1 || !x.fits || x.picks < 1, `on the log's column it has ${x.cols} columns, the decision fits: ${x.fits}, picks: ${x.picks}`);
	await shot('fit_lobby_moved_off_the_buttons');
	// a second time in a row: the person's choice, kept, also at the next page load
	await dragTo([x.bar[0] + 150, x.bar[1] + 18], [420 + 150, 300 + 18]);
	x = await at();
	say(!x.onControls || Math.abs(x.box[0] - 420) > 2 || x.kept?.keep !== true, `dragged over the buttons a second time it did not stay (box ${x.box}, kept ${JSON.stringify(x.kept)})`);
	await fresh(true);
	x = await at();
	say(!x.onControls || Math.abs(x.box[0] - 420) > 2, `after a reload it is not where the person put it (box ${x.box})`);
	// a double click on the title bar: place and size are the rule's again
	await page.mouse.dblclick(x.bar[0] + 150, x.bar[1] + 18);
	x = await at();
	say(JSON.stringify(x.box) !== JSON.stringify(auto) || x.kept !== null, `a double click did not put place and size back (${x.box} against ${auto})`);

	// dragged near the log's column: the column is offered while dragging, and taken on letting go
	const offered = await dragTo([x.bar[0] + 150, x.bar[1] + 18], [648 + 20 + 150, 200 + 18], at);
	say(!offered.ghost || offered.ghost[0] !== 648 || offered.ghost[2] !== 1180, `near the log's column no column is offered (${offered.ghost})`);
	x = await at();
	say(x.box[0] !== 648 || x.box[2] !== 1180 || x.box[1] !== 56 || x.onControls || x.ghost, `let go near the column it did not take it (box ${x.box})`);
	await shot('fit_lobby_snapped_to_the_log');
	// its left edge dragged far to the right: never under the least width, one column, the decision still complete
	await dragTo(mid(x.handles.l), [1170, mid(x.handles.l)[1]]);
	x = await at();
	say(x.box[2] - x.box[0] !== 330 || x.cols !== 1 || !x.fits, `narrowed past its least width it is ${x.box[2] - x.box[0]} wide, ${x.cols} columns, the decision fits: ${x.fits}`);
	// its bottom dragged up to the title bar: the decision wins over a height it does not fit
	await dragTo(mid(x.handles.b), [mid(x.handles.b)[0], x.box[1] + 60]);
	x = await at();
	say(!x.fits || x.picks < 1, 'at the least height the decision is not complete');
	await shot('fit_lobby_least');

	// the page's layout changes under a remembered place (the buttons now reach under the panel): moved off them once
	await page.mouse.dblclick(x.bar[0] + 100, x.bar[1] + 18);
	x = await at();
	await dragTo([x.bar[0] + 150, x.bar[1] + 18], [700 + 150, 100 + 18]);
	x = await at();
	say(x.onControls || Math.abs(x.box[0] - 700) > 2, `the test's place is not free of the buttons (box ${x.box})`);
	await page.evaluate(() => { document.querySelector('.battle-controls').style.width = '900px'; });
	await new Promise((r) => setTimeout(r, 700));
	x = await at();
	say(x.onControls, `the buttons grew under a remembered place and the panel stayed on them (box ${x.box})`);
	await page.evaluate(() => { document.querySelector('.battle-controls').style.width = '640px'; });
	// A PANEL DRAWN IN ONE COLUMN where the rule gives two (a game that is over, the simple view, the notice about the
	// rules, the panel shrunk to its bar) and the home panel: dragged to the window's right edge, each stays there when
	// let go and through every redraw. (1.3.0 limited the place by the two-column width: it "fought back" by the
	// difference.)
	for (const [name, opts, prepare] of [
		['a game that is over', { v: view({ status: 'ended', reason: 'someone won.', end: { how: 'normal', by: null }, canMark: false, inconclusive: false, pick: null, intent: null }) }, null],
		['the simple view', { v: view({ simple: true, held: null, last: null }) }, null],
		['the notice about the rules', { v: view({ rules: true, public: true, held: null, last: null }) }, null],
		['shrunk to its bar', {}, () => page.evaluate(() => globalThis.panel.shadow.querySelector('.bar button').click())],
		['the home panel', { home: true }, null]]) {
		await fresh(false, opts);
		if (prepare) await prepare();
		x = await at();
		const wide = x.box[2] - x.box[0];
		await dragTo([x.bar[0] + 60, x.bar[1] + 18], [2560 + 300, x.bar[1] + 18 + 40]);
		const let1 = await at();
		// redraws: the same view again, a resize, the clock's own look
		await page.evaluate((o) => { if (o.home) globalThis.panel.draw(); else globalThis.panel.view(globalThis.panel.current()); dispatchEvent(new Event('resize')); }, { home: !!opts.home });
		await new Promise((r) => setTimeout(r, 700));
		const let2 = await at();
		say(wide > 400, `${name}: drawn ${wide} px wide (the test wants a panel in one column)`);
		say(let1.box[2] < 2560 - 2 || let1.box[2] > 2560, `${name}: dragged to the right edge it stands at ${let1.box} (window 2560)`);
		say(JSON.stringify(let2.box) !== JSON.stringify(let1.box), `${name}: a redraw moved it from ${let1.box} to ${let2.box}`);
	}
	// THE DEMO'S PAGE has a start screen of its own (`#gd`): over it the home panel is hidden, as the battle panel is; with
	// it away and no battle on screen the home panel is there (until 1.3.2 the demo's page had none, and a finished game
	// stayed up).
	await fresh(false, { home: true });
	const overStart = await page.evaluate(() => {
		const gd = document.createElement('div');
		gd.id = 'gd';
		document.body.append(gd);
		globalThis.panel.draw();
		const shownOver = globalThis.panel.host.style.display !== 'none';
		gd.hidden = true;
		globalThis.panel.draw();
		const shownAfter = globalThis.panel.host.style.display !== 'none' && globalThis.panel.el.dataset.home === '1';
		gd.remove();
		return { shownOver, shownAfter };
	});
	say(overStart.shownOver || !overStart.shownAfter, `the demo's start screen: the home panel shown over it: ${overStart.shownOver}, shown with it away: ${overStart.shownAfter}`);
	await page.evaluate(() => { document.getElementById('room-battle-gen3ou-1').style.display = ''; });

	// THE OWNER'S SECOND WINDOW: about 1536 wide with the Lobby open (the battle 640, the log about 446, the Lobby about
	// 450). Two columns do not fit over that Lobby: one column over it, the log free.
	await page.setViewportSize({ width: 1536, height: 835 });
	await fresh(false, { roomWidth: 1086 });
	x = await at();
	say(x.cols !== 1 || x.box[0] !== 1094 || x.onLog || x.onControls || !x.fits, `at 1536 wide with the Lobby open: ${x.cols} columns at ${x.box}, on the log: ${x.onLog}, the decision fits: ${x.fits}`);
	await shot('fit_lobby_1536');
	await page.setViewportSize({ width: 2560, height: 1392 });
	await fresh(false);
	x = await at();

	// nothing beneath the pointer was clicked by any of these drags
	say(x.beneath.length > 0, `a drag clicked the page beneath (${x.beneath})`);
	failed += why.length > 0;
	out.push({ what: 'the Lobby open at 2560 x 1392: place, resize, off the buttons, snap', size: 'lobby', width: 2560, height: 1392, ok: !why.length, why, auto, last: x.box });
	await page.evaluate(() => { document.getElementById('room-lobby').hidden = true; Object.assign(document.getElementById('room-battle-gen3ou-1').style, { right: '0', width: 'auto' }); localStorage.clear(); });
}
// THE LOOK-BACK, on the same stand-in page: a game of eleven choices, drawn from the fullest decision and an ordinary one in turn, the win estimate
// between 60 and 93 % (and one choice with none). At every size, at a step and on the first page: the panel is inside the
// window and off the battle, its foot is on screen, and the decision is complete without scrolling; in the two
// windows of 560 px and less these decisions, with all they have to say, scroll in their part (as before 1.4.7). Where the window has room the line is tall. Then the dot is dragged
// for real, with the mouse and with a finger.
{
	const WIN = [0.6, 0.66, 0.63, 0.72, null, 0.77, 0.83, 0.8, 0.87, 0.91, 0.93];
	const TURN = [1, 2, 3, 3, 4, 5, 6, 7, 7, 8, 9];
	const label = ['Leech Seed', 'Thunder Wave', 'Protect', 'Focus Punch'];
	const copy = { v: 1, game: 'g', head: { side: 'p1', addon: '1.4.7', model: { name: 'M' } }, end: { result: 'win', how: 'normal', by: null, turns: 9 }, marks: [],
		steps: WIN.map((win, i) => ({ rqid: i + 2, turn: TURN[i], shown: win === null ? null : view({ win, turn: TURN[i], ...(i % 2 ? { held: null, last: null } : {}) }), advice: win === null ? { status: 'unreachable', why: null } : { status: 'ok', win, pick: 'move leechseed' },
			decision: { rqid: i + 2, turn: TURN[i], seen: true, final: `move ${label[i % 4].toLowerCase().replace(' ', '')}`, final_text: null, pick: 'move leechseed', agreed: win === null ? null : i % 4 === 0 }, marks: [], notes: [],
			lines: ['|move|p1a: Pert|Protect|p1a: Pert', '|move|p2a: Tar|Earthquake|p1a: Pert', '|-damage|p1a: Pert|200/404'] })) };
	const N = copy.steps.length;
	const open = (dex, place = null) => page.evaluate(({ c, other, at }) => {
		if (globalThis.panel) {
			globalThis.panel.views.clear();
			globalThis.panel.lb = null;
			clearInterval(globalThis.panel.timer);
		}
		document.getElementById('gen3ai-panel')?.remove();
		document.getElementById('room-view-calcdex-battle-gen3ou-1').hidden = !other;
		localStorage.clear();
		if (at) localStorage.setItem('gen3ai-panel-at', JSON.stringify(at));
		globalThis.asked = [];
		globalThis.beneath = [];
		const p = new globalThis.Gen3Panel({ set() {}, home() {}, look(m) { globalThis.lookN = m.n; }, picture(m) {
			if (m.t === 'goto') globalThis.asked.push(m.turn);
			if (m.t === 'goto' || m.t === 'where') setTimeout(() => p.pictureAt({ t: 'at', n: m.n, room: m.room, ok: true, turn: m.turn ?? 9, paused: true, atEnd: m.t === 'where', last: 9 }), 0);
		} }, '1.4.7', { home: true });
		globalThis.panel = p;
		p.openLook({ game: 'g' });
		p.look({ n: globalThis.lookN, game: 'g', copy: c, room: 'battle-gen3ou-1', last: true, canMark: true, canNote: true });
	}, { c: copy, other: dex, at: place });
	const at = () => page.evaluate(() => {
		const p = globalThis.panel;
		const q = (s) => p.shadow.querySelector(s);
		const r = (e) => { const b = e.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom].map((v) => Math.round(v * 10) / 10); };
		const box = p.el.getBoundingClientRect();
		const meets = (sel) => [...document.querySelectorAll(sel)].some((e) => { const b = e.getBoundingClientRect(); return b.width > 0 && b.left < box.right && box.left < b.right && b.top < box.bottom && box.top < b.bottom; });
		const now = q('.now');
		const line = q('.line');
		const picked = p.shadow.getSelection ? p.shadow.getSelection() : getSelection();
		return { step: p.lb?.at ?? null, said: q('.nav .at')?.textContent, value: q('.sl')?.getAttribute('aria-valuetext') ?? null, chose: q('[data-line=chose]')?.textContent ?? null, dense: p.dense, cols: Number(p.el.dataset.cols), min: p.min, box: r(p.el),
			line: line && r(line), points: [...p.shadow.querySelectorAll('circle.hit')].map((e) => { const b = e.getBoundingClientRect(); return [Number(e.dataset.choice), (b.left + b.right) / 2, (b.top + b.bottom) / 2]; }),
			inside: box.left >= 0 && box.top >= 0 && box.right <= innerWidth + 0.5 && box.bottom <= innerHeight + 0.5, foot: q('.foot').getBoundingClientRect().bottom <= box.bottom + 1, off: !meets('.battle') && !meets('.battle-controls') && !meets('.showdex-module'),
			fits: !!now && now.scrollHeight <= now.clientHeight + 1, seen: !!now && now.getBoundingClientRect().bottom <= box.bottom + 1 && now.clientHeight, asked: [...globalThis.asked], beneath: [...globalThis.beneath], selected: `${getSelection()}${picked ?? ''}`, dragging: !!p.scrub };
	});
	const pause = (ms) => new Promise((r) => setTimeout(r, ms));
	for (const [name, width, height, alone, beside] of SIZES) {
		await page.setViewportSize({ width, height });
		for (const dex of [false, true]) {
			if ((dex ? beside : alone) === 0) continue;             // (no room beside the battle: the title bar alone, as for the live panel)
			await open(dex);
			await pause(60);
			const first = await at();
			await shot(`look_${name}${dex ? '_beside' : ''}_summary`);
			const steps = [];
			for (let i = 0; i < N; i++) {
				await page.evaluate((k) => globalThis.panel.lookGo(k), i);
				await pause(20);
				steps.push(await at());
				if (i === 0) await shot(`look_${name}${dex ? '_beside' : ''}`);
			}
			const tall = (x) => (x.line ? Math.round(x.line[3] - x.line[1]) : 0);
			const bad = (f) => steps.map((x, i) => (f(x) ? i + 1 : null)).filter(Boolean);
			const why = [!first.line && 'the first page has no win line', [first, ...steps].some((x) => !x.inside || !x.foot || !x.off || !x.seen) && `outside the window, on the battle, or with no decision on screen, at choice ${bad((x) => !x.inside || !x.foot || !x.off || !x.seen)}`,
				!name.includes('short') && bad((x) => !x.fits).length > 0 && `the decision does not fit at choice ${bad((x) => !x.fits)}`,
				// (where the window has room the line is there at every choice, and tall)
				['large', 'tall'].includes(name) && !dex && bad((x) => tall(x) < (x.step % 2 ? 90 : 60)).length > 0 && `the line is ${steps.map(tall)} px tall`].filter(Boolean);
			failed += why.length > 0;
			out.push({ what: 'the look-back', size: name, width, height, beside: dex ? 'a panel of Showdex\'s size' : null, ok: !why.length, why, cols: steps[0].cols, dense: steps.map((x) => x.dense), line: [tall(first), ...steps.map(tall)] });
		}
	}

	const touch = await page.context().newCDPSession(page);
	const hands = {
		mouse: { down: async (x, y) => { await page.mouse.move(x, y); await page.mouse.down(); }, move: (x, y) => page.mouse.move(x, y, { steps: 2 }), up: () => page.mouse.up() },
		finger: { down: (x, y) => touch.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x, y }] }), move: (x, y) => touch.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [{ x, y }] }), up: () => touch.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] }) },
	};
	await page.evaluate(() => { document.addEventListener('click', (e) => { if (e.target.id !== 'gen3ai-panel') globalThis.beneath.push(e.target.className || e.target.id || e.target.tagName); }, true); });
	for (const [name, width, height, place] of [['large', 1920, 1080, null], ['dragged elsewhere by the person', 1500, 900, { x: 700, y: 90 }]]) {
		await page.setViewportSize({ width, height });
		for (const [hand, { down, move: go, up }] of Object.entries(hands)) {
			await open(false, place);
			await pause(60);
			const start = await at();
			const why = [];
			const say = (bad, words) => { if (bad) why.push(words); };
			const [left, top, right, bottom] = start.line || [0, 0, 0, 0];
			const px = (i) => start.points[0][1] + ((start.points.at(-1)[1] - start.points[0][1]) * i) / (N - 1);
			// taken at the very top of the line's height, far from any dot; every choice in turn, also the one with no estimate; the
			// pointer leaves the line on the way: over the battle, and below the panel
			await down(px(1), top + 2);
			await pause(60);
			const passed = [await at()];
			for (const [i, y] of [[2, bottom - 1], [3, top - 200], [4, height - 3], [5, (top + bottom) / 2]]) {
				await go(px(i), Math.max(2, y));
				await pause(60);
				passed.push(await at());
			}
			if (hand === 'mouse' && name === 'large') await shot('look_dragging');
			say(!start.line, 'NOT REACHED: there is no line to drag');
			say(JSON.stringify(passed.map((x) => x.step)) !== '[1,2,3,4,5]' || passed.some((x, i) => x.said !== `Turn ${TURN[i + 1]} (choice ${i + 2} of ${N})` || !x.value?.startsWith(x.said)), `dragged over choices 2 to 6 the panel was at ${JSON.stringify(passed.map((x) => [x.step, x.said, x.value]))}`);
			say(new Set(passed.map((x) => x.chose)).size < 4, `the text did not follow: ${JSON.stringify(passed.map((x) => x.chose))}`);
			say(passed.some((x) => x.asked.length || !x.dragging), `the picture was asked to move while the dot moved, or the drag ended by itself: ${JSON.stringify(passed.map((x) => [x.asked, x.dragging]))}`);
			await pause(500);
			const rested = await at();
			say(JSON.stringify(rested.asked) !== `[${TURN[5]}]`, `after a rest the picture was asked ${JSON.stringify(rested.asked)}`);
			// far to the left of everything: the first choice; on to choice 8, and let go outside the line
			await go(3, height - 3);
			await pause(60);
			const end = await at();
			await go(px(7), 5);
			await pause(60);
			await up();
			await pause(120);
			const done = await at();
			say(end.step !== 0, `past the left end it is at ${end.step}`);
			say(done.step !== 7 || done.dragging || JSON.stringify(done.asked) !== `[${TURN[5]},${TURN[7]}]`, `let go at choice 8: at ${done.step}, the picture was asked ${JSON.stringify(done.asked)}`);
			// Escape in mid-drag, then the letting go: back where it was
			await down(px(2), (top + bottom) / 2);
			await pause(60);
			const held = await at();
			await page.keyboard.press('Escape');
			await up();
			await pause(120);
			const back = await at();
			say(held.step !== 2 || back.step !== 7 || back.dragging, `Escape in mid-drag: from ${held.step} to ${back.step}`);
			// the keys go on from there; Tab reaches the slider, and its own keys step
			await page.keyboard.press('ArrowRight');
			const key = await at();
			say(key.step !== 8, `the right arrow after a drag: at ${key.step}`);
			const all = [...passed, rested, end, done, held, back, key];
			say(all.some((x) => x.box[0] !== start.box[0] || x.box[1] !== start.box[1] || x.box[2] !== start.box[2]), `the panel moved: ${JSON.stringify(all.map((x) => x.box))}`);
			say(all.some((x) => x.selected), `text was selected: ${JSON.stringify(all.map((x) => x.selected.slice(0, 40)))}`);
			say(key.beneath.length > 0, `the page beneath was clicked (${key.beneath})`);
			const kept = await page.evaluate(() => localStorage.getItem('gen3ai-panel-at'));
			say(kept !== (place && JSON.stringify(place)), `the panel's remembered place became ${kept}`);
			failed += why.length > 0;
			out.push({ what: `the look-back's dot dragged by ${hand}`, size: name, width, height, ok: !why.length, why, line: Math.round(bottom - top), passed: passed.map((x) => x.said) });
		}
	}
}
await browser.close();
for (const r of out) console.log(JSON.stringify(r));
console.log(JSON.stringify({ sizes: out.length, failed, pageErrors: errors.slice(0, 3) }));
process.exit(failed || errors.length ? 1 : 0);
