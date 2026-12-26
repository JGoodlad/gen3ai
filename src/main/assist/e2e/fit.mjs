// The part of the panel that never scrolls must FIT, whatever a turn has to say: the panel's own code in a real
// Chromium (no add-on, no server), drawn from the fullest decision this add-on can produce, at every window size a
// person uses: a tall window, the sizes a 125% and a 150% zoom give the page, a short window, and a short window zoomed.
//   node fit.mjs --shots=DIR [--ext=DIR]
// For each size: our pick and their expected action are there with a figure, nothing in that part needs scrolling, and
// it ends inside the window. Exit 1 with the size and the measure when one does not.
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const o = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const require = createRequire(path.join(process.cwd(), 'x.js'));
const { chromium } = require('playwright');
const EXT = o.ext || process.env.ASSIST_EXT || path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../extension');
const code = ['numbers.js', 'rules.js', 'panel.js'].map((f) => fs.readFileSync(path.join(EXT, f), 'utf8'));

const move = (id, name, pct, x = {}) => ({ id, name, src: 'ours', priority: 0, kind: 'damage', pct, dmg: [150, 180], hp: 300, max_hp: 300, crit_pct: [pct[0] * 2, pct[1] * 2], crit_in: 16, acc: 85, notes: ['fails if the user is hit first'],
	hp_exact: false, ko: { one: 0.3, two: 1, crit: 1 }, range: { pct: [pct[0] - 9, pct[1] + 11], ko_one: [0.1, 0.69], sets: 36, no_damage: 0, fails: 0 }, ...x });
const status = (id, name, effect, x = {}) => ({ id, name, src: 'ours', priority: 0, kind: 'status', acc: 75, notes: [], effect, range: { pct: [0, 0], ko_one: [0, 0], sets: 36, no_damage: 36, fails: effect?.fails ? 36 : 0 }, ...x });
const hp = move('hiddenpowergrass', 'Hidden Power Grass', [48, 88], { src: 'seen', types: [{ type: 'Grass', p: 0.12, kind: 'damage', eff: 4, pct: [48, 88], ko_one: [0, 0.4] }, { type: 'Rock', p: 0.55, kind: 'damage', eff: 1, pct: [5.7, 7], ko_one: [0, 0] },
	{ type: 'Fire', p: 0.1, kind: 'damage', eff: 0.5, pct: [2, 3], ko_one: [0, 0] }], types_range: { pct: [2, 99], ko_one: [0, 0.4] } });
/** The fullest decision: a last turn with long names on both lines, a state line for each side, a pick that does nothing
 *  and is for the switch, a protecting move at half odds, Endure against a KO, a likely trap on us and a certain one on
 *  them, their moves that can KO and one that cannot be used, a Hidden Power by type, the note about calls against people. */
const view = (x = {}) => ({
	room: 'battle-gen3ou-1', status: 'ready', id: 'battle-gen3ou-1#7', turn: 47, simple: false, forced: false, hidden: false, win: 0.57, chosen: null, guess: null, options: [], tally: { turns: 0 }, guessFirst: false, saving: { state: 'saving', text: 'x' },
	model: { name: 'X74 round 4', sha256: 'x' }, backend: 'box', ms: 12, opponent: 'someone with a long name',
	last: { turn: 46, theirs: { text: 'used Hidden Power', model: 'Switch to Tyranitar', modelHit: false, modelP: 0.18 }, ours: { pick: 'Hidden Power Grass', pickP: 0.7, chose: 'switch to Skarmory (Skarm)', same: false, refused: true } },
	held: { ours: { verdict: 'likely', p: 0.9992, by: 'Magnet Pull', request: 'maybe', removed: 0, marked: 0.34 }, theirs: { verdict: 'certain', p: null, by: 'Arena Trap', request: null, removed: 0.22 } },
	intent: [{ kind: 'move', id: 'hiddenpowergrass', label: 'Hidden Power', seen: true, p: 0.4, people: { kind: 'move', right: 77.1, n: 218 } }, { kind: 'move', id: 'earthquake', label: 'Earthquake', seen: false, p: 0.25, chance: 0.5 },
		{ kind: 'move', id: 'rockslide', label: 'Rock Slide', seen: false, p: 0.15 }, { kind: 'other_move', id: '', label: 'Any other move', seen: false, p: 0.15 },
		{ kind: 'move', id: 'calmmind', label: 'Calm Mind', seen: true, p: 0.05, mark: { kind: 'cannot', why: 'Taunt', p: 1 } }],
	pick: [{ idx: 8, token: 'move willowisp', label: 'Will-O-Wisp', id: 'willowisp', nick: null, kind: 'move', p: 0.5, dead: { why: 'already badly poisoned', fails: 36, sets: 36, all: true }, swap: { id: 'skarmory', to: 'Skarmory', p: 0.93, total: 0.93, people: { kind: 'switch', right: 71, n: 31 } }, unsure: true },
		{ idx: 6, token: 'move protect', label: 'Protect', id: 'protect', nick: null, kind: 'move', p: 0.1, chance: 0.5, unsure: true },
		{ idx: 7, token: 'move focuspunch', label: 'Focus Punch', id: 'focuspunch', nick: null, kind: 'move', p: 0.06, endure: { shown: false, p: 0.62, chance: 0.5 }, swap: { id: 'skarmory', to: 'Skarmory', p: 0.93, total: 0.93 } },
		{ idx: 0, token: 'switch Skarm', label: 'Switch to Skarmory (Skarm)', id: null, nick: 'Skarm', kind: 'switch', p: 0.3, mark: { kind: 'trapped', verdict: 'likely', by: 'Magnet Pull', p: 0.9992 }, unsure: true },
		{ idx: 1, token: 'switch Bliss', label: 'Switch to Blissey (Bliss)', id: null, nick: 'Bliss', kind: 'switch', p: 0.04, mark: { kind: 'trapped', verdict: 'likely', by: 'Magnet Pull', p: 0.9992 }, unsure: true }],
	team: { hidden: 1, rows: [{ id: 'celebi', species: 'Celebi', p: 0.99 }, { id: 'gengar', species: 'Gengar', p: 0.3 }] },
	mons: [{ slot: 0, id: 'tyranitar', species: 'Tyranitar', active: true, fainted: false, seen: [{ id: 'earthquake', name: 'Earthquake' }], open: 3, guesses: [{ id: 'rockslide', name: 'Rock Slide', p: 0.9 }],
		item: { seen: true, name: 'Leftovers' }, nature: [{ name: 'Adamant', p: 0.6 }], stats: { atk: 400, def: 250, spa: 200, spd: 240, spe: 180 }, range: { spe: [142, 243] } }],
	calc: {
		us: [{ key: 'p1: Pert', id: 'swampert', species: 'Swampert', active: true, fainted: false, hp: [300, 404], sub: [40, 101, 101], said: ['confused: half the time it hits itself instead of moving', 'taunted: no status moves this turn (the Taunt ends after it)'] },
			{ key: 'p1: Skarm', id: 'skarmory', species: 'Skarmory', active: false, fainted: false, hp: [334, 334] }, { key: 'p1: Bliss', id: 'blissey', species: 'Blissey', active: false, fainted: false, hp: [600, 714] }],
		them: [{ id: 'tyranitar', species: 'Tyranitar', active: true, fainted: false, sets: 36, assumed: { weight: 0.3 }, spread: { nature: 'Adamant', evs: [252, 252, 0, 0, 4, 0], src: 'assumed' }, sub: [1, 99, 99],
			item: { id: 'leftovers', name: 'Leftovers', src: 'known' }, ability: { id: 'sandstream', name: 'Sand Stream', src: 'known' }, said: ['locked into Earthquake if it holds a Choice Band (96% of Tyranitar do, by Smogon\'s usage)', 'encored: only Earthquake can be chosen'] },
		{ id: 'skarmory', species: 'Skarmory', active: false, fainted: false, sets: 12, spread: { nature: 'Careful', evs: [252, 0, 0, 0, 252, 4], src: 'assumed' }, item: { id: 'leftovers', name: 'Leftovers', src: 'assumed' }, ability: { id: 'keeneye', name: 'Keen Eye', src: 'assumed' } }],
		out: [{ to: 'tyranitar', active: true, moves: [status('willowisp', 'Will-O-Wisp', { does: 'burns', fails: 'already badly poisoned' }), status('protect', 'Protect', undefined, { chance: 0.5, acc: null }), move('focuspunch', 'Focus Punch', [61, 115])] },
			{ to: 'skarmory', active: false, moves: [status('willowisp', 'Will-O-Wisp', { does: 'burns', fails: null }), status('protect', 'Protect', undefined, { acc: null }), move('focuspunch', 'Focus Punch', [20, 31])] }],
		in: [{ to: 'p1: Pert', active: true, spikes: 0, moves: [hp, move('earthquake', 'Earthquake', [61.2, 96.9], { src: 'likely', chance: 0.5 }), move('rockslide', 'Rock Slide', [40.1, 63.8], { src: 'likely' }), move('explosion', 'Explosion', [80, 140], { src: 'likely' }),
			status('calmmind', 'Calm Mind', undefined, { src: 'seen', cannot: { why: 'Taunt', p: 1 } })] },
		{ to: 'p1: Skarm', active: false, spikes: 41, moves: [hp, move('earthquake', 'Earthquake', [0, 0], { src: 'likely', kind: 'immune', why: 'its type' }), move('rockslide', 'Rock Slide', [6.1, 7.5], { src: 'likely' }), move('explosion', 'Explosion', [30, 40], { src: 'likely' }), status('calmmind', 'Calm Mind', undefined, { src: 'seen' })] },
		{ to: 'p1: Bliss', active: false, spikes: 41, moves: [hp, move('earthquake', 'Earthquake', [60, 80], { src: 'likely' }), move('rockslide', 'Rock Slide', [46.1, 57.5], { src: 'likely' }), move('explosion', 'Explosion', [130, 150], { src: 'likely' }), status('calmmind', 'Calm Mind', undefined, { src: 'seen' })] }],
		speed: { ours: 219, theirs: 158, likely: [158, 243], possible: [142, 243], p_faster: 0.2, p_tie: 0.1, weighted: true, our_stage: -1, their_stage: 2, our_par: true, their_par: false, quick_claw: [false, true] },
		trap: {}, protect: { ours: { n: 1, chance: 0.5 }, theirs: { n: 1, chance: 0.5 } },
	},
	...x });

const SIZES = [['100', 1500, 900], ['tall', 1500, 1392], ['125', 1200, 720], ['150', 1000, 600], ['short', 1500, 560], ['150short', 1000, 440]];
const browser = await chromium.launch({ channel: 'chromium', headless: true });
const page = await browser.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));
await page.setContent('<!doctype html><html><body style="margin:0;background:#888"><div id="room-battle-gen3ou-1" style="height:300px">battle</div></body></html>');
for (const c of code) await page.addScriptTag({ content: c });
const out = [];
let failed = 0;
for (const [what, v] of [['the fullest decision', view()], ['the same, on the public site, replacing a fainted Pokemon', view({ forced: true, public: true, last: null })], ['an ordinary decision', view({ held: null, last: null })]]) {
	for (const [name, width, height] of SIZES) {
		await page.setViewportSize({ width, height });
		const r = await page.evaluate((x) => {
			document.getElementById('gen3ai-panel')?.remove();
			const p = new globalThis.Gen3Panel({ set() {}, guess() {}, rulesSeen() {}, auto() {} });
			p.view(x);
			const n = p.shadow.querySelector('.now');
			const at = n.getBoundingClientRect();
			const box = p.el.getBoundingClientRect();
			return { dense: p.dense, fits: n.scrollHeight <= n.clientHeight + 1 && at.bottom <= innerHeight + 0.5 && at.top >= 0 && box.bottom <= innerHeight + 0.5, needs: n.scrollHeight, has: n.clientHeight, window: innerHeight,
				picks: n.querySelectorAll('.mine .n').length, theirs: n.querySelectorAll('.row:not(.mine)').length, figures: n.querySelectorAll('.sub').length, cut: [...n.querySelectorAll('.lt div, .spd')].filter((e) => e.scrollWidth > e.clientWidth + 1).length,
				text: n.innerText.replace(/\s+/g, ' ').slice(0, 260) };
		}, v);
		const ok = r.fits && r.picks >= 1 && (v.forced || r.theirs >= 1) && r.figures >= 1;
		failed += !ok;
		out.push({ what, size: name, width, height, ok, ...r });
		if (o.shots) await page.screenshot({ path: path.join(o.shots, `fit_${what.split(/[ ,]/)[1] || 'x'}_${name}.png`) });
	}
}
await browser.close();
for (const r of out) console.log(JSON.stringify(r));
console.log(JSON.stringify({ sizes: out.length, failed, pageErrors: errors.slice(0, 3) }));
process.exit(failed || errors.length ? 1 : 0);
