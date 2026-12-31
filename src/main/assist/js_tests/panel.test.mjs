// The panel's own drawing code on a stand-in for the page: that it loads at all, what sits in the part that never scrolls,
// and that the unseen-team list prints no percentage.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

class El {
	constructor(tag) { Object.assign(this, { tag, kids: [], attrs: {}, dataset: {}, style: {}, className: '', classList: { toggle() {} } }); }
	append(...kids) { this.kids.push(...kids); }
	replaceChildren(...kids) { this.kids = kids; }
	querySelector(sel) { return this.all(sel.slice(1))[0] ?? null; }
	setAttribute(k, v) { this.attrs[k] = v; }
	addEventListener(type, f) { (this.on ??= {})[type] = f; }
	get text() { return this.kids.map((k) => (typeof k === 'string' ? k : k.text)).join(''); }
	all(cls) { return this.kids.flatMap((k) => (typeof k === 'string' ? [] : [...(k.className.split(' ').includes(cls) ? [k] : []), ...k.all(cls)])); }
}
const page = { document: { createElement: (t) => new El(t) }, console };
page.globalThis = page;
for (const f of ['numbers.js', 'rules.js', 'health.js', 'lookback.js', 'panel.js']) vm.runInNewContext(fs.readFileSync(new URL(`../extension/${f}`, import.meta.url), 'utf8'), page);

const move = (id, name, pct, o = {}) => ({ id, name, src: 'ours', priority: 0, kind: 'damage', pct, dmg: [50, 60], hp: 300, max_hp: 300, crit_pct: [pct[0] * 2, pct[1] * 2], crit_in: 16, acc: 100, notes: [],
	ko: { one: 0, two: 0.5 }, range: { pct: [pct[0] - 3, pct[1] + 4], ko_one: [0, 0], sets: 12, no_damage: 0 }, ...o });
const view = (o = {}) => ({
	room: 'battle-gen3ou-1', status: 'ready', id: 'battle-gen3ou-1#7', turn: 22, simple: false, forced: false, hidden: false, win: 0.57, chosen: null, guess: null, options: [], tally: { turns: 0 }, last: null,
	intent: [{ kind: 'move', id: 'earthquake', label: 'Earthquake', seen: true, p: 0.4 }, { kind: 'switch', id: 'skarmory', label: 'Switch to Skarmory', seen: true, p: 0.2 },
		{ kind: 'move', id: 'rockslide', label: 'Rock Slide', seen: false, p: 0.15 }, { kind: 'move', id: 'toxic', label: 'Toxic', seen: false, p: 0.1 }, { kind: 'other_move', id: '', label: 'Any other move', seen: false, p: 0.15 }],
	pick: [{ idx: 6, token: 'move surf', label: 'Surf', id: 'surf', nick: null, kind: 'move', p: 0.7 }, { idx: 7, token: 'move icebeam', label: 'Ice Beam', id: 'icebeam', nick: null, kind: 'move', p: 0.2 },
		{ idx: 0, token: 'switch Skarm', label: 'Switch to Skarmory (Skarm)', id: null, nick: 'Skarm', kind: 'switch', p: 0.06 }, { idx: 8, token: 'move toxic', label: 'Toxic', id: 'toxic', nick: null, kind: 'move', p: 0.04 }],
	team: { hidden: 1, rows: [{ id: 'celebi', species: 'Celebi', p: 0.99 }, { id: 'gengar', species: 'Gengar', p: 0.3 }, { id: 'jirachi', species: 'Jirachi', p: 0.02 }] },
	mons: [{ slot: 0, id: 'tyranitar', species: 'Tyranitar', active: true, fainted: false, seen: [{ id: 'earthquake', name: 'Earthquake' }], open: 3, guesses: [{ id: 'rockslide', name: 'Rock Slide', p: 0.9 }],
		item: { seen: true, name: 'Leftovers' }, nature: [{ name: 'Adamant', p: 0.6 }], stats: { atk: 400, def: 250, spa: 200, spd: 240, spe: 180 }, range: { spe: [142, 243] } }],
	calc: {
		us: [{ key: 'p1: Pert', id: 'swampert', species: 'Swampert', active: true, fainted: false, hp: [300, 404] }, { key: 'p1: Skarm', id: 'skarmory', species: 'Skarmory', active: false, fainted: false, hp: [334, 334] }],
		them: [{ id: 'tyranitar', species: 'Tyranitar', active: true, fainted: false, sets: 12, assumed: { weight: 0.3 }, spread: { nature: 'Adamant', evs: [252, 252, 0, 0, 4, 0], src: 'assumed' },
			item: { id: 'leftovers', name: 'Leftovers', src: 'known' }, ability: { id: 'sandstream', name: 'Sand Stream', src: 'known' } }],
		out: [{ to: 'tyranitar', active: true, moves: [move('surf', 'Surf', [46.1, 54.5]), move('icebeam', 'Ice Beam', [12.1, 14.4]), move('toxic', 'Toxic', [0, 0], { kind: 'status' })] }],
		in: [{ to: 'p1: Pert', active: true, spikes: 0, moves: [move('earthquake', 'Earthquake', [31.2, 36.9], { src: 'seen' }), move('rockslide', 'Rock Slide', [20.1, 23.8], { src: 'likely', acc: 90 })] },
			{ to: 'p1: Skarm', active: false, spikes: 41, moves: [move('earthquake', 'Earthquake', [0, 0], { src: 'seen', kind: 'immune', why: 'its type' }), move('rockslide', 'Rock Slide', [6.1, 7.5], { src: 'likely', acc: 90 })] }],
		speed: { ours: 219, theirs: 158, likely: [158, 243], possible: [142, 243], p_faster: 0.2, p_tie: 0, weighted: true, our_stage: 0, their_stage: 0, our_par: false, their_par: false, quick_claw: [false, false] },
	},
	...o,
});
/** The whole panel as `paint` draws it (the bar, the part that never scrolls, the body, the foot). */
const paint = (v, version, lay) => {
	const p = new page.Gen3Panel({}, version);
	p.el = new El('div');
	p.paint(v, 600, 0, lay);
	return p.el;
};
const draw = (v, dense = 'normal') => {
	const p = new page.Gen3Panel({});
	p.dense = dense;
	p.pinned = [];
	const body = new El('div');
	body.append(...p.body(v).flat(4).filter(Boolean));
	const now = new El('div');
	now.append(...p.pinned.flat(4).filter(Boolean));
	return { now, body, p };
};

test('the panel\'s code loads, and a full view draws', () => {
	assert.equal(typeof page.Gen3Panel, 'function');
	const { now, body } = draw(view());
	assert.match(now.text, /Our pick/);
	assert.match(body.text, /Their team/);
});

test('our pick and their expected action, with damage, KO chance and speed, are in the part that never scrolls', () => {
	for (const dense of ['roomy', 'normal', 'tight', 'tiny']) {
		const { now, body } = draw(view(), dense);
		const t = now.text;
		assert.match(t, /Our pick/);
		assert.match(t, /What they will do this turn/);
		assert.ok(t.indexOf('Our pick') < t.indexOf('What they will do this turn'), 'our pick comes first');
		// (the fixture's likely sets disagree, so each line leads with the range over them and the likeliest set follows)
		assert.match(t, /Surf.*43\.1–58\.5%.*likeliest (set )?46\.1–54\.5%/s, `${dense}: our first pick with its damage`);
		assert.match(t, /Earthquake.*28\.2–40\.9%.*likeliest (set )?31\.2–36\.9%/s, `${dense}: their first expected move with its damage`);
		// (the grey part is short at every size: the likeliest set's figure. Its own KO chance and the crit are one hover away)
		if (dense !== 'tight' && dense !== 'tiny') assert.match(t, /Surf.*over 12 likely sets.*likeliest 46\.1–54\.5%/s);
		assert.doesNotMatch(t, /likeliest set|crit/, `${dense}: no long grey line`);
		const surf = now.all('sub').find((x) => /43\.1–58\.5%/.test(x.text));
		assert.match(surf.attrs.title, /likeliest set 46\.1–54\.5%, 2HKO 50%\ncrit \(1 in 16\): 92\.2–109%/, `${dense}: every figure is in the tooltip`);
		assert.match(t, /Speed unsure: 219 vs 158 \(158–243 likely\); 20% of usual spreads outspeed you/);
		assert.doesNotMatch(body.text, /Our pick|What they will do this turn/);
		assert.match(body.text, /Their team.*Their sets/s);
		assert.ok(now.all('mine').length >= 2 && now.all('sub').length >= 3);
	}
	// a short window shows fewer rows and one line each; the rest is folded, never dropped
	const [roomy, tight, tiny] = [draw(view(), 'roomy').now, draw(view(), 'tight').now, draw(view(), 'tiny').now];
	assert.equal(roomy.all('mine').length, 4);
	assert.equal(tight.all('mine').length, 2);
	assert.deepEqual([tiny.all('mine').length, tiny.all('row').length - tiny.all('mine').length], [2, 1]);
	assert.match(tight.text, /show 2 more/);
	assert.match(tight.text, /likeliest 46\.1–54\.5%/);
	assert.match(roomy.text, /Surf70%43\.1–58\.5%to Tyranitarover 12 likely setslikeliest 46\.1–54\.5%Ice Beam/, 'with room: who it hits and over how many sets, then the short grey part');
	assert.match(tight.text, /Surf70%43\.1–58\.5%likeliest 46\.1–54\.5%Ice Beam/);
	const opened = draw(view(), 'tight');
	opened.p.more.pick = true;
	opened.p.pinned = [];
	opened.p.body(view());
	const again = new El('div');
	again.append(...opened.p.pinned.flat(4).filter(Boolean));
	assert.equal(again.all('mine').length, 4);
});

// The defect in 1.2.0: their Explosion on our Tyranitar had no number on screen.
test('a move of theirs that can KO what is out is shown whatever its rank, never behind "show more"', () => {
	const v = view();
	const boom = move('explosion', 'Explosion', [88.1, 103.9], { src: 'likely', ko: { one: 0.19, two: 1 }, range: { pct: [80, 151], ko_one: [0, 1], sets: 12, no_damage: 0 } });
	v.calc.in[0].moves.push(boom);
	for (const dense of ['normal', 'tight', 'tiny']) {
		const t = draw(v, dense).now.text;
		assert.match(t, /Explosion.*not expected, can KO.*80–151%.*KO(: depends on their set,)? up to 100%/s, dense);
	}
	// the network names it among this turn's candidates, low down: it is shown with that chance, not twice
	v.intent.push({ kind: 'move', id: 'explosion', label: 'Explosion', seen: false, p: 0.02 });
	const tight = draw(v, 'tight').now;
	assert.match(tight.text, /Explosion.*can KO/s);
	assert.equal(tight.text.split('Explosion').length - 1, 1);
	assert.doesNotMatch(tight.text, /not expected/);
	// a move that cannot KO stays in its place, folded with the rest
	assert.doesNotMatch(draw(view(), 'tight').now.text, /can KO/);
});

test('the turn before stays on screen: what they did against what was expected, what you chose against our pick', () => {
	const last = { turn: 21, theirs: { text: 'used Earthquake', model: 'Earthquake', modelHit: true, modelP: 0.4, guess: null, guessHit: false },
		ours: { pick: 'Surf', pickP: 0.7, chose: 'Ice Beam', same: false } };
	for (const dense of ['roomy', 'normal']) {
		const t = draw(view({ last }), dense).now.all('lt')[0].text;
		assert.match(t, /turn 21/);
		assert.match(t, /They used Earthquake \(40%\) · as expected/);
		assert.match(t, /You chose Ice Beam · our pick: Surf \(70%\)/);
		assert.doesNotMatch(t, /better|should|mistake|wrong/i);                   // it states what happened, never which was better
	}
	// A short window: the same two lines without the percentages and the turn number, so that the half that matters
	// ("expected Switch to Skarmory") is whole. Nothing forces them onto one line: a long one wraps, it is never cut off.
	const long = { turn: 21, theirs: { text: 'used Hidden Power', model: 'Switch to Tyranitar', modelHit: false, modelP: 0.18 }, ours: { pick: 'Hidden Power Grass', pickP: 0.7, chose: 'Calm Mind', same: false } };
	const tight = draw(view({ last: long }), 'tight').now.all('lt')[0];
	assert.equal(tight.text, 'They used Hidden Power · expected Switch to TyranitarYou chose Calm Mind · our pick Hidden Power Grass');
	const rows = (lt) => lt.kids.filter((k) => k.tag === 'div');
	for (const dense of ['tight', 'tiny']) {
		for (const r of rows(draw(view({ last: long }), dense).now.all('lt')[0])) {
			assert.doesNotMatch(String(r.style.cssText ?? r.attrs.style ?? ''), /nowrap|ellipsis/, `${dense}: a last-turn line is never cut off`);
			assert.match(r.attrs.title, /18%\)|70%\)/, 'the percentages are one hover away');
			assert.doesNotMatch(r.attrs.title, /gave this/);
		}
	}
	assert.equal(draw(view({ last: long }), 'tiny').now.all('lt')[0].text, 'You chose Calm Mind · our pick Hidden Power Grass');
	assert.match(draw(view({ last }), 'tight').now.all('lt')[0].text, /They used Earthquake · as expectedYou chose Ice Beam · our pick Surf/);
	const now = draw(view({ last }), 'normal').now;
	assert.ok(now.text.indexOf('You chose Ice Beam') < now.text.indexOf('Our pick'), 'above our pick, in the part that never scrolls');
	const missed = { ...last, theirs: { ...last.theirs, text: 'switched to Skarmory', modelHit: false, modelP: 0.08, modelTopP: 0.41 }, ours: { ...last.ours, chose: 'Surf', same: true } };
	const t = draw(view({ last: missed })).now.all('lt')[0].text;
	// each percentage beside the action it is the chance of: what they did (8%), what was expected most (41%). The old
	// "expected: Earthquake (gave this 8%)" was read as Earthquake's chance.
	assert.match(t, /They switched to Skarmory \(8%\) · expected Earthquake \(41%\)/);
	assert.doesNotMatch(t, /gave this/);
	assert.match(t, /You chose Surf · our pick too/);
	// they had no choice (we replaced a fainted Pokemon): our side alone; a choice the add-on did not see says so
	assert.match(draw(view({ last: { turn: 5, theirs: null, ours: { pick: 'switch to Skarmory', pickP: 0.9, chose: null, same: false } } })).now.all('lt')[0].text,
		/Our pick: switch to Skarmory \(90%\) · your choice was not seen/);
	// a choice the page never sent, read from the battle's own lines: said, and marked as read from there
	assert.match(draw(view({ last: { turn: 5, theirs: null, ours: { pick: 'switch to Gengar', pickP: 0.6, chose: 'switch to Gengar', same: true, inferred: true } } })).now.all('lt')[0].text,
		/You chose switch to Gengar · our pick too \(read from the battle: the click was not seen\)/);
	// a switch the server refused (a trap): said as that, at every size
	const refused = { turn: 5, theirs: null, ours: { pick: 'Protect', pickP: 0.48, chose: 'switch to Blissey', same: false, inferred: false, refused: true } };
	assert.match(draw(view({ last: refused })).now.all('lt')[0].text, /The server refused switch to Blissey · our pick: Protect \(48%\)/);
	assert.equal(draw(view({ last: refused }), 'tiny').now.all('lt')[0].text, 'The server refused switch to Blissey · our pick Protect');
	assert.equal(draw(view({ last: null })).now.all('lt').length, 0);
	assert.equal(draw(view({ last })).now.all('lt')[0].kids.filter((k) => k.tag === 'div').length, 2);
	assert.equal(draw(view({ last }), 'tiny').now.all('lt')[0].kids.filter((k) => k.tag === 'div').length, 1);
});

test('what cannot happen is drawn as the advice object says: marks, what holds a side in, what a pick is for', () => {
	const v = view();
	// (the rows as `advice.js` hands them over: a likely-trapped switch below the moves, Toxic that does nothing to their
	// active Pokemon and is for the switch, a Protect-class move that works half the time, a taunted move of theirs)
	v.pick = [{ ...v.pick[0] }, { ...v.pick[3], dead: { why: 'already badly poisoned', fails: 12, sets: 12, all: true }, swap: { id: 'skarmory', to: 'Skarmory', p: 0.93, total: 0.93 }, unsure: true },
		{ ...v.pick[1], endure: { shown: true, p: 1, chance: 0.5 } },
		{ ...v.pick[2], mark: { kind: 'trapped', verdict: 'likely', by: 'Arena Trap', p: 0.83 }, unsure: true }];
	v.held = { ours: { verdict: 'likely', p: 0.83, by: 'Arena Trap', request: 'maybe', removed: 0 }, theirs: { verdict: 'certain', p: null, by: 'Magnet Pull', request: null, removed: 0.2 } };
	v.intent = [{ ...v.intent[0] }, { ...v.intent[2] }, { ...v.intent[4] }, { ...v.intent[3], mark: { kind: 'cannot', why: 'Taunt', p: 1 } }];
	v.calc.out[0].moves[2] = move('toxic', 'Toxic', [0, 0], { kind: 'status', pct: undefined, ko: undefined, range: { pct: [0, 0], ko_one: [0, 0], sets: 12, no_damage: 12, fails: 12 }, effect: { does: 'badly poisons', fails: 'already badly poisoned' }, acc: 85 });
	v.calc.out.push({ to: 'skarmory', active: false, moves: [move('surf', 'Surf', [30, 36]), move('icebeam', 'Ice Beam', [10, 12]),
		move('toxic', 'Toxic', [0, 0], { kind: 'status', pct: undefined, ko: undefined, range: undefined, effect: { does: 'badly poisons', fails: 'Poison and Steel types cannot be poisoned' }, acc: 85 })] });
	v.calc.in[0].moves.push(move('toxic', 'Toxic', [0, 0], { src: 'likely', kind: 'status', pct: undefined, ko: undefined, range: undefined, effect: { does: 'badly poisons', fails: null }, acc: 85 }));
	for (const dense of ['roomy', 'normal', 'tight', 'tiny']) {
		const { now, p } = draw(v, dense);
		const t = now.text;
		if (dense !== 'tiny') {
			assert.match(t, /Toxic4%.*fails on Tyranitar \(already badly poisoned\); does nothing to Skarmory either \(Poison and Steel types cannot be poisoned\), their likeliest switch \(93%\)/s, dense);
			assert.equal((t.match(/already badly poisoned/g) || []).length, 1, `${dense}: the reason is said once, not as "fails: …" and again in the sentence`);
		}
		if (dense === 'roomy' || dense === 'normal') assert.match(t, /Ice Beam20%.*not a KO if it uses Endure: Tyranitar has shown Endure, which leaves it at 1 HP and works 50% now/s, dense);
		// what holds each side in is said in the part that never scrolls, at every size: the whole sentence with room, a
		// few words without (the share the network gave the switches that were taken out is never dropped)
		if (dense === 'roomy' || dense === 'normal') {
			assert.match(t, /You are likely held in by Tyranitar's Arena Trap \(83% of Tyranitar have it, by Smogon's usage\): a switch would then be refused\./, dense);
			assert.match(t, /They cannot switch: held in by your Magnet Pull\. The network gave a switch 20%; its other figures are shown unchanged\./, dense);
		} else {
			assert.match(t, /You are likely trapped: Arena Trap \(83% of Tyranitar\)\./, dense);
			assert.match(t, /They cannot switch: your Magnet Pull\. The network gave a switch 20%\./, dense);
		}
		// a marked row keeps the network's own figure, says why, and is drawn quieter and never as the first choice
		p.more = { pick: true, intent: true, grid: false };
		p.pinned = [p.lastTurn(v), p.ours(v), p.expected(v)];
		const all = new El('div');
		all.append(...p.pinned.flat(4).filter(Boolean));
		const sw = all.all('mine').find((r) => /Skarmory/.test(r.text));
		assert.match(sw.text, /Switch to Skarmory \(Skarm\)likely trapped: Arena Trap \(83% of Tyranitar\)6%/);
		assert.match(sw.className, /\boff\b/);
		assert.doesNotMatch(sw.className, /\btop\b/);
		const theirs = all.all('row').find((r) => /^Toxic/.test(r.text) && !/mine/.test(r.className));
		assert.match(theirs.text, /Toxicguesscannot be used: Taunt10%/);
		assert.match(theirs.className, /\boff\b/);
	}
	// a move that does no damage and works: what it does, with its chance to hit (not in a short window: no news there)
	const ok = view();
	ok.calc.out[0].moves[2] = move('toxic', 'Toxic', [0, 0], { kind: 'status', pct: undefined, ko: undefined, range: undefined, effect: { does: 'badly poisons', fails: null }, acc: 85 });
	const roomy = draw(ok, 'roomy');
	roomy.p.more = { pick: true, intent: false, grid: false };
	const shown = new El('div');
	shown.append(...[roomy.p.ours(ok)].flat(4).filter(Boolean));
	assert.match(shown.text, /Toxic4%badly poisons Tyranitar.*85% to hit/s);
	const tight = draw(ok, 'tight');
	tight.p.more = { pick: true, intent: false, grid: false };
	const few = new El('div');
	few.append(...[tight.p.ours(ok)].flat(4).filter(Boolean));
	assert.doesNotMatch(few.text, /badly poisons/);
});

test('under a status move of ours the panel draws the line the advice object carries: they can cure it', () => {
	const v = view();
	v.calc.out[0].moves[2] = move('toxic', 'Toxic', [0, 0], { kind: 'status', pct: undefined, ko: undefined, range: undefined, effect: { does: 'badly poisons', fails: null }, acc: 85, cures: ['refresh', 'rest', 'naturalcure'] });
	const ours = (x, dense) => {
		const d = draw(x, dense);
		d.p.more = { pick: true, intent: false, grid: false };
		const e = new El('div');
		e.append(...[d.p.ours(x)].flat(4).filter(Boolean));
		return e.text;
	};
	// the row as `advice.js` hands it over; the panel works nothing out: with no `cure` on the row it says nothing
	assert.doesNotMatch(ours(v, 'roomy'), /cure|Refresh/);
	const toxic = v.pick.findIndex((r) => r.id === 'toxic');
	const withCure = (cure, more = {}) => ({ ...v, pick: v.pick.map((r, i) => (i === toxic ? { ...r, cure, ...more } : r)) });
	for (const dense of ['roomy', 'normal', 'tight', 'tiny']) {
		const t = ours(withCure({ by: 'refresh', sure: true, p: 1 }), dense);
		assert.match(t, /Toxic4%.*they have shown Refresh and can cure it/s, dense);
		assert.equal((t.match(/can cure it/g) || []).length, 1, `${dense}: under that one move`);
		assert.match(t, /Toxic4%/, 'the network\'s figure for the pick is as it was');
	}
	assert.match(ours(withCure({ by: 'rest', sure: true, p: 1 }), 'normal'), /Toxic4%.*they have shown Rest and can sleep it off/s);
	assert.match(ours(withCure({ by: 'naturalcure', sure: true, p: 1 }), 'normal'), /Toxic4%.*Natural Cure: cured when it switches out/s);
	assert.match(ours(withCure({ by: 'refresh', sure: false, p: 0.23 }), 'normal'), /Toxic4%.*may have Refresh \(23%\)/s);
	// beside what the pick does to the Pokemon expected in: the cure first (it is about the one that is in)
	v.calc.out.push({ to: 'skarmory', active: false, moves: [move('toxic', 'Toxic', [0, 0], { kind: 'status', pct: undefined, ko: undefined, range: undefined, effect: { does: 'badly poisons', fails: 'Poison and Steel types cannot be poisoned' }, acc: 85 })] });
	assert.match(ours(withCure({ by: 'refresh', sure: true, p: 1 }, { swap: { id: 'skarmory', to: 'Skarmory', p: 0.93, total: 0.93 } }), 'normal'),
		/they have shown Refresh and can cure it · does nothing to Skarmory either \(Poison and Steel types cannot be poisoned\), their likeliest switch \(93%\)/);
});

test('under a damaging move of ours the panel draws the line the advice object carries: they can turn it back', () => {
	const v = view();
	const ours = (x, dense) => {
		const d = draw(x, dense);
		d.p.more = { pick: true, intent: false, grid: false };
		const e = new El('div');
		e.append(...[d.p.ours(x)].flat(4).filter(Boolean));
		return e.text;
	};
	// the panel works nothing out: with no `back` on a row it says nothing of the kind
	assert.doesNotMatch(ours(v, 'roomy'), /Counter|Mirror Coat/);
	const first = v.pick.findIndex((r) => r.kind === 'move');
	const label = v.pick[first].label;
	const withBack = (back) => ({ ...v, pick: v.pick.map((r, i) => (i === first ? { ...r, back } : r)) });
	for (const dense of ['roomy', 'normal', 'tight', 'tiny']) {
		const t = ours(withBack({ by: 'counter', sure: true, p: 1 }), dense);
		assert.ok(t.indexOf('they have shown Counter') > t.indexOf(label), `${dense}: under ${label}`);
		assert.equal((t.match(/they have shown Counter/g) || []).length, 1, `${dense}: under that one move`);
	}
	assert.match(ours(withBack({ by: 'mirrorcoat', sure: true, p: 1 }), 'normal'), /they have shown Mirror Coat/);
	assert.match(ours(withBack({ by: 'counter', sure: false, p: 0.23 }), 'normal'), /may have Counter \(23%\)/);
	assert.match(ours(withBack({ by: 'mirrorcoat', sure: false, p: 0.12 }), 'normal'), /may have Mirror Coat \(12%\)/);
});

test('against a person, their first expected action says how often calls that sure came true; the figure is untouched', () => {
	const v = view();
	v.intent = [{ ...v.intent[0], p: 0.93, people: { kind: 'move', right: 74.4, n: 1852 } }, ...v.intent.slice(1)];
	for (const dense of ['roomy', 'normal', 'tight', 'tiny']) {
		const t = draw(v, dense).now.text;
		assert.match(t, /Earthquake93%.*against people, calls this sure came true about 3 in 4/s, dense);
	}
	const note = draw(v, 'normal').now.all('for').find((x) => /against people/.test(x.text));
	assert.match(note.attrs.title, /rated public games.*74\.4% of 1852 times.*unchanged/s);
	assert.doesNotMatch(draw(v, 'bare').now.text, /against people/);
	assert.doesNotMatch(draw(view(), 'normal').now.text, /against people/);
});

test('the shortest window of all: this turn\'s decision only, our first pick and their first expected action with their figures', () => {
	const last = { turn: 21, theirs: { text: 'used Earthquake', model: 'Earthquake', modelHit: true, modelP: 0.4 }, ours: { pick: 'Surf', pickP: 0.7, chose: 'Ice Beam', same: false } };
	const { now } = draw(view({ last }), 'bare');
	assert.equal(now.all('lt').length, 0, 'the turn before gives way');
	assert.deepEqual([now.all('mine').length, now.all('row').length - now.all('mine').length], [1, 1]);
	assert.match(now.text, /Surf70%43\.1–58\.5%.*Earthquake40%28\.2–40\.9%/s);
	assert.match(now.text, /show 3 more/);
	// replacing a fainted Pokemon: the first two switches, the rest one click away
	const forced = draw(view({ forced: true, intent: null, pick: [1, 2, 3].map((i) => ({ idx: i, token: `switch M${i}`, label: `Switch to M${i}`, id: null, nick: `M${i}`, kind: 'switch', p: 0.3 })) }), 'bare').now;
	assert.equal(forced.all('mine').length, 2);
	assert.match(forced.text, /show 1 more/);
});

test('replacing a fainted Pokemon: every switch is listed with the worst hit it would take', () => {
	const v = view({ forced: true, intent: null, pick: [{ idx: 0, token: 'switch Skarm', label: 'Switch to Skarmory (Skarm)', id: null, nick: 'Skarm', kind: 'switch', p: 1 }] });
	const { now } = draw(v, 'tight');
	assert.match(now.text, /Switch to Skarmory \(Skarm\).*their Rock Slide:.*6\.1–7\.5%/s);
	assert.match(now.text, /You are replacing a Pok/);
});

test('the unseen part of their team is a ranking in words, with its caution, and never a percentage', () => {
	const team = draw(view()).body.kids.find((k) => k.text.startsWith('Their team'));
	assert.match(team.text, /Likely.*Celebi/s);
	assert.match(team.text, /Possible.*Gengar/s);
	assert.doesNotMatch(team.text, /%|Jirachi/);
	assert.match(team.text, /A ranking, not odds: on teams unlike its own it is often wrong, and far too sure\./);
	const all = draw(view({ team: { hidden: 0, rows: [] } })).body.kids.find((k) => k.text.startsWith('Their team'));
	assert.doesNotMatch(all.text, /Likely|ranking/);
});

test('a turn that is still being read shows nothing of the turn before', () => {
	const { now, body } = draw({ ...view(), status: 'reading', reason: null });
	assert.equal(now.kids.length, 0);
	assert.doesNotMatch(body.text, /Surf|Earthquake|%/);
	assert.match(body.text, /Thinking about this turn/);
});

test('the title bar says which add-on this is: the version it was handed, lighter, beside the name', () => {
	const title = paint(view(), '1.2.3').all('bar')[0].kids[0];
	assert.equal(title.tag, 'b');
	assert.equal(title.text, 'gen3ai 1.2.3');
	assert.deepEqual(title.kids.map((k) => (typeof k === 'string' ? k : k.tag)), ['gen3ai', 'span'], 'the version is an element of its own: the style makes it lighter and not bold');
	assert.match(fs.readFileSync(new URL('../extension/panel.js', import.meta.url), 'utf8'), /\.bar b span \{ font-weight: 400;/);
	// handed none (a test, an older content script): the name alone, never a number made up here
	assert.equal(paint(view()).all('bar')[0].kids[0].text, 'gen3ai');
});

test('the notice about Showdown\'s rules is the shared text, and no line about the rules stays on the panel beside it or after it', () => {
	const R = page.Gen3Rules;
	const words = (parts) => parts.map((x) => (typeof x === 'string' ? x : x.q ? `\u201c${x.q}\u201d` : x.a)).join('');
	// not accepted yet, on the public site: the full notice, with its button, and nothing else about the rules
	const first = paint(view({ public: true, rules: true }));
	const notice = first.all('msg')[0];
	assert.equal(notice.text, [R.text.title, ...R.text.paragraphs.map(words), R.button].join(''));
	assert.equal(notice.all('seen').length, 2, 'the quotations are marked as quotations');
	assert.doesNotMatch(first.text, /Our pick/);
	// accepted: the panel says nothing about the rules any more (the yellow line that stayed for ever is gone)
	for (const el of [first, paint(view({ public: true, rules: false })), paint(view({ public: false, rules: false }))]) {
		assert.doesNotMatch(el.text, /Public server|your responsibility/);
		// (and the five handles that resize it: the two sides, the bottom, the two lower corners)
		assert.deepEqual(el.kids.map((k) => k.className), ['rz l', 'rz r', 'rz b', 'rz bl', 'rz br', 'bar', 'cols', 'foot']);
		assert.deepEqual(el.all('cols')[0].kids.map((k) => k.className), el === first ? ['body'] : ['now', 'body']);
	}
	assert.doesNotMatch(paint(view({ public: true, rules: false })).text, new RegExp(R.text.title));
});

// The owner: "see everything at once". Left: this turn's decision. Right: reference.
test('two columns: the decision at the left, the reference at the right, and nothing in both', () => {
	const last = { turn: 21, theirs: { text: 'used Earthquake', model: 'Earthquake', modelHit: true, modelP: 0.4 }, ours: { pick: 'Surf', pickP: 0.7, chose: 'Ice Beam', same: false } };
	const v = view({ last, tally: { turns: 4, guessed: 2, you: 1, model: 2, modelOnGuessed: 1 } });
	for (const [lay, cols] of [[{ cols: 2, width: 700, left: 788, top: 56 }, 2], [{ cols: 1, width: 350, left: 838, top: 56 }, 1], [undefined, 1]]) {
		const el = paint(v, '1.2.4', lay);
		assert.equal(el.dataset.cols, cols);
		assert.equal(el.style.width, `${(cols === 2 ? 700 : 350) - 2}px`);
		const [left, right] = el.all('cols')[0].kids;
		assert.deepEqual([left.className, right.className], ['now', 'body']);
		const tags = (x, tag) => x.kids.flatMap((k) => (typeof k === 'string' ? [] : [...(k.tag === tag ? [k] : []), ...tags(k, tag)]));
		const titles = (x) => tags(x, 'h3').map((k) => k.kids[0]);
		assert.deepEqual(titles(left), ['Our pick', 'What they will do this turn']);
		assert.deepEqual(titles(right), ['Their team', 'Their sets', 'You versus the model']);
		// the last-turn lines, our pick with damage and speed, their expected action: left only
		assert.equal(left.all('lt').length, 1);
		assert.ok(left.all('mine').length >= 2 && left.all('spd').length >= 1 && left.all('row').length > left.all('mine').length);
		assert.deepEqual([right.all('lt').length, right.all('mine').length, right.all('row').length, right.all('spd').length], [0, 0, 0, 0]);
		// their team, their sets, the switch-in table: right only (the table is open where it has a column of its own)
		assert.deepEqual([left.all('mon').length, left.all('ins').length, left.all('grid').length, left.all('kv').length], [0, 0, 0, 0]);
		assert.equal(right.all('mon').length, 1);
		assert.equal(right.all('ins').length, 1);
		assert.equal(right.all('grid').length, cols === 2 ? 1 : 0);
		assert.match(right.all('ins')[0].text, /^Tyranitar moves into your switch-ins/);
		assert.doesNotMatch(left.text, /Their team|Their sets|switch-ins|You versus the model/);
		assert.doesNotMatch(right.text, /Our pick|What they will do this turn|You chose/);
		// each column has its own height and scrolls by itself
		if (cols === 2) assert.deepEqual([left.style.cssText, right.style.cssText], ['max-height:600px', 'max-height:600px']);
	}
	// one column where two would fit, when there is no decision to show: the Simple view, a turn being read from the start
	for (const o of [{ simple: true }, { status: 'reading' }, { status: 'ended', reason: 'This battle is over.' }]) {
		const el = paint(view(o), '1.2.4', { cols: 2, width: 700, left: 788, top: 56 });
		assert.equal(el.dataset.cols, 1);
		assert.deepEqual([el.style.width, el.style.left], ['348px', '1138px'], 'at the same right edge');
	}
	// a turn being read keeps the two columns of the turn before (the panel does not jump every turn), and shows nothing old
	const p = new page.Gen3Panel({});
	p.el = new El('div');
	p.paint(v, 600, 0, { cols: 2, width: 700, left: 788, top: 56 });
	p.paint({ ...v, status: 'reading', reason: null }, 600, 0, { cols: 2, width: 700, left: 788, top: 56 });
	assert.equal(p.el.dataset.cols, 2);
	assert.match(p.el.all('now')[0].text, /Thinking about this turn/);
	assert.doesNotMatch(p.el.all('cols')[0].text, /Surf|Earthquake|%/);
});

test('the placement rule: right of the battle and of its controls, two columns where they fit, the title bar alone where nothing does', () => {
	// (through JSON: the panel's code runs in a context of its own, and its objects are compared by value)
	const place = (win, o = {}) => JSON.parse(JSON.stringify(page.Gen3Panel.place({ win, blocks: [{ left: 0, top: 56, right: 640, bottom: 417 }, { left: 0, top: 426, right: 640, bottom: 570 }], ...o })));
	const lean = (r) => [r.cols, r.width, r.left, r.shrunk];
	// (640 + 8 at the left, 12 at the right: 840 px are left of a 1500 px window, 540 of 1200, 340 of 1000)
	assert.deepEqual(lean(place([1500, 900])), [2, 700, 788, false]);
	assert.deepEqual(lean(place([1920, 1080])), [2, 700, 1208, false]);
	assert.deepEqual(lean(place([1360, 900])), [2, 700, 648, false], 'exactly 700 left: two columns, at the battle\'s edge plus 8');
	assert.deepEqual(lean(place([1359, 900])), [1, 350, 997, false], 'one pixel less: one column');
	assert.deepEqual(lean(place([1200, 720])), [1, 350, 838, false]);
	assert.deepEqual(lean(place([1000, 600])), [1, 340, 648, false], 'a narrower single column rather than a covered battle');
	assert.deepEqual(lean(place([940, 600])), [1, 280, 648, false]);
	// not even a narrow column: the title bar alone, right of the battle while that is free ...
	const narrow = place([939, 600]);
	assert.deepEqual([narrow.shrunk, narrow.bar], [true, { left: 717, top: 56, width: 210 }]);
	// ... else under the controls, else in the page's header; opened by a click it is one column at the window's edge
	assert.deepEqual(place([700, 800]).bar, { left: 478, top: 744, width: 210 });
	assert.deepEqual(place([700, 600]).bar, { left: 478, top: 4, width: 210 });
	assert.deepEqual(lean(place([700, 600])), [1, 350, 338, true]);
	// the larger of the two decides (the newer client's controls can be the wider)
	assert.equal(page.Gen3Panel.place({ win: [1500, 900], blocks: [{ left: 0, top: 56, right: 640, bottom: 417 }, { left: 0, top: 426, right: 700, bottom: 570 }] }).cols, 2);
	assert.deepEqual(lean(page.Gen3Panel.place({ win: [1500, 900], blocks: [{ left: 0, top: 56, right: 640, bottom: 417 }, { left: 0, top: 426, right: 800, bottom: 570 }] })), [1, 350, 1138, false]);
	// another add-on's panel at the right (Showdex's Calcdex): ours ends 8 px before it, in one narrower column
	const dex = [{ left: 1068, top: 56, right: 1500, bottom: 900 }];
	assert.deepEqual(lean(place([1500, 900], { others: dex })), [1, 350, 710, false]);
	assert.deepEqual(lean(place([1920, 1080], { others: [{ left: 1180, top: 56, right: 1920, bottom: 1080 }] })), [1, 350, 822, false]);
	// ... over the battle log instead (its overlay): ours takes the wider stretch, right of it
	assert.deepEqual(lean(place([1500, 900], { others: [{ left: 641, top: 56, right: 1068, bottom: 860 }] })), [1, 350, 1138, false]);
	// ... filling the page: the title bar, where it covers neither
	assert.deepEqual(place([1200, 720], { blocks: [], others: [{ left: 0, top: 56, right: 1200, bottom: 720 }] }).bar, { left: 978, top: 4, width: 210 });
	// no battle on screen (the lobby in front): one column at the window's edge, as before
	assert.deepEqual(lean(page.Gen3Panel.place({ win: [1500, 900], blocks: [] })), [1, 350, 1138, false]);
	// never over the battle, its controls or the other panel, whatever the window (a sweep; the bar's own box when shrunk)
	const meet = (a, b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
	for (let w = 660; w <= 2000; w += 7) {
		for (const h of [440, 600, 900, 1392]) {
			for (const others of [[], [{ left: Math.max(700, w - 432), top: 56, right: w, bottom: h }]]) {
				const blocks = [{ left: 0, top: 56, right: 640, bottom: 417 }, { left: 0, top: 426, right: 640, bottom: 570 }];
				const r = page.Gen3Panel.place({ win: [w, h], blocks, others });
				const at = r.shrunk ? { left: r.bar.left, top: r.bar.top, right: r.bar.left + r.bar.width, bottom: r.bar.top + 44 } : { left: r.left, top: r.top, right: r.left + r.width, bottom: h - 12 };
				// (a window 600 px high or less and too narrow has no free place for the bar under the controls: the header it is)
				for (const b of [...blocks, ...others]) assert.ok(!meet(at, b), `${w}x${h}${others.length ? ' beside another panel' : ''}: ${JSON.stringify(at)} meets ${JSON.stringify(b)}`);
				assert.ok(at.left >= 0 && at.right <= w, `${w}x${h}: inside the window`);
			}
		}
	}
});

// ---------------------------------------------------------------------------------------------- after a game, and the home panel
const H = page.Gen3Health;
/** A game of your own that is over, as the core's view has it (`end`: how it ended, or null when it was played out). */
const over = (end, o = {}) => view({ status: 'ended', reason: 'Them won.', end, canMark: true, inconclusive: false, markNote: null, mine: false, ...o });
const after = (v) => draw(v).body.all('after')[0]?.text ?? null;
// THE RULE: the mark "inconclusive" is offered only when the game ended by the owner's own forfeit, timer or disconnect.
// One test for each ending; the same rule words the home panel's last game (`H.line`).
const ENDINGS = [
	['a win played out', 'win', null, false],
	['a win by their forfeit', 'win', { how: 'forfeit', by: 'them' }, false],
	['a win by their timer', 'win', { how: 'inactivity', by: 'them' }, false],
	['a loss played to the end', 'loss', null, false],
	['a tie', 'tie', null, false],
	['our own forfeit', 'loss', { how: 'forfeit', by: 'us' }, 'You forfeited this game. If you left for an outside reason, mark it inconclusive: it then counts as neither a win nor a loss.'],
	['our own forfeit with the room closed before the result came', 'loss', { how: 'forfeit', by: 'us', said: false }, 'You forfeited this game. If you left for an outside reason, mark it inconclusive: it then counts as neither a win nor a loss.'],
	['our own timer or disconnect', 'loss', { how: 'inactivity', by: 'us' }, 'You lost this game on the timer. If you left for an outside reason, mark it inconclusive: it then counts as neither a win nor a loss.'],
	['an ending whose "how" is unknown', 'loss', { how: null, by: 'us' }, false],
	['an ending whose "by" is unknown', 'loss', { how: 'forfeit', by: null }, false],
	['a forfeit that names nobody', 'loss', { how: 'forfeit' }, false],
];
for (const [name, result, end, want] of ENDINGS) {
	test(`after ${name}: ${want ? 'the mark "inconclusive" is offered' : 'no offer'}; a mark that is on can be removed`, () => {
		assert.equal(after(over(end)), want || null);
		assert.equal(H.offers(end), want ? end.how : null);
		// the home panel's last game goes by the same rule (the saved game says `normal` where the view says nothing)
		const saved = { result, how: end ? end.how : 'normal', by: end?.by ?? null };
		const last = H.line({ at: 0, version: 'v', mode: 'box', box: { state: 'ok', url: 'u', at: 0 }, model: null, save: { state: 'off', tried: [], pieces: 0 }, halt: null,
			last: { game: 'g', endedAt: 0, end: saved, turn: 3, win: null, mark: null, waiting: 0, stuck: null, canMark: true } }, 0, {}).last;
		assert.equal(last.offer, want ? end.how : null);
		// "Remove the mark" stays on any game that carries one, however it ended
		assert.equal(after(over(end, { inconclusive: true })), 'Marked inconclusive: neither a win nor a loss. Remove the mark');
		// a game that is no longer held cannot be marked from the battle panel, and nothing is offered
		assert.equal(after(over(end, { canMark: false })), null);
	});
}

const CHECKED = { v: 1, at: 1_000, version: '1.3.1', mode: 'box', box: { state: 'ok', url: 'http://192.168.1.50:9371', why: null, at: 1_000 }, model: { name: 'X74 round 4', best: true, stored: null, fetching: null },
	save: { state: 'ok', base: 'http://192.168.1.50:9372', tried: ['http://192.168.1.50:9372'], why: null, at: 1_000, pieces: 0, bytes: 0, paused: false, failed: null, stuck: 0, waits: null }, halt: null, last: null };
/** The home panel as `paintHome` draws it from `health.js`'s answer. `on`: what its buttons call. */
const home = (data, { now = 1_000, details = false, on = {}, version = '1.3.1', pageOf = {} } = {}) => {
	const p = new page.Gen3Panel(on, version, { home: true });
	p.el = new El('div');
	p.paintHome(H.line(data, now, { version, asked: now, ...pageOf }), details);
	return p.el;
};

test('the home panel: one plain line, "Ready" with its age, the same title bar as the battle panel, and the items on a click', () => {
	const shut = home(CHECKED);
	assert.equal(shut.all('bar')[0].kids[0].text, 'gen3ai 1.3.1', 'the title bar, as the battle panel\'s');
	assert.equal(shut.all('hl')[0].text, 'Readychecked just now▸');
	assert.match(shut.all('hl')[0].className, /\bok\b/);
	assert.equal(shut.all('it').length, 0, 'one line until it is opened');
	assert.equal(shut.dataset.home, '1');
	assert.equal(shut.dataset.tone, 'ok');
	assert.equal(shut.all('turn')[0].text, 'Ready', 'the shrunk bar says it too');
	const open = home(CHECKED, { details: true });
	assert.deepEqual(open.all('it').map((x) => x.text), ['✓Add-on 1.3.1, and this page was loaded with it · checked just now', '✓The box at http://192.168.1.50:9371 answers and accepts the token · checked just now',
		'✓Advice comes from X74 round 4 (best available), on the box · checked just now', '✓Saving: the box accepts games (http://192.168.1.50:9372), and nothing waits in this browser · checked just now',
		'✓Advice is not stopped · checked just now']);
	// a failure: its own line, no tick on what failed, and no "Ready" anywhere
	const bad = home({ ...CHECKED, box: { state: 'token', url: 'http://192.168.1.50:9371', why: 'wrong or missing token', at: 1_000 } }, { details: true });
	assert.equal(bad.all('say')[0].text, 'The box at http://192.168.1.50:9371 refused the token: copy the token again into the add-on\'s settings.');
	assert.doesNotMatch(bad.text, /Ready/);
	assert.match(bad.all('it')[1].text, /^✗The box at/);
	// an old answer: nothing green, no tick
	const old = home(CHECKED, { now: 1_000 + 200_000, details: true });
	assert.equal(old.all('say')[0].text, 'Checking…');
	assert.ok(old.all('it').every((x) => x.text.startsWith('…') && /last checked 3 min ago$/.test(x.text)));
	// the add-on was updated under the page: said without the core
	assert.equal(home(null, { pageOf: { gone: true } }).all('say')[0].text, 'The add-on was updated: reload this page.');
});

test('the home panel\'s last game: its result, whether it is saved, and the mark set and removed by the game\'s id', () => {
	const said = [];
	const on = { lastMark: (game, set) => said.push([game, set]) };
	const last = (end, more = {}) => ({ ...CHECKED, last: { game: '0123456789abcdef0123', endedAt: 1_000 - 60_000, end, turn: 9, win: 0.3, mark: null, waiting: 0, stuck: null, canMark: true, ...more } });
	const press = (el, label) => el.all('fold').find((b) => b.text === label).on.click();
	// just ended: under the one line without a click; our own forfeit is offered the mark
	let el = home(last({ result: 'loss', how: 'forfeit', by: 'us' }), { on });
	assert.equal(el.all('lg')[0].text, 'Last game: lost, you forfeited · 1 min agoSaved on the box.You forfeited it. If you left for an outside reason, mark it inconclusive.Look back at it');
	press(el, 'mark it inconclusive');
	// marked: it says so, and the mark can be removed
	el = home(last({ result: 'loss', how: 'forfeit', by: 'us' }, { mark: true }), { on });
	assert.equal(el.all('lg')[0].text, 'Last game: lost, you forfeited · 1 min agoSaved on the box.Marked inconclusive: neither a win nor a loss. Remove the markLook back at it');
	press(el, 'Remove the mark');
	assert.deepEqual(said, [['0123456789abcdef0123', true], ['0123456789abcdef0123', false]]);
	// a win, a loss played out: the result, and no offer
	el = home(last({ result: 'win', how: 'normal', by: null }, { waiting: 2 }), { on });
	assert.equal(el.all('lg')[0].text, 'Last game: won, played to the end · 1 min agoNot all of it is on the box yet: 2 pieces wait in this browser.Look back at it');
	assert.deepEqual(el.all('fold').map((b) => b.text), ['Look back at it'], 'no mark is offered; the look-back always is');
	// a mark on a game that was not offered one can still be removed; with saving off nothing can be pressed
	assert.deepEqual(home(last({ result: 'win', how: 'normal', by: null }, { mark: true }), { on }).all('fold').map((b) => b.text), ['Remove the mark', 'Look back at it']);
	assert.deepEqual(home(last({ result: 'loss', how: 'forfeit', by: 'us' }, { canMark: false }), { on }).all('fold').map((b) => b.text), ['Look back at it']);
	// an older game is among the details, not under the one line
	const older = last({ result: 'loss', how: 'normal', by: null }, { endedAt: 1_000 - 3_600_000 });
	assert.equal(home(older).all('lg').length, 0);
	assert.equal(home(older, { details: true }).all('lg')[0].text, 'Last game: lost, played to the end · 1 h agoSaved on the box.Look back at it');
});

test('which panel is drawn: the battle on screen, else a battle being played in another tab of the client, else the home panel', () => {
	const rooms = [];
	page.document.querySelectorAll = () => rooms.map((id) => ({ id: `room-${id}`, offsetParent: {} }));
	page.location = { pathname: '/', hash: '' };
	const p = new page.Gen3Panel({}, '1.3.1', { home: true });
	const v = (room, mine, status = 'ready') => ({ room, mine, status });
	assert.equal(p.current(), null, 'no battle has spoken: the home panel');
	p.views.set('battle-gen3ou-1', v('battle-gen3ou-1', true));
	p.latest = 'battle-gen3ou-1';
	assert.equal(p.current().room, 'battle-gen3ou-1', 'a battle being played keeps the panel though the lobby is in front');
	p.views.set('battle-gen3ou-2', v('battle-gen3ou-2', false, 'watching'));
	p.latest = 'battle-gen3ou-2';
	assert.equal(p.current().room, 'battle-gen3ou-1', 'a watched battle that spoke last does not take it');
	rooms.push('battle-gen3ou-2');
	assert.equal(p.current().room, 'battle-gen3ou-2', 'the battle on screen, played or not');
	rooms.pop();
	// the game is over (the core says `mine: false`) and its room is not on screen: the home panel is back
	p.views.set('battle-gen3ou-1', v('battle-gen3ou-1', false, 'ended'));
	assert.equal(p.current(), null);
	rooms.push('battle-gen3ou-1');
	assert.equal(p.current().status, 'ended', 'while its room is on screen: the battle panel, after the game');
	rooms.pop();
	// a panel made with no home panel (no page makes one so any more: the demo's did until 1.3.2, and kept a finished
	// game on screen there): the battle that spoke last
	const demo = new page.Gen3Panel({}, '1.3.1');
	demo.views.set('battle-gen3ou-1', v('battle-gen3ou-1', false, 'ended'));
	demo.latest = 'battle-gen3ou-1';
	assert.equal(demo.current().room, 'battle-gen3ou-1');
	delete page.document.querySelectorAll;
});

test('a move that MAY be locked out by a Choice Band says so in full: its row takes a second line for the tag, no other row does', () => {
	const x = view();
	x.intent[0].mark = { kind: 'cannot', why: 'Choice Band', p: 0.9583 };
	x.intent[2].mark = { kind: 'cannot', why: 'Taunt', p: 1 };
	const names = draw(x).now.all('n').filter((e) => /^(Earthquake|Switch to Skarmory$|Rock Slide)/.test(e.text));
	assert.match(names[0].text, /^Earthquakelocked out if Choice Band \(96%\)$/);
	assert.equal(names[0].all('no')[0].attrs.title, 'locked out if it holds a Choice Band (96% do)');
	assert.deepEqual(names.map((e) => e.className), names.map((e, i) => (i === 0 ? 'n whole' : 'n')));
});

test('a switch that their ability may hold in says so in full beside any name: its tag takes lines of its own', () => {
	const x = view();
	x.pick[2] = { ...x.pick[2], label: 'Switch to Exeggutor (Longnicknames18)', mark: { kind: 'trapped', verdict: 'likely', by: 'Magnet Pull', p: 0.9992 } };
	x.intent[1].mark = { kind: 'trapped', verdict: 'possible', by: 'Arena Trap', p: 0.4 };
	const names = draw(x).now.all('n');
	const of = (re) => names.find((e) => re.test(e.text));
	assert.equal(of(/Exeggutor/).text, 'Switch to Exeggutor (Longnicknames18)likely trapped: Magnet Pull (>99% of Tyranitar)');
	assert.equal(of(/Exeggutor/).className, 'n whole long');
	assert.equal(of(/^Switch to Skarmory/).className, 'n whole long');
	assert.equal(of(/^Surf/).className, 'n');
	// (what the class does is the stylesheet's: the browser test `fit.mjs` measures it)
});

test('their Explosion says once how often strong players use it, beside the network\'s own figure, whatever row names it', () => {
	const usual = { ids: ['explosion', 'selfdestruct'], hp: 'below 34%', uses: 4693, turns: 39390, per100: 12 };
	const boom = (id, name) => move(id, name, [88.1, 103.9], { src: 'likely', ko: { one: 0.19, two: 1 }, range: { pct: [80, 151], ko_one: [0, 1], sets: 12, no_damage: 0 } });
	const v = view({ usual });
	const lines = (x, dense) => draw(x, dense).now.all('for').filter((e) => /usual rate/.test(e.text));
	// no row names the move: nothing is said
	assert.equal(lines(v, 'normal').length, 0);
	v.calc.in[0].moves.push(boom('explosion', 'Explosion'), boom('selfdestruct', 'Self-Destruct'));
	for (const dense of ['roomy', 'normal', 'tight', 'tiny', 'bare']) {
		const said = lines(v, dense);
		assert.equal(said.length, dense === 'bare' ? 0 : 1, dense);
		if (!said.length) continue;
		assert.equal(said[0].text, page.Gen3Numbers[['tight', 'tiny'].includes(dense) ? 'usualBrief' : 'usual'](usual, 0), dense);
		assert.equal(said[0].attrs.title, page.Gen3Numbers.usualFull(usual));
		assert.match(draw(v, dense).now.text, /Explosion(guess)?not expected, can KO0%.*usual rate/s, `${dense}: the network's figure stands as it was`);
	}
	// it helps with an open choice: the look-back, whose win line needs the room, leaves it out
	for (const dense of ['roomy', 'normal', 'tight', 'tiny']) assert.equal(lines({ ...v, lookback: true }, dense).length, 0, dense);
	// among the network's own rows: under that row, once, and no other word or figure of the panel is another
	v.intent.unshift({ kind: 'move', id: 'explosion', label: 'Explosion', seen: false, p: 0.02 });
	const [with1, without] = [draw(v, 'roomy').now, draw({ ...v, usual: null }, 'roomy').now];
	assert.equal(lines(v, 'roomy').length, 1);
	assert.equal(with1.text.replace(page.Gen3Numbers.usual(usual, 0.02), ''), without.text);
	assert.match(with1.text, /^.*Explosionguess2%.*usual rate.*Earthquake40%/s);
	// a saved decision of an earlier version has no such field: drawn as it was then
	assert.equal(lines({ ...v, usual: undefined }, 'roomy').length, 0);
});

test('a team being made: the panel stays off all of the part one edits in, beside it or as its bar, and is where it was once that is closed', () => {
	const rooms = [];
	const at = (left, top, width, height) => ({ getClientRects: () => [1], getBoundingClientRect: () => ({ left, top, right: left + width, bottom: top + height, width, height }), closest: () => null, id: 'room-teambuilder' });
	page.document.querySelectorAll = (sel) => (/room-team/.test(sel) ? rooms : []);
	const p = new page.Gen3Panel(new Proxy({}, { get: () => () => {} }), '1.4.6', { home: true });
	p.shownRooms = () => [];
	const blocks = () => JSON.parse(JSON.stringify(p.homeBlocks()));
	const place = (win) => JSON.parse(JSON.stringify(page.Gen3Panel.placeHome({ win, blocks: blocks(), size: { width: 300, height: 84 } })));
	assert.deepEqual(blocks(), []);
	// alone, the teambuilder fills the window; one edits in its first 676 px
	rooms.push(at(-1, 56, 1501, 844));
	assert.deepEqual(blocks(), [{ left: -1, top: 56, right: 675, bottom: 900 }]);
	assert.deepEqual(place([1500, 900]), { left: 1188, top: 56, shrunk: false, hidden: false }, 'room beside it: nothing changes');
	assert.deepEqual(place([900, 900]), { left: 678, top: 56, shrunk: true, hidden: false }, 'no room for the open panel: its bar, beside it');
	// too narrow even for the bar: on the client's own top bar, as on the home screen
	assert.equal(place([700, 900]).top, 4);
	// beside a side room it is 660 px wide or less, and a room that is not on screen counts for nothing
	rooms[0] = at(-1, 56, 500, 844);
	assert.deepEqual(blocks(), [{ left: -1, top: 56, right: 499, bottom: 900 }]);
	rooms[0] = { getClientRects: () => [], getBoundingClientRect: () => ({ left: 0, top: 0, right: 0, bottom: 0 }), closest: () => null };
	assert.deepEqual(blocks(), []);
	delete page.document.querySelectorAll;
});

test('the home panel\'s place: top right, else bottom right, else its bar where it meets nothing, and never on the Battle button or a picker', () => {
	const place = (win, blocks, size = { width: 300, height: 90 }) => JSON.parse(JSON.stringify(page.Gen3Panel.placeHome({ win, blocks, size })));
	// the pickers and the Battle button as both public clients put them, measured in the real pages (older; newer)
	const older = [{ left: 47, top: 130, right: 277, bottom: 162 }, { left: 47, top: 186, right: 277, bottom: 235 }, { left: 47, top: 328, right: 277, bottom: 378 }];
	const newer = [{ left: 27, top: 117, right: 273, bottom: 149 }, { left: 27, top: 175, right: 273, bottom: 224 }, { left: 35, top: 287, right: 265, bottom: 337 }];
	for (const blocks of [older, newer]) {
		assert.deepEqual(place([1500, 900], blocks), { left: 1188, top: 56, shrunk: false, hidden: false }, 'top right, where the battle panel stands');
		assert.deepEqual(place([1000, 600], blocks), { left: 688, top: 56, shrunk: false, hidden: false });
		assert.deepEqual(place([700, 900], blocks), { left: 388, top: 56, shrunk: false, hidden: false });
	}
	// a narrow window, the menu in the middle (560 px wide: the pickers at 157 to 403): top right would meet them when the page is scrolled up
	const mid = [{ left: 157, top: 80, right: 403, bottom: 112 }, { left: 157, top: 138, right: 403, bottom: 187 }, { left: 165, top: 249, right: 395, bottom: 299 }];
	assert.deepEqual(place([560, 800], mid), { left: 248, top: 698, shrunk: false, hidden: false }, 'the bottom right');
	// both taken: the bar alone, at the first spot that meets none
	const both = [...mid, { left: 157, top: 700, right: 403, bottom: 760 }];
	assert.deepEqual(place([560, 800], both), { left: 338, top: 188, shrunk: true, hidden: false }, 'between the team picker and the Battle button, at the right');
	// nowhere at all: nothing is drawn rather than something covered
	assert.deepEqual(place([300, 200], [{ left: 0, top: 0, right: 300, bottom: 200 }]), { left: 78, top: 144, shrunk: true, hidden: true });
	// a sweep: wherever the three stand and whatever the window, what is drawn meets none of them and is inside the window
	const meet = (a, b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
	let shrunk = 0;
	let low = 0;
	for (let w = 320; w <= 1700; w += 23) {
		for (const h of [440, 600, 900]) {
			for (let x = 0; x <= w - 246; x += 61) {
				for (let y = -200; y <= h; y += 53) {
					for (const height of [84, 330]) {
						const blocks = [{ left: x, top: y, right: x + 246, bottom: y + 32 }, { left: x, top: y + 58, right: x + 246, bottom: y + 107 }, { left: x + 8, top: y + 170, right: x + 238, bottom: y + 220 }];
						const width = Math.min(300, w - 24);
						const r = page.Gen3Panel.placeHome({ win: [w, h], blocks, size: { width, height } });
						if (r.hidden) continue;
						const at = r.shrunk ? { left: r.left, top: r.top, right: r.left + 210, bottom: r.top + 44 } : { left: r.left, top: r.top, right: r.left + width, bottom: r.top + height };
						for (const b of blocks) assert.ok(!meet(at, b), `${w}x${h}, the menu at ${x},${y}: ${JSON.stringify(at)} meets ${JSON.stringify(b)}`);
						assert.ok(at.left >= 0 && at.top >= 0 && at.right <= w, `${w}x${h}: inside the window`);
						shrunk += r.shrunk;
						low += !r.shrunk && r.top > 56;
					}
				}
			}
		}
	}
	assert.ok(shrunk > 50 && low > 50, 'the sweep reaches the bottom right and the bar');
});

// THE PLACE WITH A SIDE ROOM OPEN (the Lobby beside the battle). The owner's window: about 2560 wide, the battle's room
// 1180 (the log 540 of it), the Lobby the rest. The panel must start at the log's right edge, over the Lobby, and leave
// the log free; only when it does not fit over the side room does it stand at the window's edge, over the log.
const plain = (x) => JSON.parse(JSON.stringify(x));
const settled = (o) => plain(page.Gen3Panel.settle(o));

test('with a side room open the panel starts at the battle log\'s right edge when it fits there, else at the window\'s edge', () => {
	const blocks = [{ left: 0, top: 56, right: 640, bottom: 417 }, { left: 0, top: 426, right: 640, bottom: 570 }];
	const place = (w, side) => plain(page.Gen3Panel.place({ win: [w, 1392], blocks, side }));
	// 2560 wide, the Lobby from 1181: two columns from 1189, not from 1848
	assert.deepEqual((({ cols, left, width, anchor }) => ({ cols, left, width, anchor }))(place(2560, { left: 1181 })), { cols: 2, left: 1189, width: 700, anchor: 'left' });
	assert.deepEqual((({ cols, left, anchor }) => ({ cols, left, anchor }))(place(2560, null)), { cols: 2, left: 1848, anchor: 'right' });
	// the owner's second window: about 1536 wide, the battle 640, the log about 446, the Lobby about 450. Two columns do
	// not fit over that Lobby: ONE column over it, the log free (not two columns over the log)
	assert.deepEqual((({ cols, left, width, anchor }) => ({ cols, left, width, anchor }))(place(1536, { left: 1086 })), { cols: 1, left: 1094, width: 350, anchor: 'left' });
	assert.deepEqual((({ cols, left, width, anchor }) => ({ cols, left, width, anchor }))(place(1500, { left: 1069 })), { cols: 1, left: 1077, width: 350, anchor: 'left' });
	// a side room with less than a narrow column free (a sliver of it at the window's edge): as with no side room
	assert.deepEqual((({ cols, left, anchor }) => ({ cols, left, anchor }))(place(1500, { left: 1300 })), { cols: 2, left: 788, anchor: 'right' });
	// the same rule with one column: 1340 wide, the Lobby from 977 (one 350 px column fits over it)
	assert.deepEqual((({ cols, left, width, anchor }) => ({ cols, left, width, anchor }))(place(1340, { left: 970 })), { cols: 1, left: 978, width: 350, anchor: 'left' });
	assert.deepEqual((({ cols, left, anchor }) => ({ cols, left, anchor }))(place(1340, { left: 1100 })), { cols: 1, left: 978, anchor: 'right' });
	// a narrower column over the side room, down to the least width
	assert.deepEqual((({ cols, left, width }) => ({ cols, left, width }))(place(1400, { left: 1090 })), { cols: 1, left: 1098, width: 290 });
	// never left of the battle, whatever the side room says
	assert.equal(place(2560, { left: 300 }).left, 648);
});

// A PANEL LET GO OVER THE BATTLE'S BUTTONS. The owner dragged the panel (about 865 x 960) off the Lobby and over the
// log; the log's column is narrower than the panel, so it covered Rock Slide and two switch buttons. Let go there, it
// goes onto the log's column, narrowed to it; let go there a second time in a row, it stays.
test('a panel let go over the battle\'s buttons moves onto the log\'s column, narrowed to fit; a second time in a row it stays', () => {
	const controls = { left: 0, top: 426, right: 640, bottom: 570 };
	const column = { left: 648, right: 1180 };
	const win = [2560, 1392];
	const dropped = { left: 420, top: 300, width: 865, height: 960 };
	const first = settled({ box: dropped, win, controls, column });
	assert.deepEqual(first, { box: { left: 648, top: 300, width: 532, height: 960 }, pushed: true, keep: false, moved: true });
	assert.deepEqual(settled({ box: dropped, win, controls, column, pushed: true }), { box: dropped, pushed: true, keep: true, moved: false });
	// a drop that leaves the buttons free is left alone, and the count starts again
	const clear = { left: 1300, top: 200, width: 865, height: 960 };
	assert.deepEqual(settled({ box: clear, win, controls, column, pushed: true }), { box: clear, pushed: false, keep: false, moved: false });
	// let go right of the log's column (over the side room) but still reaching the buttons: the nearest free place at its own size
	const wide = { left: 500, top: 500, width: 1900, height: 500 };
	assert.deepEqual(settled({ box: wide, win, controls, column }).box, { left: 500, top: 578, width: 1900, height: 500 });
	// no log column (a narrow layout): right of the buttons, narrowed to the window, or below them, whichever is nearer
	assert.deepEqual(settled({ box: { left: 500, top: 100, width: 700, height: 500 }, win: [1200, 900], controls }).box, { left: 648, top: 100, width: 540, height: 500 });
	assert.deepEqual(settled({ box: { left: 20, top: 500, width: 400, height: 300 }, win: [1200, 900], controls }).box, { left: 20, top: 578, width: 400, height: 300 });
	// nowhere to go (a window with no room right of the buttons or below them): it stays, as the person's choice
	assert.deepEqual(settled({ box: { left: 100, top: 300, width: 400, height: 250 }, win: [700, 600], controls }), { box: { left: 100, top: 300, width: 400, height: 250 }, pushed: true, keep: true, moved: false });
	// no battle on screen: nothing to keep free
	assert.equal(settled({ box: dropped, win, controls: null, column: null }).moved, false);
});
