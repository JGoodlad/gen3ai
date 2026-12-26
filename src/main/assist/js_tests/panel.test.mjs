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
	addEventListener() {}
	get text() { return this.kids.map((k) => (typeof k === 'string' ? k : k.text)).join(''); }
	all(cls) { return this.kids.flatMap((k) => (typeof k === 'string' ? [] : [...(k.className.split(' ').includes(cls) ? [k] : []), ...k.all(cls)])); }
}
const page = { document: { createElement: (t) => new El(t) }, console };
page.globalThis = page;
for (const f of ['numbers.js', 'rules.js', 'panel.js']) vm.runInNewContext(fs.readFileSync(new URL(`../extension/${f}`, import.meta.url), 'utf8'), page);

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
const paint = (v, version) => {
	const p = new page.Gen3Panel({}, version);
	p.el = new El('div');
	p.paint(v, 600, 0);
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
		if (dense !== 'tight' && dense !== 'tiny') assert.match(t, /Surf.*over 12 likely sets.*likeliest set 46\.1–54\.5%, 2HKO 50%/s);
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
	assert.doesNotMatch(tight.text, /crit/);
	assert.match(roomy.text, /crit \(1 in 16\)/);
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

test('against a person, their first expected action says how often calls that sure came true; the figure is untouched', () => {
	const v = view();
	v.intent = [{ ...v.intent[0], p: 0.93, people: { kind: 'move', right: 77.1, n: 218 } }, ...v.intent.slice(1)];
	for (const dense of ['roomy', 'normal', 'tight', 'tiny']) {
		const t = draw(v, dense).now.text;
		assert.match(t, /Earthquake93%.*against people, calls this sure came true about 3 in 4/s, dense);
	}
	const note = draw(v, 'normal').now.all('for').find((x) => /against people/.test(x.text));
	assert.match(note.attrs.title, /rated public games.*77\.1% of 218 times.*unchanged/s);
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
		assert.deepEqual(el.kids.map((k) => k.className), el === first ? ['bar', 'body', 'foot'] : ['bar', 'now', 'body', 'foot']);
	}
	assert.doesNotMatch(paint(view({ public: true, rules: false })).text, new RegExp(R.text.title));
});
