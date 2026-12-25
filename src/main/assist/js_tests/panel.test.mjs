// The panel's own drawing code on a stand-in for the page: that it loads at all, what sits in the part that never scrolls,
// and that the unseen-team list prints no percentage.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

class El {
	constructor(tag) { Object.assign(this, { tag, kids: [], attrs: {}, dataset: {}, style: {}, className: '' }); }
	append(...kids) { this.kids.push(...kids); }
	setAttribute(k, v) { this.attrs[k] = v; }
	addEventListener() {}
	get text() { return this.kids.map((k) => (typeof k === 'string' ? k : k.text)).join(''); }
	all(cls) { return this.kids.flatMap((k) => (typeof k === 'string' ? [] : [...(k.className.split(' ').includes(cls) ? [k] : []), ...k.all(cls)])); }
}
const page = { document: { createElement: (t) => new El(t) }, console };
page.globalThis = page;
for (const f of ['numbers.js', 'panel.js']) vm.runInNewContext(fs.readFileSync(new URL(`../extension/${f}`, import.meta.url), 'utf8'), page);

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

// The defect in 1.2.0: their Explosion took 55% of our Tyranitar and had no number on screen.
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
	for (const dense of ['roomy', 'normal', 'tight']) {
		const t = draw(view({ last }), dense).now.all('lt')[0].text;
		assert.match(t, /turn 21/);
		assert.match(t, /They used Earthquake · as expected \(40%\)/);
		assert.match(t, /You chose Ice Beam · our pick: Surf \(70%\)/);
		assert.doesNotMatch(t, /better|should|mistake|wrong/i);                   // it states what happened, never which was better
	}
	const now = draw(view({ last }), 'normal').now;
	assert.ok(now.text.indexOf('You chose Ice Beam') < now.text.indexOf('Our pick'), 'above our pick, in the part that never scrolls');
	const missed = { ...last, theirs: { ...last.theirs, text: 'switched to Skarmory', modelHit: false, modelP: 0.08 }, ours: { ...last.ours, chose: 'Surf', same: true } };
	const t = draw(view({ last: missed })).now.all('lt')[0].text;
	assert.match(t, /They switched to Skarmory · expected: Earthquake \(gave this 8%\)/);
	assert.match(t, /You chose Surf · our pick too/);
	// they had no choice (we replaced a fainted Pokemon): our side alone; a choice the add-on did not see says so
	assert.match(draw(view({ last: { turn: 5, theirs: null, ours: { pick: 'switch to Skarmory', pickP: 0.9, chose: null, same: false } } })).now.all('lt')[0].text,
		/Our pick: switch to Skarmory \(90%\) · your choice was not seen/);
	// a choice the page never sent, read from the battle's own lines: said, and marked as read from there
	assert.match(draw(view({ last: { turn: 5, theirs: null, ours: { pick: 'switch to Gengar', pickP: 0.6, chose: 'switch to Gengar', same: true, inferred: true } } })).now.all('lt')[0].text,
		/You chose switch to Gengar · our pick too \(read from the battle: the click was not seen\)/);
	assert.equal(draw(view({ last: null })).now.all('lt').length, 0);
	assert.equal(draw(view({ last })).now.all('lt')[0].kids.filter((k) => k.tag === 'div').length, 2);
	assert.equal(draw(view({ last }), 'tiny').now.all('lt')[0].kids.filter((k) => k.tag === 'div').length, 1);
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
