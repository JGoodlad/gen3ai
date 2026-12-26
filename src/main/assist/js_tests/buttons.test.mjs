// Our pick on Showdown's own buttons (`extension/buttons.js`): what is drawn, from the one object the panel draws
// "Our pick" from, and which slot of the REQUEST each row stands for. How it sits on the page, over both clients' own
// markup in a real Chromium, is `e2e/buttons.mjs`.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const w = {};
w.globalThis = w;
vm.runInNewContext(fs.readFileSync(new URL('../extension/buttons.js', import.meta.url), 'utf8'), w);
const { plan } = w.Gen3Buttons;
const plain = (x) => JSON.parse(JSON.stringify(x));

const controls = { rqid: 5, moves: ['Ice Beam', 'Surf', 'Hidden Power Grass 70', 'Protect'].map((name, k) => ({ n: k + 1, name, disabled: false })),
	switches: ['Pert', 'Skarm', 'Bliss', 'Ttar'].map((name, i) => ({ i, name, species: name, active: i === 0 })) };
const move = (idx, id, p, x = {}) => ({ idx, token: `move ${id}`, label: id, id, nick: null, kind: 'move', p, ...x });
const sw = (idx, nick, p, x = {}) => ({ idx, token: `switch ${nick}`, label: `Switch to ${nick}`, id: null, nick, kind: 'switch', p, ...x });
const view = (x = {}) => ({ room: 'battle-gen3ou-1', status: 'ready', id: 'battle-gen3ou-1#3', hidden: false, chosen: null, turnedDown: false, onButtons: true, controls,
	pick: [move(7, 'surf', 0.6), sw(4, 'Bliss', 0.3), move(8, 'hiddenpowergrass', 0.05), move(6, 'icebeam', 0.03), sw(2, 'Skarm', 0.02)], ...x });

test('the ring is the first row of our pick, the ranks its first three, each at the slot the request gives it', () => {
	assert.deepEqual(plain(plan(view())).map((r) => [r.token, r.at, r.ring, r.rank]), [
		['move surf', { move: 2 }, true, 1], ['switch Bliss', { switch: 2 }, false, 2], ['move hiddenpowergrass', { move: 3 }, false, 3]]);
});

test('the reader\'s order of our Pokemon is not the request\'s: a switch is placed by the name the request gives', () => {
	// (the reader's action 4 is "Bliss"; the request lists her third)
	assert.deepEqual(plain(plan(view({ pick: [sw(4, 'Bliss', 1)] }))[0].at), { switch: 2 });
	// two Pokemon the request names alike, a name it does not have, the active one: no place, so nothing for that row
	const twice = { ...controls, switches: controls.switches.map((m) => (m.i === 3 ? { ...m, name: 'Bliss' } : m)) };
	assert.equal(plan(view({ controls: twice, pick: [sw(4, 'Bliss', 1)] })).length, 0);
	assert.equal(plan(view({ pick: [sw(4, 'Gone', 1)] })).length, 0);
	assert.equal(plan(view({ pick: [sw(0, 'Pert', 1)] })).length, 0);
});

test('nothing under 1 % gets a rank, but the first pick keeps its ring and rank', () => {
	const rows = plan(view({ pick: [move(7, 'surf', 0.992), sw(4, 'Bliss', 0.005), move(6, 'icebeam', 0.003)] }));
	assert.deepEqual(plain(rows).map((r) => [r.token, r.ring, r.rank]), [['move surf', true, 1]]);
	assert.deepEqual(plain(plan(view({ pick: [move(7, 'surf', 0.004)] }))).map((r) => [r.ring, r.rank]), [[true, 1]]);
});

test('a pick that may not work is dashed, and says why', () => {
	const rows = plan(view({ pick: [
		sw(4, 'Bliss', 0.5, { unsure: true, mark: { kind: 'trapped', verdict: 'likely', by: 'Magnet Pull', p: 0.99 } }),
		move(7, 'surf', 0.3, { unsure: true, dead: { all: true }, swap: { id: 'x', to: 'X', p: 0.9, total: 0.9 } }),
		move(9, 'protect', 0.2, { unsure: true, chance: 0.25 })] }));
	assert.deepEqual(rows.map((r) => r.dashed), [true, true, true]);
	assert.match(rows[0].why, /probably trapped/);
	assert.match(rows[1].why, /for the switch the network expects/);
	assert.match(rows[2].why, /may well not work/);
	assert.equal(plan(view())[0].dashed, false);
});

test('nothing is drawn while a turn is read, before a guess, after a choice or a refused one, with the setting off, without advice', () => {
	for (const x of [{ status: 'reading' }, { status: 'ended' }, { hidden: true }, { chosen: 'move surf' }, { turnedDown: true }, { onButtons: false }, { pick: [] }, { pick: null }, { controls: null }]) {
		assert.equal(plan(view(x)).length, 0, JSON.stringify(x));
	}
	assert.equal(plan(null).length, 0);
});

test('Struggle is the request\'s one move, and only then has a place', () => {
	const only = { ...controls, moves: [{ n: 1, name: 'Struggle', disabled: false }] };
	assert.deepEqual(plain(plan(view({ controls: only, pick: [move(10, 'struggle', 1)] }))[0].at), { move: 1 });
	assert.equal(plan(view({ pick: [move(10, 'struggle', 1)] })).length, 0);
});
