// "You versus the model": which scored turns the all-time record holds.
import assert from 'node:assert/strict';
import test from 'node:test';
import { playedOn, publicOnly, tally } from '../extension/versus.js';

const turn = (battle, more = {}) => ({ battle, turn: 3, guess: null, model_top: 'm:surf', actual: 'm:surf', ...more });

test('a scored turn says where it was played; one from before it did is told by its host', () => {
	// new records carry the saved games' word for it, and that word decides
	assert.equal(playedOn(turn('192.168.1.50/battle-gen3ou-5', { where: 'demo' })), 'demo');
	assert.equal(playedOn(turn('localhost/battle-gen3ou-5', { where: 'local' })), 'local');
	assert.equal(playedOn(turn('sim3.psim.us/battle-gen3ou-5', { where: 'public' })), 'public');
	assert.equal(playedOn(turn('sim3.psim.us/battle-gen3ou-5', { where: 'demo' })), 'demo');
	// older records: the public site's own hosts are public, everything else was a server of ours
	for (const host of ['sim3.psim.us', 'sim.psim.us', 'play.pokemonshowdown.com', 'SIM3.PSIM.US']) assert.equal(playedOn(turn(`${host}/battle-gen3ou-5`)), 'public', host);
	for (const host of ['192.168.1.50', 'localhost', '127.0.0.1', '[::1]', 'box.local', 'psim.us.example.org', 'notpsim.us', 'play.pokemonshowdown.com.example.org', '']) {
		assert.equal(playedOn(turn(`${host}/battle-gen3ou-5`)), 'local', host);
	}
	assert.equal(playedOn({ where: 'somewhere' }), 'local', 'a word it does not know, and no host: not the public server');
});

test('the all-time tally counts the public server only: demo and local turns are dropped from the store, not hidden', () => {
	const stored = [turn('sim3.psim.us/battle-gen3ou-1'), turn('192.168.1.50/battle-gen3ou-2'), turn('localhost/battle-gen3ou-3'), turn('sim3.psim.us/battle-gen3ou-4', { where: 'public' }),
		turn('192.168.1.50/battle-gen3ou-9', { where: 'demo' }), turn('play.pokemonshowdown.com/battle-gen3ou-6', { actual: 'm:toxic' })];
	const { keep, drop } = publicOnly([11, 12, 13, 14, 15, 16], stored);
	assert.deepEqual(keep, [stored[0], stored[3], stored[5]]);
	assert.deepEqual(drop, [12, 13, 15], 'the keys to delete');
	assert.deepEqual(tally(keep), { turns: 3, model: 2, guessed: 0, you: 0, modelOnGuessed: 0 });
	assert.deepEqual(publicOnly([], []), { keep: [], drop: [] });
});
