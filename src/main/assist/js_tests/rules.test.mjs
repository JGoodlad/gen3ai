// The notice about Showdown's rules: one text with a number, accepted by that number.
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import test from 'node:test';
import '../extension/rules.js';

const R = globalThis.Gen3Rules;
// sha256 of each number's text. A new wording gets the NEXT number and its own line here; a line is never edited.
const TEXTS = {
	1: '118cbcc2102ac773cc59d2b0c3afa8fe336f38e711f36b0d2e0926f001237941',
};

test('the text cannot change without its number: each number\'s text is pinned by hash', () => {
	const hash = crypto.createHash('sha256').update(JSON.stringify(R.text)).digest('hex');
	assert.equal(hash, TEXTS[R.number], `the notice's text is not the one pinned for number ${R.number}: raise \`number\` in extension/rules.js (people who accepted the old text are then `
		+ `shown the new one once) and pin ${hash} under it here`);
	assert.equal(R.number, Math.max(...Object.keys(TEXTS).map(Number)), 'the number only goes up');
});

test('acceptance is of a text, by its number: an update alone never asks again, a new text asks once', () => {
	assert.equal(R.accepted({}), false);
	assert.equal(R.accepted({ rulesSeen: false, rulesAccepted: null }), false);
	const pressed = R.accept(new Date('2026-12-25T10:00:00Z'));
	assert.deepEqual(pressed, { rulesAccepted: R.number, rulesAcceptedAt: '2026-12-25T10:00:00.000Z' });
	assert.equal(R.accepted(pressed), true);
	assert.deepEqual(R.state(pressed), { accepted: true, earlier: false, at: '2026-12-25T10:00:00.000Z' });
	// nothing of the add-on's version is stored or asked: the same settings under any later add-on are still accepted
	assert.deepEqual(Object.keys(pressed), ['rulesAccepted', 'rulesAcceptedAt']);
	// 1.2.2 stored `rulesSeen: true` and no number: that was text 1
	assert.equal(R.accepted({ rulesSeen: true }), R.number === 1);
	assert.deepEqual(R.state({ rulesSeen: true }), { accepted: R.number === 1, earlier: R.number !== 1, at: null });
	// another text's number is not this text's: it is shown again
	for (const old of [{ rulesAccepted: R.number - 1, rulesAcceptedAt: 'then' }, { rulesAccepted: R.number + 1, rulesSeen: true }]) {
		assert.equal(R.accepted(old), false);
		assert.deepEqual(R.state(old), { accepted: false, earlier: true, at: null });
	}
	assert.deepEqual(R.state({}), { accepted: false, earlier: false, at: null });
});
