// What a sent choice looks like on the wire (`extension/choice.js`): the one place that knows, read by the session, the
// saver and the page hook. The real site sends the request id with a suffix; only the number before the dot is the id.
import assert from 'node:assert/strict';
import test from 'node:test';
import '../extension/choice.js';

const { splitChoice, splitSent, autoplayable } = globalThis.Gen3Choice;
const REAL = '2.fedcba9876543210';       // the form the public site's page sends (the digits here are made up)
const pick = (c, ...keys) => Object.fromEntries(keys.map((k) => [k, c[k]]));

test('the request id is the number before the dot, whatever follows it', () => {
	for (const [sent, what] of [[`/choose switch 2|${REAL}`, 'switch 2'], [`/choose move 1|${REAL}`, 'move 1'], [`/move 1|${REAL}`, 'move 1'], [`/switch 2|${REAL}`, 'switch 2'],
		[`/choose move earthquake|${REAL}`, 'move earthquake'], [`/team 213456|${REAL}`, 'team 213456']]) {
		assert.deepEqual(pick(splitChoice(sent), 'what', 'undo', 'rqid', 'suffix', 'odd'), { what, undo: false, rqid: 2, suffix: 'fedcba9876543210', odd: false }, sent);
	}
	assert.deepEqual(pick(splitChoice('/choose move 2|38'), 'what', 'rqid', 'suffix', 'tail', 'odd'), { what: 'move 2', rqid: 38, suffix: null, tail: '38', odd: false });
	assert.deepEqual(pick(splitChoice('/choose move 2|14.'), 'rqid', 'suffix', 'odd'), { rqid: 14, suffix: '', odd: false });
	assert.deepEqual(pick(splitChoice('/choose move 2|14.AB-cd_9'), 'rqid', 'suffix', 'odd'), { rqid: 14, suffix: 'AB-cd_9', odd: false });
	// 1.2.2's comparison, kept here as the reason this file exists: the whole text is no number
	assert.ok(Number.isNaN(Number(REAL)));
});

test('a message that names no request, and one whose request id cannot be read', () => {
	for (const sent of ['/choose move 2', '/move 2', '/choose move 2|', '/choose move 2| ']) assert.deepEqual(pick(splitChoice(sent), 'what', 'rqid', 'suffix', 'odd'), { what: 'move 2', rqid: null, suffix: null, odd: false }, sent);
	// a tail that is no request id this add-on knows: never a guessed number, and it says so
	for (const tail of ['abc', 'x.12', '-3', '1e3', '0x10', '12 34', '2.eb99 x']) assert.deepEqual(pick(splitChoice(`/choose move 2|${tail}`), 'rqid', 'odd', 'tail'), { rqid: null, odd: true, tail }, tail);
});

test('taking a choice back, in both clients\' words, with and without the suffix', () => {
	for (const [sent, rqid] of [['/undo', null], ['/choose undo', null], ['/undo |38', 38], [`/undo |${REAL}`, 2], [`/choose undo|${REAL}`, 2]]) {
		assert.deepEqual(pick(splitChoice(sent), 'undo', 'what', 'rqid'), { undo: true, what: '', rqid }, sent);
	}
	assert.equal(splitChoice('/choose move undoing|3').undo, false);
});

test('only a battle\'s own commands are read at all', () => {
	for (const sent of ['/utm abc', '/challenge x, gen3ou', 'hello|2', '/timer on', '/chooser move 1', '', null, undefined, '/Choose move 1']) assert.equal(splitChoice(sent), null, String(sent));
	assert.deepEqual(pick(splitChoice('/forfeit'), 'cmd', 'what', 'undo'), { cmd: 'forfeit', what: '', undo: false });
	assert.equal(splitSent(`battle-gen3ou-12|/choose move 1|${REAL}`).room, 'battle-gen3ou-12');
	assert.equal(splitSent(`battle-gen3ou-12|/choose move 1|${REAL}`).rqid, 2);
	for (const sent of ['lobby|/choose move 1', '|/choose move 1', '/choose move 1|3', 'battle-gen3ou-12|hello', 'battle-GEN3-1|/choose move 1']) assert.equal(splitSent(sent), null, sent);
});

test('what autoplay may write: one move or switch in a battle room, with no request id or a plain one', () => {
	for (const ok of ['battle-gen3ou-1|/choose move earthquake|3', 'battle-gen3ou-1|/choose move earthquake', 'battle-gen3ou-1|/choose switch Flygon|12', 'battle-gen3ou-1|/choose switch Mr. Mime|12']) assert.equal(autoplayable(ok), true, ok);
	for (const no of [`battle-gen3ou-1|/choose move earthquake|${REAL}`, 'battle-gen3ou-1|/choose move earthquake|x', 'battle-gen3ou-1|/move earthquake|3', 'battle-gen3ou-1|/undo', 'battle-gen3ou-1|/forfeit',
		'battle-gen3ou-1|/choose move earthquake, move surf|3', 'battle-gen3ou-1|/choose team 123|3', 'lobby|/choose move earthquake|3', 'battle-gen3ou-1|/choose move earthquake|3\nlobby|hi', 'battle-gen3ou-1|hello',
		'battle-gen3ou-1|/choose move EARTHQUAKE|3', 'battle-gen3ou-1|/choose default|3', null, 42]) assert.equal(autoplayable(no), false, String(no));
});
