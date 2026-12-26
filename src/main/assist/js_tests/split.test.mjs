// Your own ratio between the battle and its log (`extension/split.js`): the rule (the limits, the size classes, what is
// remembered, when nothing is applied) as plain arithmetic. How it sits on both clients' own markup, and real mouse
// clicks on a scaled battle, are `e2e/buttons.mjs` and the bench's split scene.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const w = {};
w.globalThis = w;
vm.runInNewContext(fs.readFileSync(new URL('../extension/split.js', import.meta.url), 'utf8'), w);
const S = w.Gen3Split;

test('the window size classes: under 1280, 1280 to 1919, 1920 and over', () => {
	assert.deepEqual([800, 1279, 1280, 1536, 1919, 1920, 2560].map(S.classOf), ['narrow', 'narrow', 'mid', 'mid', 'mid', 'wide', 'wide']);
});

test('the largest scale: the log keeps 300 px (the panel\'s narrowest column, its gaps and 4 px to spare) and the battle side stays inside the window', () => {
	// (the panel's own figures, read from its file: beside another add-on's panel it stands over the log, and with less
	// than this it shrank to its title bar)
	const panel = fs.readFileSync(new URL('../extension/panel.js', import.meta.url), 'utf8');
	const num = (name) => Number(new RegExp(`const ${name} = (\\d+);`).exec(panel)[1]);
	assert.equal(S.LOG, num('LEAST') + 2 * num('GAP') + 4);
	assert.equal(S.LOG, 300);
	// (the rooms measured in both public clients: the owner's 2560 x 1392 with the Lobby open, and 1500 x 900)
	assert.equal(S.largest({ roomRight: 1180, battleLeft: 0, battleTop: 56, winH: 1392 }), 1.37);
	assert.equal(S.largest({ roomRight: 1743, battleLeft: 0, battleTop: 56, winH: 1392 }), 2.25);
	assert.equal(S.largest({ roomRight: 1068, battleLeft: 0, battleTop: 56, winH: 900 }), 1.2);
	assert.equal(S.largest({ roomRight: 957, battleLeft: 0, battleTop: 56, winH: 900 }), 1.02);
	// (the room the marks add to the controls counts with their height)
	assert.equal(S.largest({ roomRight: 1743, battleLeft: 0, battleTop: 56, winH: 900 }), 1.48);
	assert.equal(S.largest({ roomRight: 1743, battleLeft: 0, battleTop: 56, winH: 900, more: 52 }), 1.35);
	// a short window: the height decides ((720 - 56) / 570)
	assert.equal(S.largest({ roomRight: 1743, battleLeft: 0, battleTop: 56, winH: 720 }), 1.16);
	// exactly on a hundredth stays on it (no rounding error takes it below)
	assert.equal(S.largest({ roomRight: 300 + 640 * 1.25, battleLeft: 0, battleTop: 0, winH: 5000 }), 1.25);
});

test('the scale really used: never below 0.8, above 1 only as far as the room allows, never made smaller than 1 by the room', () => {
	assert.equal(S.scaleFor(1.3, 1.4), 1.3);
	assert.equal(S.scaleFor(1.5, 1.4), 1.4);
	assert.equal(S.scaleFor(1.5, 0.9), 1, 'a room too small for more than Showdown\'s own size leaves Showdown\'s own size');
	assert.equal(S.scaleFor(0.85, 0.5), 0.85, 'a smaller battle is the person\'s own choice, whatever the room');
	assert.equal(S.scaleFor(0.5, 1.4), 0.8);
	assert.equal(S.scaleFor(Number.NaN, 1.4), 1);
	assert.equal(S.scaleFor(0, 1.4), 1);
	assert.equal(S.scaleFor(1.234, 1.4), 1.23);
	assert.deepEqual([...S.range(0.9)], [0.8, 1]);
	assert.deepEqual([...S.range(1.4)], [0.8, 1.4]);
});

test('the one stylesheet: empty at Showdown\'s own size; else the battle side zoomed and the log\'s edge at 640 times the scale', () => {
	assert.equal(S.css(1), '');
	const t = S.css(1.3);
	assert.match(t, /\.ps-room:not\(\.small-layout\):not\(\.tiny-layout\):has\(> \.battle\):has\(> \.battle-controls\) > \.battle, [^{]*> \.foehint, [^{]*> \.battle-controls \{ zoom: 1\.3 !important; \}/);
	assert.match(t, /> \.battle-log, [^{]*> \.battle-log-add \{ left: 832px !important; \}/);
	assert.match(t, /> \.battle-userlist \{ left: 833px !important; \}/);
	assert.match(t, /\.ps-room:has\(> \.scrollable-battle-container\[style="width: 640px;"\]\) > \.scrollable-battle-container \{ zoom: 1\.3 !important; \}/);
	assert.match(t, /> \.battle-log, [^{]*> \.chat-log-add, [^{]*> \.userlist \{ left: 832px !important; \}/);
	assert.match(S.css(0.8), /left: 512px/);
});

test('the page is recognised only with the client\'s own numbers at the scale in place', () => {
	// (measured in the older client at 1.3: phase 1 of this feature)
	const at13 = { s: 1.3, structure: true, battle: { left: 0, top: 56, width: 832, height: 469 }, picture: { left: 0, top: 56, width: 832, height: 468 },
		controls: { left: 0, top: 537, width: 832, height: 188 }, log: { left: 832, top: 56, width: 348, height: 1296 } };
	assert.equal(S.fits(at13), true);
	assert.equal(S.fits({ ...at13, s: 1 }), false, 'the same boxes are not the client\'s own at another scale');
	assert.equal(S.fits({ ...at13, structure: false }), false, 'another layout of the client\'s');
	assert.equal(S.fits({ ...at13, battle: { ...at13.battle, width: 900 } }), false, 'a picture of another size');
	assert.equal(S.fits({ ...at13, controls: { ...at13.controls, width: 700 } }), false, 'controls of another width');
	assert.equal(S.fits({ ...at13, controls: { ...at13.controls, top: 560 } }), false, 'controls elsewhere');
	assert.equal(S.fits({ ...at13, log: { ...at13.log, left: 840 } }), false, 'a log that does not start at the battle\'s edge');
	assert.equal(S.fits({ ...at13, picture: null }), false);
	const at1 = { s: 1, structure: true, battle: { left: 0, top: 56, width: 640, height: 361 }, picture: { left: 0, top: 56, width: 640, height: 360 },
		controls: { left: 0, top: 426, width: 640, height: 144 }, log: { left: 640, top: 56, width: 540, height: 1296 } };
	assert.equal(S.fits(at1), true);
});

test('when the stylesheet changes, and when nothing is applied', () => {
	const page = (x = {}) => ({ structure: true, fits: true, open: true, fresh: false, ...x });
	const base = { on: true, page: page(), applied: 1, target: 1.3, windowChanged: false, dragging: false, broken: false };
	const d = (x) => ({ ...S.decide({ ...base, ...x }) });
	// off: Showdown's own page, no line
	assert.deepEqual(d({ on: false, applied: 1.3 }), { set: 1, line: false, broken: false });
	// no battle room on screen: left as it is (it matches nothing), no line
	assert.deepEqual(d({ page: null }), { set: null, line: false, broken: false });
	// another layout of the client's own (the older client's small layout, the newer one's own scale below 1): out, nothing broken
	assert.deepEqual(d({ page: page({ structure: false, fits: false }), applied: 1.3 }), { set: 1, line: false, broken: false });
	// the markup is there but its numbers are not the client's own with a scale in place: out at once, and it stays out
	assert.deepEqual(d({ page: page({ fits: false }), applied: 1.3 }), { set: 1, line: false, broken: true });
	assert.deepEqual(d({ broken: true }), { set: null, line: false, broken: true });
	// with a choice open nothing moves under the pointer...
	assert.deepEqual(d({}), { set: null, line: true, broken: false });
	// ...unless the window itself changed, or the room has just come on screen; and between turns it follows
	assert.equal(d({ windowChanged: true }).set, 1.3);
	assert.equal(d({ page: page({ fresh: true }) }).set, 1.3);
	assert.equal(d({ page: page({ open: false }) }).set, 1.3);
	assert.equal(d({ applied: 1.3, page: page({ open: false }) }).set, null);
	// while the line is dragged, the drag writes the stylesheet itself
	assert.deepEqual(d({ dragging: true, page: page({ open: false }) }), { set: null, line: true, broken: false });
});

/** A page with nothing on it, and a store, for one instance of the class. */
function instance(width, kept = {}) {
	const style = { setAttribute() {}, isConnected: true, textContent: '' };
	const doc = { head: { append() {} }, documentElement: { append() {} }, createElement: () => style, querySelectorAll: () => [] };
	const store = { getItem: (k) => kept[k] ?? null, setItem: (k, v) => { kept[k] = String(v); }, removeItem: (k) => { delete kept[k]; } };
	const win = { innerWidth: width, innerHeight: 1392, setInterval() {}, addEventListener() {} };
	return { s: new S({ doc, win, store }), kept, style, win };
}

test('the ratio is remembered per window size class, across page loads; the setting too', () => {
	const a = instance(2560);
	a.s.keep(1.3);
	assert.deepEqual(a.kept, { [S.KEY('wide')]: '1.3' });
	assert.equal(instance(2000, a.kept).s.want(), 1.3, 'the next page load, in a window of the same class');
	assert.equal(instance(1500, a.kept).s.want(), 1, 'another class has its own');
	a.s.keep(1);
	assert.deepEqual(a.kept, {}, 'a double click forgets it');
	a.s.setOn(false);
	assert.equal(a.kept[S.KEY_ON], 'off');
	assert.equal(instance(2560, a.kept).s.on, false);
	// from the page's load the stylesheet is in place at the remembered ratio (clamped by the window until a room is measured)
	const b = instance(2560, { [S.KEY('wide')]: '1.3' });
	b.s.start();
	assert.equal(b.s.scale, 1.3);
	assert.match(b.style.textContent, /zoom: 1\.3/);
	const off = instance(2560, { [S.KEY('wide')]: '1.3', [S.KEY_ON]: 'off' });
	off.s.start();
	assert.equal(off.s.scale, 1);
	assert.equal(off.style.textContent, '');
});
