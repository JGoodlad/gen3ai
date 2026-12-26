// The one file that presses a control of the Showdown client (`extension/press.js`), on a stand-in for the page built
// from both public clients' own popup markup. What must hold: a script's click does nothing; a double click presses
// once; nothing is pressed unless the mark was stored; the battle the mark is saved for is the one the popup is about,
// or nothing is added at all; a popup that is not exactly the client's forfeit popup gets nothing.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

// ---- a small page: elements with attributes, children, and the few selectors the file asks for
class El {
	constructor(tag, attrs = {}, ...kids) {
		Object.assign(this, { tag, attrs: { ...attrs }, kids: [], parent: null, style: {}, listeners: {}, disabled: 'disabled' in attrs, clicks: 0, text: '' });
		for (const k of kids) (typeof k === 'string' ? (this.text += k) : this.append(k));
	}
	get isConnected() { return this.tag === 'html' || !!this.parent?.isConnected; }
	get parentElement() { return this.parent; }
	get className() { return this.attrs.class || ''; }
	set className(v) { this.attrs.class = v; }
	get textContent() { return this.text + this.kids.map((k) => k.textContent).join(''); }
	set textContent(v) { this.kids = []; this.text = String(v); }
	get nextSibling() { const at = this.parent.kids.indexOf(this); return this.parent.kids[at + 1] || null; }
	setAttribute(k, v) { this.attrs[k] = String(v); }
	getAttribute(k) { return this.attrs[k] ?? null; }
	append(...kids) { for (const k of kids) { k.parent = this; this.kids.push(k); } }
	insertBefore(k, ref) { k.parent = this; this.kids.splice(ref ? this.kids.indexOf(ref) : this.kids.length, 0, k); }
	remove() { this.parent.kids.splice(this.parent.kids.indexOf(this), 1); this.parent = null; }
	addEventListener(type, f) { (this.listeners[type] ??= []).push(f); }
	matches(sel) {
		const m = /^([a-z]+)?(?:\.([\w-]+))?(?:\[([\w-]+)(?:="?([^"\]]*)"?)?\])?$/.exec(sel);
		if (!m) throw new Error(`a selector this stand-in does not know: ${sel}`);
		const [, tag, cls, attr, value] = m;
		return (!tag || this.tag === tag) && (!cls || this.className.split(' ').includes(cls)) && (!attr || (attr in this.attrs && (value === undefined || this.attrs[attr] === value)));
	}
	closest(sel) { return this.matches(sel) ? this : this.parent?.closest(sel) ?? null; }
	querySelectorAll(sel) { return this.kids.flatMap((k) => [...(k.matches(sel) ? [k] : []), ...k.querySelectorAll(sel)]); }
	querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
	/** A click: the element's own listeners, then the page's capture listeners are assumed to have run before (`page.click`). */
	click() { this.clicks++; for (const f of this.listeners.click || []) f({ isTrusted: false, target: this }); }
}
const e = (tag, attrs, ...kids) => new El(tag, attrs, ...kids);

/** The older client's forfeit popup, as its `ForfeitPopup` writes it (`js/client.js`). */
const older = ({ rated = true } = {}) => e('div', { class: 'ps-popup' }, e('form', {},
	e('p', {}, 'Forfeiting makes you lose the battle. Are you sure?'),
	e('p', {}, e('label', { class: 'checkbox' }, e('input', { type: 'checkbox', name: 'closeroom', checked: '' }), ' Close after forfeiting')),
	e('p', {}, e('button', { type: 'submit', class: 'button' }, e('strong', {}, 'Forfeit')), ' ', ...(rated ? [] : [e('button', { type: 'button', name: 'replacePlayer', class: 'button' }, 'Replace player')]),
		e('button', { type: 'button', name: 'close', class: 'button autofocus' }, 'Cancel'))));
/** The newer client's, as its `BattleForfeitPanel` draws it (`src/panel-popups.tsx`). */
const newer = () => e('div', { class: 'ps-popup', id: 'room-forfeitbattle' }, e('div', { class: 'pad' },
	e('p', {}, 'Forfeiting makes you lose the battle. Are you sure?'),
	e('p', {}, e('button', { 'data-cmd': '/closeand /inopener /closeand /forfeit', class: 'button' }, e('strong', {}, 'Forfeit and close')), ' ',
		e('button', { 'data-cmd': '/closeand /inopener /forfeit', class: 'button' }, 'Forfeit'), ' ', e('button', { type: 'button', 'data-cmd': '/close', class: 'button' }, 'Cancel'))));

function page({ rooms = ['battle-gen3ou-1'], store = async () => true } = {}) {
	const html = e('html', {});
	const body = e('body', {});
	html.append(body);
	const capture = [];
	let clock = 1000;
	const doc = { documentElement: html, createElement: (t) => e(t, {}), querySelectorAll: (s) => html.querySelectorAll(s), addEventListener: (type, f, cap) => cap && type === 'click' && capture.push(f) };
	const w = { document: doc, MutationObserver: class { observe() {} }, WeakMap, WeakSet, Date, console };
	w.globalThis = w;
	vm.runInNewContext(fs.readFileSync(new URL('../extension/press.js', import.meta.url), 'utf8'), w);
	const stored = [];
	const mine = [...rooms];
	const opt = new w.Gen3Press.ForfeitOption({ rooms: () => mine, store: async (r) => (stored.push(r), store(r)), doc, now: () => clock });
	opt.start();
	/** The person's own click on an element (trusted), or a script's (not): the page's capture listeners first, as a browser runs them. */
	const click = async (el, trusted = true) => {
		const ev = { isTrusted: trusted, target: el };
		for (const f of capture) f(ev);
		for (const f of el.listeners.click || []) f(ev);
		await new Promise((r) => setTimeout(r, 5));
	};
	return { body, opt, P: w.Gen3Press, stored, mine, click, tick: (ms) => (clock += ms), ours: (pop) => pop.querySelector('[data-gen3ai=leave]') };
}
const own = (pop) => pop.querySelectorAll('button').filter((b) => !b.closest('[data-gen3ai]'));

test('both clients\' forfeit popups get exactly one more button, below their own row, and their own buttons are as they were', async () => {
	for (const [name, make, which] of [['older', older, (p) => p.querySelector('button[type=submit]')], ['newer', newer, (p) => p.querySelector('button[data-cmd="/closeand /inopener /forfeit"]')]]) {
		const pg = page();
		const pop = make();
		const before = own(pop).map((b) => [b.textContent, { ...b.attrs }]);
		pg.body.append(pop);
		pg.opt.scan();
		pg.opt.scan();                                    // (the page changes again and again: still one)
		const row = pg.ours(pop);
		assert.ok(row, name);
		assert.equal(pop.querySelectorAll('[data-gen3ai=leave]').length, 1);
		assert.equal(pg.P.forfeitPopup(pop).client, name);
		const button = row.querySelector('button');
		assert.equal(button.textContent, 'Forfeit, mark inconclusive');
		assert.equal(button.getAttribute('type'), 'button', 'never a submit button of the client\'s form');
		assert.equal(button.getAttribute('name'), null, 'the older client runs a popup button by its name: ours has none');
		assert.equal(button.getAttribute('data-cmd'), null, 'the newer client runs a button by its command: ours has none');
		assert.notEqual(row.parent, which(pop).parent, 'not in the client\'s own row of buttons');
		assert.deepEqual(own(pop).map((b) => [b.textContent, { ...b.attrs }]), before, 'the client\'s own buttons are untouched');
		// the person's click: the mark is stored for this battle, THEN the popup's own Forfeit is pressed, once
		await pg.click(button);
		assert.deepEqual(pg.stored, ['battle-gen3ou-1']);
		assert.equal(which(pop).clicks, 1, name);
		assert.deepEqual(own(pop).filter((b) => b !== which(pop)).map((b) => b.clicks), own(pop).filter((b) => b !== which(pop)).map(() => 0), 'and no other button of the client\'s');
	}
});

test('a script\'s click does nothing; a double click presses once; a second click while the first is dealt with is ignored', async () => {
	let release;
	const pg = page({ store: () => new Promise((r) => (release = r)) });
	const pop = older();
	pg.body.append(pop);
	pg.opt.scan();
	const button = pg.ours(pop).querySelector('button');
	const forfeit = pop.querySelector('button[type=submit]');
	await pg.click(button, false);                     // a script
	button.click();                                    // a script calling click() itself
	assert.deepEqual([pg.stored.length, forfeit.clicks], [0, 0], 'nothing stored, nothing pressed');
	await pg.click(button);                            // the person, twice in a row, before the mark is stored
	await pg.click(button);
	assert.equal(pg.stored.length, 1, 'one mark');
	assert.equal(forfeit.clicks, 0, 'nothing is pressed before the mark is stored');
	release(true);
	await new Promise((r) => setTimeout(r, 5));
	await pg.click(button);
	assert.equal(forfeit.clicks, 1, 'pressed once');
	assert.equal(pg.stored.length, 1);
	// the press itself: only on the person's own event, and never a second time
	assert.equal(pg.P.press(forfeit, { isTrusted: true }), false, 'already pressed');
	const other = older().querySelector('button[type=submit]');
	assert.equal(pg.P.press(other, { isTrusted: true }), false, 'a button that is not on the page');
	assert.equal(pg.P.press(forfeit, { isTrusted: false }), false);
	assert.equal(pg.P.press(forfeit, null), false);
});

test('when the mark cannot be stored nothing is pressed, the popup says so, and Showdown\'s own button still works', async () => {
	for (const store of [async () => false, async () => { throw new Error('the store failed'); }, async () => 'yes']) {
		const pg = page({ store });
		const pop = newer();
		pg.body.append(pop);
		pg.opt.scan();
		const row = pg.ours(pop);
		await pg.click(row.querySelector('button'));
		assert.equal(own(pop).reduce((n, b) => n + b.clicks, 0), 0, 'nothing pressed');
		assert.match(row.querySelector('small').textContent, /could not be saved, so nothing was pressed/);
		assert.equal(row.querySelector('button').disabled, false, 'it can be tried again');
	}
});

test('which battle: the only one being played, or the one whose own tab was just closed by hand; otherwise nothing is added', async () => {
	// two battles being played, and no telling which the popup is about: nothing
	let pg = page({ rooms: ['battle-gen3ou-1', 'battle-gen3ou-2'] });
	let pop = older();
	pg.body.append(pop);
	pg.opt.scan();
	assert.equal(pg.ours(pop), null);
	// the person closed the tab of battle 2 (the client's own close button carries the room): the popup that follows is about it
	pg = page({ rooms: ['battle-gen3ou-1', 'battle-gen3ou-2'] });
	const tab = e('button', { class: 'closebutton', name: 'closeRoom', value: 'battle-gen3ou-2' }, e('i', { class: 'fa' }));
	pg.body.append(tab);
	await pg.click(tab.kids[0]);                       // (the click lands on the icon inside the button)
	pop = older();
	pg.body.append(pop);
	pg.opt.scan();
	await pg.click(pg.ours(pop).querySelector('button'));
	assert.deepEqual(pg.stored, ['battle-gen3ou-2'], 'the mark is saved for the battle that is forfeited, never the other one');
	assert.equal(pop.querySelector('button[type=submit]').clicks, 1);
	// a script's click on a close button tells nothing; nor one for a room that is no battle of ours; nor an old one
	for (const [value, trusted, wait] of [['battle-gen3ou-2', false, 0], ['battle-gen3ou-9', true, 0], ['lobby', true, 0], ['battle-gen3ou-2', true, 5000]]) {
		pg = page({ rooms: ['battle-gen3ou-1', 'battle-gen3ou-2'] });
		const t = e('button', { name: 'closeRoom', value });
		pg.body.append(t);
		await pg.click(t, trusted);
		pg.tick(wait);
		pop = older();
		pg.body.append(pop);
		pg.opt.scan();
		assert.equal(pg.ours(pop), null, `${value} ${trusted} ${wait}`);
	}
	// no battle being played here (a battle that is only watched, or one that is over): nothing
	pg = page({ rooms: [] });
	pop = newer();
	pg.body.append(pop);
	pg.opt.scan();
	assert.equal(pg.ours(pop), null);
	// the battle ended between the popup opening and the click: nothing is stored, nothing pressed
	pg = page();
	pop = older();
	pg.body.append(pop);
	pg.opt.scan();
	pg.mine.length = 0;
	await pg.click(pg.ours(pop).querySelector('button'));
	assert.deepEqual([pg.stored.length, pop.querySelector('button[type=submit]').clicks], [0, 0]);
	assert.match(pg.ours(pop).querySelector('small').textContent, /not a battle you are playing now/);
});

test('a popup that is not exactly the client\'s forfeit popup gets nothing', () => {
	const cases = {
		'another text': () => { const p = older(); p.kids[0].kids[0].text = 'Forfeiting makes you lose the game. Are you sure?'; return p; },
		'leaving a room': () => e('div', { class: 'ps-popup' }, e('form', {}, e('p', {}, 'Are you sure you want to exit this room?'), e('p', {}, e('button', { type: 'submit', name: 'leaveRoom', class: 'button' }, 'Close room'), e('button', { name: 'close' }, 'Cancel')))),
		'two submit buttons': () => { const p = older(); p.kids[0].kids[2].append(e('button', { type: 'submit' }, 'Forfeit')); return p; },
		'the submit button says something else': () => { const p = older(); p.querySelector('button[type=submit]').kids[0].text = 'Close ticket'; return p; },
		'no "Close after forfeiting"': () => { const p = older(); p.kids[0].kids[1].remove(); return p; },
		'no Cancel': () => { const p = older(); p.querySelector('button[name=close]').remove(); return p; },
		'the newer one with only one of its two buttons': () => { const p = newer(); p.querySelector('button[data-cmd="/closeand /inopener /closeand /forfeit"]').remove(); return p; },
		'the newer one with another command on its button': () => { const p = newer(); p.querySelector('button[data-cmd="/closeand /inopener /forfeit"]').attrs['data-cmd'] = '/forfeit'; return p; },
		'a confirmation with the same words and an OK button': () => e('div', { class: 'ps-popup' }, e('p', {}, 'Forfeiting makes you lose the battle. Are you sure?'), e('p', {}, e('button', { class: 'button' }, 'Forfeit'), e('button', { 'data-cmd': '/close' }, 'Cancel'))),
		'the popup\'s own Forfeit is disabled': () => { const p = older(); p.querySelector('button[type=submit]').disabled = true; return p; },
	};
	for (const [what, make] of Object.entries(cases)) {
		const pg = page();
		const pop = make();
		pg.body.append(pop);
		pg.opt.scan();
		assert.equal(pg.P.forfeitPopup(pop), null, what);
		assert.equal(pg.ours(pop), null, what);
	}
	// a popup that is not on the page at all
	assert.equal(page().P.forfeitPopup(older()), null);
});

test('the popup changed between the click and the mark being stored: the mark is saved, nothing is pressed, and it says so', async () => {
	let release;
	const pg = page({ store: () => new Promise((r) => (release = r)) });
	const pop = older();
	pg.body.append(pop);
	pg.opt.scan();
	const row = pg.ours(pop);
	await pg.click(row.querySelector('button'));
	pop.querySelector('button[type=submit]').kids[0].text = 'Close ticket';       // (the client redrew it as something else)
	release(true);
	await new Promise((r) => setTimeout(r, 5));
	assert.equal(own(pop).reduce((n, b) => n + b.clicks, 0), 0);
	assert.match(row.querySelector('small').textContent, /the mark is saved, but this popup changed/);
});

// ---- THE MARKS under the client's own move and switch buttons ("sure", "unsure", "testing"; `buttons.js` draws them).
// One click on a mark presses the client's own button above it, once, and has the mark saved. What must hold: a
// script's click does nothing; a double click presses once; a click as the turn changes presses nothing for the new
// turn; and nothing is saved unless the button was pressed.
function marks({ current } = {}) {
	const w = { document: { documentElement: e('html', {}) }, MutationObserver: class { observe() {} }, WeakMap, WeakSet, Date, console };
	w.globalThis = w;
	vm.runInNewContext(fs.readFileSync(new URL('../extension/press.js', import.meta.url), 'utf8'), w);
	const html = e('html', {});
	const button = e('button', { name: 'chooseMove', value: '2' }, 'Surf');
	html.append(button);
	const out = { button, saved: [], said: [], asked: [], clock: 1000, open: 4 };
	// the buttons' own answer: the button for that slot, only while that request is the open one
	out.marks = new w.Gen3Press.ChoiceMarks({
		current: current || ((room, rqid, kind, slot, under) => (out.asked.push([room, rqid, kind, slot, under]), rqid === out.open ? out.button : null)),
		save: (m) => out.saved.push(m), say: (room, words) => out.said.push([room, words]), now: () => out.clock });
	return out;
}
const MARK = { room: 'battle-gen3ou-1', id: 'battle-gen3ou-1#3', rqid: 4, kind: 'move', slot: 2, token: 'move surf', mark: 'unsure', under: { left: 163, top: 469 } };
const trusted = { isTrusted: true };

test('a mark presses the client\'s own button for its slot of the open request, once, and then has the mark saved', () => {
	const m = marks();
	assert.equal(m.marks.click(trusted, MARK), 'pressed');
	assert.equal(m.button.clicks, 1);
	assert.deepEqual(m.asked, [['battle-gen3ou-1', 4, 'move', 2, MARK.under]]);
	// (made in the page's own realm: compared by content)
	assert.deepEqual(JSON.parse(JSON.stringify(m.saved)), [{ room: 'battle-gen3ou-1', id: 'battle-gen3ou-1#3', rqid: 4, token: 'move surf', mark: 'unsure' }]);
});

test('a script\'s click on a mark does nothing', () => {
	const m = marks();
	for (const ev of [{ isTrusted: false }, {}, null, undefined, { isTrusted: 'true' }]) assert.equal(m.marks.click(ev, MARK), 'not the person');
	assert.equal(m.button.clicks, 0);
	assert.deepEqual(m.saved, []);
	assert.deepEqual(m.asked, [], 'not even looked up');
});

test('a double click on a mark plays once, and so does a click on another mark of the same request right after', () => {
	const m = marks();
	assert.equal(m.marks.click(trusted, MARK), 'pressed');
	m.clock += 150;
	assert.equal(m.marks.click(trusted, MARK), 'twice');
	assert.equal(m.marks.click(trusted, { ...MARK, slot: 3, token: 'move toxic', mark: 'sure' }), 'twice');
	assert.equal(m.button.clicks, 1);
	assert.equal(m.saved.length, 1);
	// later (the server refused the choice, or it was taken back) the client has drawn its buttons anew: a mark works again
	m.clock += 2000;
	m.button = e('button', { name: 'chooseMove', value: '2' }, 'Surf');
	e('html', {}).append(m.button);
	assert.equal(m.marks.click(trusted, { ...MARK, mark: 'sure' }), 'pressed');
	assert.equal(m.button.clicks, 1);
	assert.deepEqual(m.saved.map((x) => x.mark), ['unsure', 'sure']);
});

test('a click as the turn changes plays nothing for the new turn, saves nothing, and says so', () => {
	const m = marks();
	m.open = 6;                                         // the page has a new request open; the mark was drawn for request 4
	assert.equal(m.marks.click(trusted, MARK), 'not this request');
	assert.equal(m.button.clicks, 0);
	assert.deepEqual(m.saved, []);
	assert.deepEqual(m.said, [['battle-gen3ou-1', 'gen3ai: the turn or the buttons changed, so nothing was played.']]);
});

test('a button that is gone, disabled or already pressed is not pressed, and then nothing is saved', () => {
	for (const spoil of [(b) => b.remove(), (b) => { b.disabled = true; }]) {
		const m = marks();
		spoil(m.button);
		assert.equal(m.marks.click(trusted, MARK), 'not pressed');
		assert.equal(m.button.clicks, 0);
		assert.deepEqual(m.saved, []);
	}
});

test('what is not one of the three marks, names no action or no request is not a mark', () => {
	const m = marks();
	for (const bad of [{ ...MARK, mark: 'certain' }, { ...MARK, token: null }, { ...MARK, rqid: null }, { ...MARK, rqid: '4' }, null]) assert.equal(m.marks.click(trusted, bad), 'not a mark');
	assert.equal(m.button.clicks, 0);
	assert.deepEqual(m.saved, []);
});
