// The words of the panel on Showdown's home screen: the checks' plain data (`checks.js`, made in the core) and the
// clock in, ONE line and its items out. Nothing here asks anything or reads the page. Two rules shape it:
//   - only a check that passed, and is no older than `STALE_MS`, is ever green; every green says how old it is;
//   - "Ready" needs everything advice depends on (this page's add-on, the box or the model in this browser, no halt).
//     A problem with saving alone is amber: advice works, and the games wait in this browser. So is a page whose host is
//     not one of Showdown's own: its games are not saved (a Showdown that moved a host is seen at once). The demo's page
//     alone is green there ("Ready. Demo games are not saved."): it is known for what it is. Test games
//     ("save other games too") are counted apart and said in grey: they never turn "Ready" amber or red.
// It also holds the one rule for when a finished game may be offered the mark "inconclusive" (`offers`): the battle
// panel after a game and the home panel's last game both ask here. Loaded as a plain script on the pages, and
// imported by the core.
(() => {
	const STALE_MS = 150 * 1000;          // a check older than this is never shown green
	const SILENT_MS = 10 * 1000;          // asked, and no answer for this long: the add-on does not answer
	const RECENT_MS = 10 * 60 * 1000;     // how long a finished game stays under the one line before it moves into the details

	/** "20 s ago", in steps coarse enough that the panel is not redrawn every second. */
	const ago = (ms) => {
		const s = Math.max(0, Math.round(ms / 1000));
		if (s < 10) return 'just now';
		if (s < 60) return `${Math.floor(s / 10) * 10} s ago`;
		if (s < 3600) return `${Math.floor(s / 60)} min ago`;
		if (s < 48 * 3600) return `${Math.floor(s / 3600)} h ago`;
		return `${Math.floor(s / 86400)} days ago`;
	};
	const turns = (n) => `${n} saved turn${n === 1 ? '' : 's'}`;
	const testTurns = (n) => `${n} test turn${n === 1 ? '' : 's'}`;
	/** What becomes of test games, after a colon: where they go, or what waits and why. */
	const tests = (o) => {
		if (o.full) return `test games fill their room in this browser (${testTurns(o.pieces)} wait there), so no more are saved until the box takes them`;
		if (o.pieces) return `${testTurns(o.pieces)} wait in this browser: ${o.waits || (o.state === 'ok' ? 'the box has not taken them yet' : `the box does not take test games yet${o.why ? ` (${o.why})` : ''}`)}`;
		if (o.state === 'ok') return 'the box takes them, into its folder for test games';
		return `the box does not take test games yet${o.why ? ` (${o.why})` : ''}, so they will wait in this browser`;
	};

	/**
	 * Whether a finished game may be OFFERED the mark "inconclusive", and why: only a game that ended by the owner's own
	 * forfeit, or by their timer or disconnect. -> 'forfeit' | 'inactivity' | null. No offer after a win however it came,
	 * after a loss played to the end, after a tie, or when how it ended or by whom is not known.
	 */
	const offers = (end) => (end && end.by === 'us' && (end.how === 'forfeit' || end.how === 'inactivity') ? end.how : null);

	/** A finished game in a few words: "lost, you forfeited". `end`: {result, how, by} as the saved game's `end` event has them. */
	const ended = (end) => {
		const result = { win: 'won', loss: 'lost', tie: 'tie' }[end?.result];
		if (!result) return 'ended';
		const how = end.how === 'forfeit' ? (end.by === 'us' ? 'you forfeited' : end.by === 'them' ? 'they forfeited' : 'by a forfeit')
			: end.how === 'inactivity' ? (end.by === 'us' ? 'on your timer or a disconnect' : end.by === 'them' ? 'on their timer or a disconnect' : 'on the timer')
				: end.how === 'normal' ? 'played to the end' : null;
		return how ? `${result}, ${how}` : result;
	};

	/** The last game saved: what to say of it, and which mark can be set or removed. */
	const lastGame = (l, now) => {
		if (!l || !l.end) return null;
		const offer = offers(l.end);
		const saved = l.stuck ? { tone: 'warn', text: `Saved in this browser, not on the box: ${l.stuck}` }
			: l.waiting > 0 ? { tone: 'warn', text: `Not all of it is on the box yet: ${l.waiting} piece${l.waiting === 1 ? ' waits' : 's wait'} in this browser` }
				: { tone: 'ok', text: 'Saved on the box' };
		return { game: l.game, text: `Last game: ${ended(l.end)}`, age: ago(now - l.endedAt), recent: now - l.endedAt <= RECENT_MS, saved,
			marked: l.mark === true, offer: l.mark === true ? null : offer, canMark: !!l.canMark, why: offer === 'forfeit' ? 'You forfeited it.' : offer === 'inactivity' ? 'You lost it on the timer.' : null };
	};

	/**
	 * data  what the core answered (`checks.js` `runChecks`), or null when it has not answered yet
	 * now   milliseconds
	 * page  what the page knows by itself: {version: the add-on this page was loaded with, gone: the add-on was updated
	 *       or removed under this page (it cannot reach the core any more), asked: when it last asked, or null}
	 * -> {tone: 'ok' | 'warn' | 'bad' | 'wait', line, short (for the shrunk bar), age, items: [{key, tone, text, age}], last}
	 *    An item's tone: 'ok' (a tick), 'bad', 'warn', 'off' (switched off: not a fault), 'old' (it passed, too long ago to say so).
	 */
	function line(data, now, page = {}) {
		if (page.gone) {
			return { tone: 'bad', line: 'The add-on was updated: reload this page.', short: 'Reload this page', age: null, last: null,
				items: [{ key: 'page', tone: 'bad', text: `This page was loaded with add-on ${page.version ?? '?'}, which has since been updated or removed: reload this page`, age: null }] };
		}
		const silent = page.asked !== null && page.asked !== undefined && now - page.asked > SILENT_MS && (!data || data.at < page.asked);
		if (!data) {
			return silent ? { tone: 'bad', line: 'The add-on does not answer: reload this page.', short: 'Reload this page', age: null, items: [], last: null }
				: { tone: 'wait', line: 'Checking…', short: 'Checking…', age: null, items: [], last: null };
		}
		const items = [];
		const bad = [];
		const warn = [];
		const at = (t) => ago(now - t);
		const put = (key, tone, text, when, top = null) => {
			items.push({ key, tone, text, age: when === null || when === undefined ? null : at(when) });
			if (tone === 'bad') bad.push(top || `${text}.`);
			if (tone === 'warn') warn.push(top || `${text}.`);
		};
		// 1. this page and the add-on
		if (page.version && data.version !== page.version) put('page', 'bad', `Add-on ${data.version} is installed, but this page was loaded with ${page.version}: reload this page`, null, 'The add-on was updated: reload this page.');
		else put('page', 'ok', `Add-on ${data.version}, and this page was loaded with it`, data.at);
		// 2. the box, or the model in this browser
		const b = data.box;
		const m = data.model;
		if (data.mode === 'browser') {
			if (!m) put('box', 'bad', 'No model is known yet: connect to the box once in the add-on\'s settings', null);
			else if (m.stored) put('box', 'ok', `The network runs in this browser, and ${m.name} is stored here`, data.at);
			else if (m.fetching) put('box', 'bad', `${m.name} is being downloaded into this browser`, null);
			else put('box', 'bad', `${m.name} is not stored in this browser: download it in the add-on's settings`, null);
		} else if (b.state === 'ok') put('box', 'ok', `The box at ${b.url} answers and accepts the token`, b.at);
		else if (b.state === 'unset') put('box', 'bad', 'No box address or token yet: open the add-on\'s settings', null);
		else if (b.state === 'down') put('box', 'bad', `The box at ${b.url} does not answer: check that it is on and its service is running`, null);
		else if (b.state === 'token') put('box', 'bad', `The box at ${b.url} refused the token: copy the token again into the add-on's settings`, null);
		else put('box', 'bad', `The box at ${b.url} answered with an error: ${b.why}`, null);
		// 3. which model gives the advice
		const where = data.mode === 'browser' ? 'in this browser' : 'on the box';
		if (m) put('model', (data.mode === 'browser' ? m.stored : b.state === 'ok') ? 'ok' : 'off', `Advice comes from ${m.name}${m.best ? ' (best available)' : ''}, ${where}`, data.at);
		else if (data.mode !== 'browser' && b.state === 'ok') put('model', 'bad', 'The chosen model is not in the box\'s catalogue: choose one in the add-on\'s settings', null);
		else put('model', 'off', 'Which model gives the advice is not known yet', null);
		// 4. saving
		const s = data.save;
		const n = s.pieces;
		const here = n ? `${turns(n)} wait${n === 1 ? 's' : ''} in this browser` : 'games will wait in this browser';
		if (s.state === 'off') put('save', 'off', 'Saving your games is switched off in the add-on\'s settings', null);
		else if (s.state === 'unset') put('save', 'off', 'Saving your games is not active: no box address is set', null);
		else if (s.failed) put('save', 'warn', `This browser's store failed, so games are not being saved: ${s.failed}`, null, `Advice works; games are not being saved: this browser's store failed (${s.failed}).`);
		else if (s.state === 'down') put('save', 'warn', `Saving does not answer (${s.tried.join(', ')}): ${here}`, null, `Advice works; saving does not answer: ${here}.`);
		else if (s.state === 'token') put('save', 'warn', `The box refused the token for saving (${s.base}): ${here}`, null, `Advice works; the box refused the token for saving: ${here}.`);
		else if (s.state === 'error') put('save', 'warn', `Saving answered with an error (${s.base}: ${s.why}): ${here}`, null, `Advice works; saving answered with an error: ${here}.`);
		else if (s.paused) put('save', 'warn', `Saving is paused: ${turns(n)} wait in this browser, which is the most it holds`, null, `Advice works; saving is paused: ${turns(n)} wait in this browser, which is the most it holds.`);
		else if (n > 0) {
			const why = s.stuck ? `the box will not take ${s.stuck} game${s.stuck === 1 ? '' : 's'} (it holds a different copy): delete them in the add-on's settings` : s.waits || 'the box has not taken them yet';
			put('save', 'warn', `The box accepts games (${s.base}), but ${here}: ${why}`, null, `Advice works; games wait in this browser (${turns(n)}): ${why}.`);
		} else put('save', 'ok', `Saving: the box accepts games (${s.base}), and nothing waits in this browser`, s.at);
		// 4b. this page: only a game on Showdown is saved as yours; test games are said in grey, apart
		const pg = data.page;
		let demo = false;
		const o = data.other || { on: false, pieces: 0 };
		const saving = s.state !== 'off' && s.state !== 'unset';
		if (pg && !pg.showdown && saving) {
			const not = `${pg.host || 'its address'} is not one of Showdown's own`;
			// (the demo's page is known for what it is, and that its games are not saved is the rule there, not a fault:
			// said calmly, and "Ready" stays green. Any other host that is not Showdown's stays amber.)
			if (!o.on && pg.demo) {
				put('where', 'off', 'Demo games are not saved', null);
				demo = true;
			} else if (!o.on) put('where', 'warn', `Games on this page are not saved: ${not}`, null, `Advice works; games on this page are not saved: ${not}.`);
			else put('where', 'off', `Games on this page are saved as test games, apart from yours (${not}): ${tests(o)}`, null);
		} else if (saving && o.on && o.pieces) put('other', 'off', `Test games are saved apart from yours: ${tests(o)}`, null);
		// 5. the halt
		const h = data.halt;
		if (h) {
			const about = [h.battle, h.time].filter(Boolean).join(', ');
			put('halt', 'bad', `Advice is stopped: ${h.reason}${about ? ` (${about})` : ''}. It comes back when that is fixed${data.mode === 'browser' ? ' and the add-on updated' : ' on the box'}`, null,
				`Advice is stopped: ${h.reason}. It comes back when that is fixed${data.mode === 'browser' ? ' and the add-on updated' : ' on the box'}.`);
		} else put('halt', 'ok', 'Advice is not stopped', data.at);

		const last = lastGame(data.last, now);
		// an old check says nothing green, whatever it said when it was made
		if (now - data.at > STALE_MS) {
			for (const it of items) if (it.tone === 'ok') it.tone = 'old';
			return silent ? { tone: 'bad', line: 'The add-on does not answer: reload this page.', short: 'Reload this page', age: at(data.at), items, last }
				: { tone: 'wait', line: 'Checking…', short: 'Checking…', age: at(data.at), items, last };
		}
		if (bad.length) return { tone: 'bad', line: bad[0], short: 'Not ready', age: at(data.at), items, last };
		if (warn.length) return { tone: 'warn', line: warn[0], short: 'Advice works', age: at(data.at), items, last };
		return { tone: 'ok', line: demo ? 'Ready. Demo games are not saved.' : 'Ready', short: 'Ready', age: at(data.at), items, last };
	}

	globalThis.Gen3Health = { STALE_MS, SILENT_MS, RECENT_MS, ago, offers, ended, line };
})();
