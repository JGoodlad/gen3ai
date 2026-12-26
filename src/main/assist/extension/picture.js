// THE ONE PLACE in this add-on that moves Showdown's own battle picture, and only that of a FINISHED battle.
//
// After a game the panel can step back through the choices (the look-back). So that the picture on the left shows the
// same moment, this file, in the page's own world, puts a finished battle's picture at the START of a turn, before
// that turn's moves, with the very functions the client's own replay buttons call: pause, go to the turn. It then
// reads back where the picture is and says so; the panel never claims a turn the picture does not show.
//
// What it may do is all of this file:
//   - "where is the picture of this room"  (read only)
//   - "pause it and go to the start of turn N"
//   - "tell me when the picture moves"     (the person used Showdown's own controls: the panel follows)
// What it never does: touch a battle that is running (the battle's own lines must hold its result, and the client
// itself must say that nothing is asked of the player any more: the newer client holds no request, the older client's
// room says the battle ended; all looked at again before every step); send or receive anything; press, click or create
// anything; reach a moment inside a turn (that would mean driving the client's inner steps by hand). A room it does not know, or a client whose battle is not shaped as the two public
// clients' are, gets "not available here" and nothing else.
(() => {
	const TAG = 'gen3ai-picture';
	const ROOM = /^battle-[a-z0-9-]+$/;
	const WAIT_MS = 6000;             // a seek through a very long game is done within this, or it is reported as not done
	const EVERY_MS = 20;

	/** The battle room of one of the two public clients, or null: {client, room, battle}. */
	function find(page, id) {
		if (typeof id !== 'string' || !ROOM.test(id)) return null;
		const older = page.app?.rooms?.[id];
		const newer = page.PS?.rooms?.[id];
		const room = older || newer;
		const battle = room?.battle;
		if (!battle || !Array.isArray(battle.stepQueue) || typeof battle.seekTurn !== 'function' || typeof battle.pause !== 'function') return null;
		return { client: older ? 'older' : 'newer', room, battle };
	}

	/**
	 * Why this battle may not be moved, or null when it is finished: its own lines hold the result, and the client
	 * itself says that nothing is asked of the player any more. The two clients say that differently, each in its own
	 * code. The NEWER one takes its request away when the result comes (`|win|` and `|tie|` are a null request to it:
	 * `panel-battle.tsx`), so a request it still holds is open. The OLDER one never takes it away: its room keeps the
	 * last request of a game for good (until its own "First turn" is pressed), so that object says nothing; what says
	 * the battle ended is the room's own flag, set by that same result line and by nothing else (`client-battle.js`).
	 */
	function notFinished(r) {
		if (!r) return 'not available here';
		const over = r.battle.stepQueue.some((ln) => typeof ln === 'string' && (ln.startsWith('|win|') || ln === '|tie' || ln.startsWith('|tie|')));
		if (!over) return 'the battle is not over';
		if (r.client === 'older') return r.room.battleEnded === true ? null : 'the client does not say this battle ended';
		return r.room.request ? 'the battle still asks for a choice' : null;
	}

	/** The last turn the battle's lines hold. */
	const lastTurn = (battle) => battle.stepQueue.reduce((n, ln) => {
		const m = typeof ln === 'string' && /^\|turn\|(\d+)$/.exec(ln);
		return m ? Math.max(n, Number(m[1])) : n;
	}, 0);

	/** Where the picture of a room is now (read only): {ok, turn, paused, atEnd, moving, last} or {ok: false, why}. */
	function where(page, id) {
		const r = find(page, id);
		const why = notFinished(r);
		if (why) return { ok: false, why };
		const b = r.battle;
		const line = b.stepQueue[b.currentStep - 1];
		return { ok: true, turn: Number.isInteger(b.turn) ? b.turn : null, atStart: typeof line === 'string' && line === `|turn|${b.turn}`, paused: b.paused === true, atEnd: b.atQueueEnd === true,
			moving: b.seeking !== null && b.seeking !== undefined, last: lastTurn(b) };
	}

	/**
	 * Pause the finished battle of a room and put its picture at the start of turn `turn`. Resolves with what the
	 * picture then shows: {ok: true, turn, paused} only when it is paused at exactly that turn's first line.
	 */
	async function goTo(page, id, turn, sleep = (ms) => new Promise((done) => setTimeout(done, ms))) {
		let r = find(page, id);
		let why = notFinished(r);
		if (why) return { ok: false, why };
		if (!Number.isInteger(turn) || turn < 1 || turn > lastTurn(r.battle)) return { ok: false, why: 'no such turn in this battle' };
		// paused FIRST (unpaused, the client plays on from the turn at once). The older client's own Pause button also sets
		// the room's flag that keeps it paused when the room is hidden and shown again: its own handler is used.
		if (r.client === 'older') {
			if (typeof r.room.pause !== 'function') return { ok: false, why: 'not available here' };
			r.room.pause();
		} else r.battle.pause();
		const battle = r.battle;
		battle.seekTurn(turn);
		// (a long seek goes on after the call returns: it is done when the battle says it seeks no more)
		for (let waited = 0; battle.seeking !== null && battle.seeking !== undefined; waited += EVERY_MS) {
			if (waited >= WAIT_MS) return { ok: false, why: 'the picture did not reach the turn in time', turn: battle.turn };
			await sleep(EVERY_MS);
			if (find(page, id)?.battle !== battle) return { ok: false, why: 'the battle changed meanwhile' };
		}
		// looked at again: still that battle, still finished, and exactly at that turn's first line, paused
		r = find(page, id);
		why = notFinished(r);
		if (why || r.battle !== battle) return { ok: false, why: why || 'the battle changed meanwhile' };
		const at = battle.stepQueue[battle.currentStep - 1];
		if (at !== `|turn|${turn}` || battle.paused !== true) return { ok: false, why: 'the picture is not at the start of that turn', turn: Number.isInteger(battle.turn) ? battle.turn : null, paused: battle.paused === true };
		return { ok: true, turn, paused: true };
	}

	// ---- the page: one channel to the add-on's own script on this page, taken once
	const page = globalThis;
	let port = null;
	const watched = new Map();        // room -> its observer
	const watch = (id) => {
		if (watched.has(id) || !find(page, id)) return;
		const el = page.document.querySelector(`#room-${id} .battle`);
		if (!el || typeof page.MutationObserver !== 'function') return;
		let due = null;
		const tell = () => {
			due = null;
			port?.postMessage({ t: 'moved', room: id, ...where(page, id) });
		};
		// (the "Turn N" badge is replaced on every move of the picture, in both clients)
		const o = new page.MutationObserver(() => { due ??= page.setTimeout(tell, 120); });
		o.observe(el, { childList: true, subtree: true });
		watched.set(id, o);
	};
	const unwatch = (id) => {
		watched.get(id)?.disconnect();
		watched.delete(id);
	};
	page.addEventListener?.('message', (e) => {
		if (e.source !== page || e.data !== TAG || port || !e.ports?.[0]) return;
		e.stopImmediatePropagation();
		port = e.ports[0];
		port.onmessage = async ({ data }) => {
			const m = data || {};
			if (m.t === 'where') port.postMessage({ t: 'at', n: m.n, room: m.room, ...where(page, m.room) });
			else if (m.t === 'goto') port.postMessage({ t: 'at', n: m.n, room: m.room, ...(await goTo(page, m.room, m.turn)) });
			else if (m.t === 'watch') watch(m.room);
			else if (m.t === 'unwatch') unwatch(m.room);
		};
	});
	// (for the tests only: the same functions on a stand-in for the page; the page itself keeps no handle on them)
	if (page.__gen3aiPictureTest) page.__gen3aiPictureTest({ find, notFinished, where, goTo, lastTurn });
})();
