// "Is everything good?", asked for the panel on Showdown's home screen: REAL checks, made when a page asks, answered as
// plain data. Nothing here knows the page, Chrome or the clock: the core hands over what it needs (`core.js`, the
// `health` message), and `health.js` puts the answer into words. Nothing about a page or a battle is sent anywhere.

/**
 * What is POSTed to the save route to learn whether the box would take a game: a body that cannot be a piece. The
 * box's saver refuses it by its SHAPE before it opens, creates or writes anything (`saved_games.Saver.save`: the checks
 * on `v` and on the piece's fields come first), and a wrong token is refused earlier still, as `token`
 * (`service.make_handler`). `saved_games_test.py` reads this very line and holds both.
 */
export const SAVE_PROBE = { "v": 1, "probe": "gen3ai-health" };
/** What the save route answers to it when it is there and took the token: the piece is not a piece. */
export const SAVE_PROBE_SAYS = ["shape", "version"];

/**
 * Whether the box accepts games, asked of the places a piece is sent to, in the order it is sent (`core.js`
 * `sendPiece`): the first that answers decides. `post(base, path, body)` resolves `{ok: true}` or `{ok: false, code,
 * message}` and never throws.
 * -> {state: 'ok' | 'down' | 'token' | 'error', base, tried, why}
 */
export async function probeSave(bases, post, path = '/v1/save') {
	const tried = [];
	let why = null;
	for (const base of bases) {
		tried.push(base);
		const r = await post(base, path, SAVE_PROBE);
		if (!r.ok && SAVE_PROBE_SAYS.includes(r.code)) return { state: 'ok', base, tried, why: null };
		if (!r.ok && (r.code === 'network' || r.code === 'route')) {       // nobody there, or a service without the route: the next place
			why = r.message || why;
			continue;
		}
		// it answered, and said something else: a wrong token, a refusal of its own, or (never, by the box's code) a yes
		if (!r.ok && r.code === 'token') return { state: 'token', base, tried, why: r.message || null };
		return { state: 'error', base, tried, why: r.ok ? 'it took a body that is not a piece' : r.message || r.code || null };
	}
	return { state: 'down', base: null, tried, why: tried.length ? why : 'the box address is not an address' };
}

/**
 * Every check, once. What it is handed:
 *   version   the add-on's own (the core's manifest)
 *   cfg       the settings: url, token, saveGames
 *   mode      'box' | 'browser': where the network runs
 *   hello     async () => {ok, code, message}: a fresh `/v1/hello` with the token (the core keeps what it answers)
 *   bases     () => the places a piece is sent to, in order
 *   otherBases () => the same for test games (`/v1/save/other`): asked only when "save other games too" is on
 *   page      the page asking: {host, demo, showdown: whether its host is one of Showdown's own}
 *   post      see `probeSave`
 *   model     async () => the chosen model {name, sha256, best} or null (asked after the hello: its catalogue names it)
 *   kept      () => the models stored in this browser, by sha256
 *   fetching  () => a download under way {name, got, total, error} or null
 *   saving    async () => the saver's own count {pieces, pending, cap, box, failed, stuck, other: the same of test games}
 *   flush     async () => offer the box what waits here (asked only when the save route has just answered)
 *   halt      () => what stops all advice {reason, battle, time} or null
 *   last      async () => the last game saved, or null (`save.js` `Saver.last`)
 *   now       () => milliseconds
 * -> plain data; every part carries `at`, the moment it was checked.
 */
export async function runChecks({ version, cfg, mode, hello, bases, otherBases = () => [], page = null, post, model, kept, fetching, saving, flush, halt, last, now }) {
	const set = !!(cfg.url && cfg.token);
	const askBox = async () => {
		if (!set) return { state: 'unset', url: cfg.url || null, why: null, at: now() };
		const r = await hello();
		return { state: r.ok ? 'ok' : r.code === 'token' ? 'token' : r.code === 'network' ? 'down' : 'error', url: cfg.url, why: r.ok ? null : r.message || r.code || null, at: now() };
	};
	const askSave = async () => {
		if (cfg.saveGames === false) return { state: 'off', base: null, tried: [], why: null, at: now() };
		if (!set) return { state: 'unset', base: null, tried: [], why: null, at: now() };
		return { ...(await probeSave(bases(), post)), at: now() };
	};
	// test games: their own route, asked only when they are saved at all (the owner's route above is asked as before)
	const others = cfg.saveGames !== false && set && cfg.saveOthers === true;
	const askOther = async () => (others ? { ...(await probeSave(otherBases(), post, '/v1/save/other')), at: now() } : null);
	const [box, probe, otherProbe] = await Promise.all([askBox(), askSave(), askOther()]);
	const m = await model();
	const got = fetching();
	const chosen = !m ? null : { name: m.name, best: !!m.best, stored: mode === 'browser' ? !!kept()[m.sha256] : null,
		fetching: got && !got.error && got.name === m.name ? { got: got.got, total: got.total } : null };
	let held = await saving();
	if ((probe.state === 'ok' && held.pieces > 0) || (otherProbe?.state === 'ok' && held.other?.pieces > 0)) {
		await flush();
		held = await saving();
	}
	const save = { ...probe, pieces: held.pieces || 0, bytes: held.pending || 0, paused: held.pending >= held.cap, failed: held.failed || null, stuck: held.stuck || 0, waits: held.box || null };
	// test games, counted apart from the owner's: whether they are saved, what the box said of their route, what waits
	const o = held.other || {};
	const other = { on: others, state: otherProbe?.state ?? null, why: otherProbe?.why ?? null, pieces: o.pieces || 0, bytes: o.pending || 0, full: (o.pending || 0) >= (o.cap ?? Infinity),
		waits: o.box || null, stuck: o.stuck || 0 };
	const h = halt();
	return { v: 1, at: now(), version, mode, box, model: chosen, save, other, page: page ? { host: page.host ?? null, demo: !!page.demo, showdown: !!page.showdown } : null,
		halt: h ? { reason: h.reason ?? null, battle: h.battle ?? null, time: h.time ?? null } : null, last: await last() };
}
