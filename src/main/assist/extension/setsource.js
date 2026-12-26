// THE LADDER SET TABLE, asked of the box: what an opposing Pokemon may also carry, counted from whole sets seen in rated
// games on Showdown, in place of the network's move belief (README "Their sets"). The table lives in the box's service
// (`ladder_sets.py`, `/v1/sets`); it is never shipped in the add-on.
//
// It applies only to a game on Showdown (`where` is 'public': the page and the game connection both on Showdown's own
// hosts), and only with a box whose hello says it has the table. Anywhere else, with no box, with an older box (which
// says nothing of a table, and would answer the route 404), or while an answer is on its way, the panel shows the
// network's belief, labelled so. The box is asked when the shown moves of an opposing Pokemon change, never per frame:
// one answer per species and shown set is kept. ASKING NEVER DELAYS ADVICE: `attach` answers at once from what is
// known, and calls `then` once a new answer is in, so that the panel can be drawn again.
//
// Which guesses the panel then reads is decided in one place, `numbers.js` `believed`; this file only puts the table's
// answer on the decoder's card, as `setSource`, beside the network's own `guesses`, which it never changes.
import { GUESS_FLOOR, GUESS_MAX } from './decode.js';
import { moveKey } from './team.js';

/** How long one question to the box may take before the network's belief stays for that Pokemon (asked again later). */
export const SETS_WAIT_MS = 4000;
/** A question that failed is not asked again for this long; a box that does not know the route, for ten times this. */
export const ASK_AGAIN_MS = 60000;
const KEEP = 400;

const fold = (id) => (id.startsWith('hiddenpower') ? 'hiddenpower' : id);
/** A card's shown moves as the table keys them: Showdown's ids, every Hidden Power as `hiddenpower`, sorted. */
export const shownOf = (card) => [...new Set(card.seen.map((m) => fold(moveKey(m.id))))].sort();

/** Whether the table may answer for this game: a box that has it, and a game on Showdown, or the bench's test flag. */
export const applies = (hello, place) => !!hello?.sets && (place === 'public' || hello.sets.test_flag === true);

/**
 * The card's `setSource` from the box's answer for it: the guesses by the same rule as the network's (`GUESS_FLOOR`,
 * `GUESS_MAX`, none once four moves are shown), each named; a Hidden Power by the type the NETWORK finds likeliest when
 * it gives one type a half or more (the table says nothing about the type). `days`: what the table was counted over.
 */
export function fromAnswer(a, card, name, days = null) {
	const seen = new Set(shownOf(card));
	const guesses = card.open > 0 ? a.moves.filter(([id, p]) => !seen.has(id) && p >= GUESS_FLOOR).slice(0, GUESS_MAX)
		.map(([id, p]) => ({ id, name: id === 'hiddenpower' && card.hpType ? `Hidden Power ${card.hpType}` : name(id), p })) : [];
	return { source: a.source, why: a.why ?? null, n: a.n ?? null, guesses, days, ...(a.test_flag === true ? { test: true } : {}) };
}

export class SetSource {
	/** now: the clock (tests give their own). */
	constructor({ now = () => Date.now() } = {}) {
		this.now = now;
		this.known = new Map();          // key -> {answer} | {pending: true} | {failed: at}
		this.noRoute = -Infinity;        // when a box last said it does not know the route
	}

	key(place, card) {
		return `${place === 'public' ? 'public' : 'test'}|${card.id}|${shownOf(card).join(',')}`;
	}

	/**
	 * Put `setSource` on every card, at once, from what is known now: the table's answer when it is in, else
	 * {source: 'network'}. Ask the box, without waiting, for the cards whose answer is not known yet; `then()` is
	 * called once their answers are in (never when nothing new came).
	 * hello   the box's last hello, or null (no box): only a hello that names the table lets the box be asked
	 * place   where the game is (`save.js` `placeOf`)
	 * call    (body) => Promise of the route's answer (`/v1/sets`); a rejection is a box that did not answer, or a code
	 * name    move id -> its name
	 * -> (card, move id) => the table's figure for that move on the set shown, or null where the table did not answer
	 *    for that card (for the "rare on this set" mark, `advice.js`)
	 */
	attach(cards, { hello, place, call, name, then = () => {} }) {
		const on = applies(hello, place) && this.now() - this.noRoute > 10 * ASK_AGAIN_MS;
		const full = new Map();
		const ask = [];
		for (const card of cards) {
			const k = this.key(place, card);
			const got = on ? this.known.get(k) : null;
			if (got?.answer) {
				card.setSource = fromAnswer(got.answer, card, name, hello.sets.days ?? null);
				if (got.answer.source === 'ladder') full.set(card, Object.fromEntries(got.answer.moves));
				continue;
			}
			card.setSource = { source: 'network' };
			if (on && !got?.pending && !(got?.failed > this.now() - ASK_AGAIN_MS) && !ask.some((x) => x.k === k)) ask.push({ k, card });
		}
		if (ask.length) this.ask(ask, place, call, then);
		return (card, id) => {
			const f = full.get(card);
			return f ? f[fold(moveKey(id))] ?? 0 : null;
		};
	}

	ask(ask, place, call, then) {
		for (const { k } of ask) this.known.set(k, { pending: true });
		const body = { where: place, mons: ask.map(({ card }) => ({ species: card.id, shown: shownOf(card) })) };
		Promise.resolve().then(() => call(body)).then((r) => {
			let fresh = 0;
			ask.forEach(({ k }, i) => {
				const a = r?.sets?.[i];
				if (a && Array.isArray(a.moves) && (a.source === 'ladder' || a.source === 'usage')) {
					this.known.set(k, { answer: a });
					fresh++;
				} else this.known.set(k, { failed: this.now() });
			});
			this.trim();
			if (fresh) then();
		}, (e) => {
			// (quietly: the panel goes on with the network's belief; a box that does not know the route is an older one)
			if (e?.code === 'route') this.noRoute = this.now();
			for (const { k } of ask) this.known.set(k, { failed: this.now() });
		});
	}

	trim() {
		for (const k of this.known.keys()) {
			if (this.known.size <= KEEP) break;
			if (!this.known.get(k).pending) this.known.delete(k);
		}
	}
}
