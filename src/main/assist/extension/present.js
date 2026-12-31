// ONE DECISION, FROM THE NETWORK'S ANSWER TO WHAT IS SHOWN AND SAVED. The core runs these for every decision (and runs
// `present` again, from the same answer, when the ladder set table's answer comes in); the tests run the very same code
// with the table on and off (`js_tests/sets_identity.mjs`): the network's rows, its percentages, the pick, the win
// estimate, the forecast's shares, the trapping marks and the saved `advice` event come out byte for byte the same.
//
// x: one decision's network answer, as the core keeps it: {d (the decision), be (the backend: kind, model), sha256, out
// (the arrays), slots, intent, options, forced, ms, net (`decode.js` `pick`: every row as the network gave it)}.
import { annotate } from './advice.js';

/**
 * What the panel draws for the decision (the core's `b.answer`), and the annotated rows.
 * decoder   `decode.js`'s Decoder
 * attach    (cards) => setFigure: puts on each card what "Their sets" shows (`setsource.js` `SetSource.attach`)
 * position  async (cards, expected move ids) => the damage numbers (`calc.js` `Calc.position`), or null
 * people    the opponent is a person (`advice.js` `AGAINST_PEOPLE`)
 * stale     () => true when the decision changed while the numbers were worked out: then null
 */
export async function present({ decoder, x, attach, position, people, stale = () => false }) {
	const { d, out, slots, intent } = x;
	const mons = decoder.mons(out, slots);
	const setFigure = attach(mons);
	const numbers = await position(mons, (intent || []).filter((r) => r.kind === 'move').map((r) => r.id));
	if (stale()) return null;
	const adv = annotate({ pick: x.net, intent, calc: numbers, mons, people, setFigure });
	const answer = { id: d.id, backend: x.be.kind, model: { name: x.be.model.name, id: x.be.model.id, best: x.be.model.best, sha256: x.sha256 },
		ms: x.ms, forced: x.forced, intent: adv.intent, options: x.options, win: out.win_prob[0],
		team: decoder.expectedTeam(out, slots), mons, pick: adv.pick, held: { ours: adv.ours, theirs: adv.theirs }, usual: adv.usual, calc: numbers };
	return { answer, adv };
}

/** The saved game's `advice` event for the decision (README "Saved games"): what the network answered, and the pick
 *  SHOWN first (the network's first choice among those that can happen). `at`: when the answer came. */
export function adviceRecord(x, answer, at) {
	const { d, be, sha256, out, net, ms } = x;
	const f = d.frame;
	const top = answer.pick[0];
	return { at, rqid: f.rqid, status: 'ok', model: { id: be.model.id, name: be.model.name, sha256 },
		frame: { b64: f.b64, mask: f.mask, tokens: f.tokens, turn: f.turn, rqid: f.rqid, n: f.n }, out,
		probs: Object.fromEntries(net.map((r) => [r.token, r.p])), win: out.win_prob[0], pick: top ? top.token : null,
		net_pick: net[0] && net[0].token !== top?.token ? net[0].token : null, ms };
}
