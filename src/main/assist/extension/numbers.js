// The damage and speed numbers, in words. Plain functions over what `reader_wasm/src/board.rs` answers: no arithmetic
// about the game happens here, only rounding for display. Loaded before `panel.js` on the page, and by the tests.
(() => {
	const num = (x) => (x >= 100 ? String(Math.round(x)) : String(Math.round(x * 10) / 10));
	const span = ([lo, hi]) => (num(lo) === num(hi) ? `${num(lo)}%` : `${num(lo)}–${num(hi)}%`);
	const pct = (p) => (p >= 0.995 && p < 1 ? '>99%' : p > 0 && p < 0.005 ? '<1%' : `${Math.round(p * 100)}%`);
	const sure = (p) => p >= 1 - 1e-9;

	/**
	 * "KO", "KO 44%", "2HKO", "2HKO 87%" or "": from the HP it has now, given that every use hits and none is a crit.
	 * For an opponent only a percent bar is seen, and the chance is worked out for the highest HP that bar allows: it is
	 * then "at least" the figure (`hp_exact` false), and says so. A certain KO is certain either way.
	 */
	function ko(m) {
		if (!m.ko) return '';
		const least = m.hp_exact === false ? 'at least ' : '';
		if (sure(m.ko.one)) return 'KO';
		if (m.ko.one > 0) return `KO ${least}${pct(m.ko.one)}`;
		if (m.ko.two === undefined) return '';
		if (sure(m.ko.two)) return '2HKO';
		return m.ko.two > 0 ? `2HKO ${least}${pct(m.ko.two)}` : '';
	}

	const damages = (m) => m.kind === 'damage' || m.kind === 'fixed' || m.kind === 'fixed_range';
	/** The figure rests on a set that is only assumed, and the likely sets do not agree: the range over them leads. */
	const unsure = (m) => !!m.range && m.range.sets > 1 && (damages(m) || m.range.pct[1] > 0)
		&& !(m.pct && span(m.range.pct) === span(m.pct) && m.range.no_damage === 0 && (!m.ko || (m.range.ko_one[0] === m.ko.one && m.range.ko_one[1] === m.ko.one)));
	/** The range a line leads with: over the likely sets when they disagree, else the one set's. */
	const leading = (m) => (unsure(m) ? m.range.pct : m.pct);

	/**
	 * The KO chance over the likely sets: "KO", "KO: depends on their set, up to 44%", or "" when no likely set gives one.
	 * When the target's HP is only a percent bar, every set's chance is a floor (it is worked out for the highest HP the
	 * bar allows): the low end says "at least", and the high end is "or more", never a ceiling.
	 */
	function koOver(m) {
		const [lo, hi] = m.range.ko_one;
		const floor = m.hp_exact === false;
		if (sure(lo)) return 'KO';
		if (hi <= 0) return '';
		if (pct(lo) === pct(hi)) return `KO ${floor ? 'at least ' : ''}${pct(lo)}`;
		const top = sure(hi) ? pct(hi) : `${pct(hi)}${floor ? ' or more' : ''}`;
		return lo <= 0 ? `KO: depends on their set, up to ${top}` : `KO: depends on their set, ${floor ? 'at least ' : ''}${pct(lo)} to ${top}`;
	}

	/**
	 * One move's effect on one Pokemon: {text, ko, tone, over}.
	 * text  the damage as a share of the target's full HP ("21.6–25.6%"), or the reason there is none. When the figure
	 *       leans on a set that is only assumed and the likely sets disagree, this is the range over all of them, and
	 *       `over` says so; the one likeliest set's figure follows in `detail`. An opponent's Hidden Power leads with the
	 *       type that does the most ("Grass 4×: 60–71%"), because its type is never shown.
	 * tone  'dmg' | 'none' (it does nothing) | 'unknown' (not calculated) | 'status'
	 */
	function headline(m, who = 'its target') {
		const typed = m.types?.length > 1 && m.types[0].kind === 'damage' ? `${m.types[0].type} ${m.types[0].eff}×: ` : '';
		if (m.sub && (damages(m) || m.kind === 'ohko')) {
			// It hits the Substitute, not the Pokemon: whether that breaks, and no KO as if it were not there. (The chance is a
			// range when what is left of the Substitute is: against the most and the least that can be left.)
			const [least, most] = m.sub.breaks;
			const breaks = sure(least) ? 'breaks its Substitute' : most <= 0 ? 'does not break its Substitute'
				: pct(least) === pct(most) ? `breaks its Substitute ${pct(least)}` : `breaks its Substitute ${pct(least)} to ${pct(most)}`;
			const [lo, hi] = m.sub.hp;
			// a KO only as the Substitute allows it: by the hits of a multi-hit move after it breaks, or by a second use
			const floor = m.hp_exact === false ? 'at least ' : '';
			const then = !m.ko ? '' : m.ko.one > 0 ? (sure(m.ko.one) ? 'KO behind it' : `KO behind it ${floor}${pct(m.ko.one)}`)
				: m.ko.two > 0 ? (sure(m.ko.two) ? 'a second use then KOs' : `a second use then KOs ${floor}${pct(m.ko.two)}`) : '';
			return { text: breaks, ko: then, tone: 'dmg', over: `(${lo === hi ? lo : `${lo} to ${hi}`} of its ${m.sub.full} HP left)` };
		}
		if (m.kind === 'blocked') return { text: `stopped by ${m.why}`, ko: '', tone: 'none', over: null };
		if (damages(m)) {
			const wide = unsure(m);
			return { text: typed + span(leading(m)), ko: wide ? koOver(m) : ko(m), tone: 'dmg', over: wide ? `over ${m.range.sets} likely sets` : null };
		}
		switch (m.kind) {
		case 'ohko':
			return { text: 'one-hit KO', ko: 'KO', tone: 'dmg', over: null };
		case 'immune':
			return unsure(m) ? { text: `up to ${num(m.range.pct[1])}%`, ko: koOver(m), tone: 'dmg', over: `no effect on the likeliest set (${m.why}); over ${m.range.sets} likely sets` }
				: { text: `no effect (${m.why})`, ko: '', tone: 'none', over: null };
		case 'fails':
			return { text: `fails: ${m.why}`, ko: '', tone: 'none', over: null };
		case 'not_calculated':
			return { text: `not calculated: ${m.why}`, ko: '', tone: 'unknown', over: null };
		default: {
			// A move that does no damage by itself. For the ones the rules answer for: what it does to this target, or why it
			// does nothing ("fails: already poisoned"); over the likely sets when they disagree (an ability that is only assumed).
			const e = m.effect;
			if (!e) return { text: '', ko: '', tone: 'status', over: null };
			const sets = m.range?.sets ?? 1;
			const fails = m.range ? (m.range.fails ?? 0) : (e.fails === null ? 0 : 1);
			if (e.fails !== null && fails >= sets) return { text: `fails: ${e.fails}`, ko: '', tone: 'none', over: null };
			if (e.fails !== null) return { text: `fails on the likeliest set: ${e.fails}`, ko: '', tone: 'none', over: `works on ${sets - fails} of ${sets} likely sets` };
			return { text: `${e.does} ${who}`, ko: '', tone: 'effect', over: fails > 0 ? `fails on ${fails} of ${sets} likely sets` : null };
		}
		}
	}

	/**
	 * Whether a move does nothing at all to the Pokemon it is aimed at: {why, fails, sets, all} or null.
	 * why    the reason on the set it is answered for (null: it works there)
	 * fails  on how many of the `sets` likely sets it does nothing; `all`: on every one of them
	 */
	function deadOn(m) {
		if (!m) return null;
		const why = ['immune', 'fails', 'blocked'].includes(m.kind) ? (m.why ?? null) : (m.effect?.fails ?? null);
		const sets = m.range?.sets ?? 1;
		const fails = m.range ? (m.range.fails ?? 0) : (why === null ? 0 : 1);
		if (why === null && fails === 0) return null;
		return { why, fails, sets, all: fails >= sets };
	}

	/** A share of Smogon's usage. The data is rounded, and what is only assumed is never certain: "100%" is not said. */
	const usage = (p) => (p >= 0.995 ? '>99%' : pct(p));

	/** The tag on a row that probably, or certainly, cannot happen. `holder`: the species whose ability does the holding. */
	function mark(mk, holder, full = false) {
		if (!mk) return '';
		if (mk.kind === 'trapped') {
			const share = mk.p === null || mk.p === undefined ? '' : ` (${usage(mk.p)} of ${holder || 'them'})`;
			return `${mk.verdict === 'likely' ? 'likely trapped' : 'may be trapped'}: ${mk.by}${share}`;
		}
		// (a reason that rests on an item they have not shown is said as an IF, with Smogon's share of the item: never as a fact)
		// `full`: the whole sentence, for the tooltip; the tag's words are few enough to stand in the row whole
		if (mk.kind === 'cannot') return mk.p >= 1 ? `cannot be used: ${mk.why}` : full ? `locked out if it holds a ${mk.why} (${usage(mk.p)} do)` : `locked out if ${mk.why} (${usage(mk.p)})`;
		return '';
	}

	/**
	 * What holds a side's active Pokemon in, as one sentence. t: `advice.js`'s {verdict, by, p, removed};
	 * side 'ours' | 'theirs'; holder: the species whose ability it is (theirs, for our side).
	 * The network's figures are never changed: when switches were taken out, the share it gave them is said.
	 */
	function held(t, side, holder) {
		if (!t) return '';
		const ours = side === 'ours';
		const ability = ['Arena Trap', 'Magnet Pull', 'Shadow Tag'].includes(t.by);
		const by = ability ? (ours ? `${holder ? `${holder}'s ` : ''}${t.by}` : `your ${t.by}`) : t.by;
		if (t.verdict === 'certain') {
			const gave = t.removed > 0.0005 ? ` The network gave ${ours ? 'switches' : 'a switch'} ${pct(t.removed)}; its other figures are shown unchanged.` : '';
			return `${ours ? 'You cannot switch' : 'They cannot switch'}: held in by ${by}.${gave}`;
		}
		const share = t.p === null || t.p === undefined ? (ours ? ' (the server says it is possible)' : '') : ` (${usage(t.p)} of ${ours ? (holder || 'them') : 'their usual sets'}${ours ? ' have it, by Smogon\'s usage' : ' are held'})`;
		// (the marked switches may be folded away below the rows that can happen: the share the network gave them is said here)
		const gave = t.marked > 0.0005 ? ` The network gave ${ours ? 'switches' : 'a switch'} ${pct(t.marked)}.` : '';
		return `${ours ? 'You are' : 'They are'} ${t.verdict === 'likely' ? 'likely' : 'possibly'} held in by ${by}${share}${ours ? ': a switch would then be refused.' : '.'}${gave}`;
	}

	/** The same in a few words, for a window with little room (the whole sentence is one hover away). */
	function heldBrief(t, side, holder) {
		if (!t) return '';
		const ours = side === 'ours';
		const ability = ['Arena Trap', 'Magnet Pull', 'Shadow Tag'].includes(t.by);
		const by = ability && !ours ? `your ${t.by}` : t.by;
		if (t.verdict === 'certain') return `${ours ? 'You' : 'They'} cannot switch: ${by}.${t.removed > 0.0005 ? ` The network gave ${ours ? 'switches' : 'a switch'} ${pct(t.removed)}.` : ''}`;
		const share = t.p === null || t.p === undefined ? '' : ours ? ` (${usage(t.p)} of ${holder || 'them'})` : ` (${usage(t.p)})`;
		return `${ours ? 'You are' : 'They are'} ${t.verdict === 'likely' ? 'likely' : 'possibly'} trapped: ${by}${share}.${t.marked > 0.0005 ? ` The network gave ${ours ? 'switches' : 'a switch'} ${pct(t.marked)}.` : ''}`;
	}

	/**
	 * Beside a pick: what it does when it does nothing to their active Pokemon, or when a switch is expected.
	 * row   the pick with `advice.js`'s `dead` and `swap`; m: the move into their active Pokemon (`foe`);
	 * mt    the same move into the Pokemon the network expects in most (`row.swap.to`), when the numbers have it
	 * -> "fails on Machamp (already poisoned); burns Nidoking if they switch to it (93%)", or ''
	 */
	function purpose(row, m, mt, foe) {
		const parts = [];
		const d = row.dead;
		if (d?.all) parts.push(`${m?.kind === 'immune' ? 'no effect on' : 'fails on'} ${foe}${d.why ? ` (${d.why})` : ''}`);
		else if (d && d.fails > 0) parts.push(`${d.why === null ? 'fails' : 'works'} on ${d.why === null ? d.fails : d.sets - d.fails} of ${foe}'s ${d.sets} likely sets`);
		const s = row.swap;
		if (s && mt) {
			const to = s.to;
			const dt = deadOn(mt);
			const h = headline(mt, to);
			const chance = `${pct(s.p)}`;
			if (dt?.all) parts.push(`does nothing to ${to} either${dt.why ? ` (${dt.why})` : ''}, their likeliest switch (${chance})`);
			else if (h.tone === 'dmg') parts.push(`${h.text} to ${to}${h.ko ? `, ${h.ko}` : ''} if they switch to it (${chance})`);
			else if (h.tone === 'effect') parts.push(`${h.text} if they switch to it (${chance})`);
			if (s.people && parts.length) parts.push(people(s.people));
		}
		return parts.join('; ');
	}

	/**
	 * Beside a call about a PERSON that the network is 90 % or more sure of: how often such calls came true
	 * (`advice.js` `AGAINST_PEOPLE` holds the figures and their source). x: {kind, right (percent), n}.
	 * The percentage beside it is the network's own and is not changed.
	 */
	function people(x) {
		const near = [[70, '7 in 10'], [75, '3 in 4'], [80, '4 in 5'], [90, '9 in 10']].reduce((a, b) => (Math.abs(b[0] - x.right) < Math.abs(a[0] - x.right) ? b : a));
		return `against people, calls this sure came true about ${near[1]}`;
	}
	const peopleFull = (x) => `Measured on rated public games against players rated 1500 or more: when the network was this sure of one named ${x.kind}, the person did it ${num(x.right)}% of ${x.n} times. `
		+ 'Against its own past versions the same calls held about 9 in 10. The percentage shown is the network\'s own, unchanged.';

	/**
	 * Under their Explosion or Self-Destruct: how often strong players use it (`advice.js` `EXPLODES` holds the counts and
	 * their source). A usual rate, said as one: never the chance for this turn. u: {ids, hp, uses, turns, per100};
	 * p: what the network gives the move this turn (it is said to hardly ever expect it only where it does not).
	 */
	const usual = (u, p) => `usual rate: strong players who carry it use it on about ${u.per100} in 100 turns${u.hp ? ` ${u.hp} HP` : ''}${p < 0.05 ? '; our forecast hardly ever expects it' : ''}`;
	const usualBrief = (u) => `usual rate: strong players who carry it use it on ${u.per100} in 100 turns`;
	const usualFull = (u) => `${usual(u, 0)}.\nCounted in rated public games, players rated 1500 or more, May to December 2026: Explosion or Self-Destruct used ${u.uses.toLocaleString('en-US')} times on about ${u.turns.toLocaleString('en-US')} turns with a Pokemon that carries it in play`
		+ `${u.hp ? `, ${u.hp} HP` : ''}. (Whether an unseen set carries it is not known: Smogon's share of the species' sets is counted.) An average over many games, not the chance this turn. `
		+ 'In such games the forecast gave these moves about a fiftieth of the uses that came. Its percentages, our pick and the win estimate are unchanged.';

	/** Protect, Detect, Endure: the chance it works this turn, when that is not certain. */
	const repeat = (chance, theirs) => `works ${pct(chance)} now: ${theirs ? 'they' : 'you'} used a protecting move last turn, and each success in a row halves it (never under 1 in 8)`;
	const repeatBrief = (chance) => `works ${pct(chance)} now`;

	/**
	 * Under a move of ours that damages their active Pokemon: it can turn the hit back on us, doubled. b: `advice.js`'s
	 * {by, sure, p}; `p` is the figure "Their sets" gives a move it has not shown (`believed`), unchanged.
	 */
	function back(b) {
		const name = b.by === 'mirrorcoat' ? 'Mirror Coat' : 'Counter';
		return b.sure ? `they have shown ${name}` : `may have ${name} (${pct(b.p)})`;
	}

	/**
	 * Under a move of ours that gives a status: their active Pokemon can lift it again. c: `advice.js`'s {by, sure, p}.
	 * A move's `p` is the figure "Their sets" gives it (`believed`), Natural Cure's is Smogon's share of the ability;
	 * neither is changed.
	 */
	function cure(c) {
		// (a share of Smogon's usage names whose it is, as the trap line does: "61% of Blissey"; a move's figure, the network's
		// own belief, stands alone: the two kinds of percentage must not read alike)
		if (c.by === 'naturalcure') return c.sure ? 'Natural Cure: cured when it switches out' : `may have Natural Cure (${usage(c.p)} of ${c.of || 'them'})`;
		const name = c.by === 'rest' ? 'Rest' : 'Refresh';
		if (!c.sure) return `may have ${name} (${pct(c.p)})`;
		return c.by === 'rest' ? 'they have shown Rest and can sleep it off' : 'they have shown Refresh and can cure it';
	}

	/** Beside a KO figure: their Pokemon has shown Endure, or probably has it. e: `advice.js`'s {shown, p, chance}. */
	function endure(e, foe) {
		const has = e.shown ? `${foe} has shown Endure` : `${foe} probably has Endure (${pct(e.p)})`;
		return `not a KO if it uses Endure: ${has}, which leaves it at 1 HP and works ${pct(e.chance)} now`;
	}

	/**
	 * THE ONE PLACE THAT DECIDES which guesses about an opposing Pokemon's unshown moves are shown: "Their sets", the
	 * Counter / Mirror Coat line, the cure line, Endure against a KO figure and which of their unshown moves get numbers
	 * all read this, never `card.guesses` or `card.setSource` directly. card: the decoder's card (`decode.js` `mons`),
	 * whose `guesses` are always the network's belief, and `setSource`, which the core puts on it
	 * (`setsource.js`): the ladder set table's answer {source: 'ladder' | 'usage', why, n, guesses, days, test}, or
	 * {source: 'network'} where the table does not apply. -> {source, guesses, why, n, days, test}; `source` is null for
	 * a card saved before the table existed (it is drawn as it was then, with no label).
	 */
	function believed(card) {
		const s = card?.setSource;
		if (s && (s.source === 'ladder' || s.source === 'usage') && Array.isArray(s.guesses)) {
			return { source: s.source, guesses: s.guesses, why: s.why ?? null, n: s.n ?? null, days: s.days ?? null, test: s.test === true };
		}
		return { source: s ? 'network' : null, guesses: card?.guesses || [], why: null, n: null, days: null, test: false };
	}

	const SOURCE = { ladder: 'counted from ladder games', usage: 'from usage statistics', network: 'the model\'s guess' };
	/** The small label under a Pokemon's moves in "Their sets": where its guesses come from (null: a card saved before). */
	function setSource(b) {
		return b.source ? `${SOURCE[b.source]}${b.test ? ' (test flag)' : ''}` : null;
	}
	/** The same label's tooltip. */
	function setSourceFull(b) {
		const when = b.days ? ` (${b.days[0]} to ${b.days[1]})` : '';
		const sets = (n) => `${Number(n).toLocaleString('en-US')} set${n === 1 ? '' : 's'}`;
		const text = b.source === 'ladder' ? `The shares are counted from whole sets of four moves seen in rated games on Showdown${when}: ${sets(b.n)} hold the moves it has shown. A set that showed all four moves is counted, so long games and sets whose four moves all get used weigh more; Choice Band sets and sweepers that use one move weigh less.`
			: b.source === 'usage' ? `${b.why === 'none_shown' ? 'Nothing shown yet' : b.why === 'no_table' ? 'Too few ladder games of this species were counted' : `Fewer than 5 sets counted in ladder games hold the moves it has shown (${sets(b.n ?? 0)})`}: Smogon's usage statistics for the species.`
				: b.source === 'network' ? 'The network\'s own belief. Sets counted from ladder games are used only in games on Showdown, with a box whose service has them.' : '';
		return text + (b.test ? ' TEST FLAG: the box answered with the ladder table for a game that is not on Showdown only because its service was started with --set-table-for-test-servers.' : '');
	}
	/** Beside a move in "What they will do" that the ladder table gives under 5 % on a set with the moves it has shown. */
	const rare = (r) => `rare on this set (${pct(r.p)})`;
	const rareFull = (r) => `Of the sets counted in ladder games that hold the moves it has shown, ${pct(r.p)} carry this move. The network's figure for it is its own, unchanged.`;

	/** An opponent's Hidden Power by type: the likeliest type's figure when it is not the worst one, and the range over all. */
	function byType(m) {
		if (!(m.types?.length > 1)) return [];
		const out = [];
		const likeliest = m.types.reduce((a, t) => (t.p > a.p ? t : a));
		const figure = (t) => (t.pct ? span(t.pct) : 'no effect');
		if (likeliest !== m.types[0]) out.push(`likeliest type ${likeliest.type} (${pct(likeliest.p)}): ${figure(likeliest)}`);
		else out.push(`${likeliest.type} is also the likeliest type (${pct(likeliest.p)})`);
		out.push(`all ${m.types.length} likely types: ${span(m.types_range.pct)}`);
		return out;
	}

	/** What stands beside the headline, each stated on its own: the likeliest set's figure, a crit, the chance to hit. */
	function detail(m) {
		const out = byType(m);
		if (m.sub && m.pct) {
			// what it would do with no Substitute, labelled so; the KO figures above already count the Substitute
			out.push(`without the Substitute ${span(leading(m))}${m.sub.left ? `; it would be left with ${m.sub.left[0] === m.sub.left[1] ? m.sub.left[0] : `${m.sub.left[0]} to ${m.sub.left[1]}`} HP` : ''}`);
			if (m.hits) out.push('the hits after it breaks land on the Pokémon');
		} else if (unsure(m) && m.pct) out.push(`likeliest set ${span(m.pct)}${ko(m) ? `, ${ko(m)}` : ''}`);
		if (unsure(m) && m.range.no_damage > 0 && m.range.no_damage < m.range.sets) out.push(`no damage on ${m.range.no_damage} of the sets`);
		if (m.hits) out.push(m.hits[0] === m.hits[1] ? `${m.hits[0]} hits, total shown` : `${m.hits[0]} to ${m.hits[1]} hits, total shown`);
		if (m.kind === 'damage') {
			if (m.crit_pct && m.crit_in > 0) {
				let t = `crit (1 in ${m.crit_in}): ${span(m.crit_pct)}`;
				if (m.ko?.crit !== undefined && m.ko.crit > m.ko.one) t += sure(m.ko.crit) ? ', a KO' : `, KO ${m.hp_exact === false ? 'at least ' : ''}${pct(m.ko.crit)}`;
				out.push(t);
			} else if (m.crit_in === 0) out.push('cannot crit');
		}
		// (the chance to hit of a move that does nothing to this target anyway is no news)
		const moot = !!m.effect && m.effect.fails !== null;
		if (m.acc !== null && m.acc !== undefined && m.acc < 100 && !moot) out.push(`${num(m.acc)}% to hit`);
		if (m.priority > 0) out.push(`priority +${m.priority}`);
		else if (m.priority < 0) out.push(`moves late (priority ${m.priority})`);
		for (const n of m.notes || []) out.push(n);
		return out;
	}

	/** A move that can end the Pokemon it hits this turn on some likely set or type, or that takes its user with it:
	 *  the panel shows such a move of theirs whatever its rank among the expected ones. */
	function danger(m) {
		if (m.id === 'explosion' || m.id === 'selfdestruct' || m.kind === 'ohko') return m.kind !== 'immune' || unsure(m);
		return (m.ko?.one ?? 0) > 0 || (m.range?.ko_one[1] ?? 0) > 0 || (m.types_range?.ko_one[1] ?? 0) > 0;
	}

	/** The same in a few words, for a window with little room: the range over the sets and the chance to hit. A crit and the
	 *  rest stay one hover away (`full`). */
	function brief(m) {
		const out = [];
		if (m.types?.length > 1) out.push(`all types ${span(m.types_range.pct)}`);
		if (m.sub && m.pct) out.push(`without it ${span(leading(m))}`);
		else if (unsure(m) && m.pct) out.push(`likeliest ${span(m.pct)}`);
		if (m.acc !== null && m.acc !== undefined && m.acc < 100) out.push(`${num(m.acc)}% to hit`);
		if (m.priority > 0) out.push(`priority +${m.priority}`);
		return out;
	}

	/** Between `brief` and `detail`, for a window with room: `brief`, and before it, for an opponent's Hidden Power, the
	 *  likeliest type's figure (the headline is the type that does the most). The rest stays one hover away (`full`). */
	function shorter(m) {
		return [...byType(m).slice(0, 1), ...brief(m)];
	}

	/** Everything about one move, for a tooltip. */
	function full(m, who) {
		const h = headline(m, who);
		const lines = [`${m.name} into ${who}: ${h.text || 'no damage'}${h.over ? ` ${h.over}` : ''}${h.ko ? ` (${h.ko})` : ''}`];
		if (m.types?.length > 1) lines.push(`Its type is never shown. By type: ${m.types.map((t) => `${t.type} ${pct(t.p)}: ${t.pct ? span(t.pct) : 'no effect'}`).join('; ')}.`);
		if (m.dmg) lines.push(`${m.dmg[0]} to ${m.dmg[1]} HP of ${m.max_hp}; it has ${m.hp} now${m.bp ? `; power ${m.bp}${m.type ? `, ${m.type}` : ''}${m.eff !== 1 && m.eff !== undefined ? `, x${m.eff}` : ''}` : ''}`);
		lines.push(...detail(m));
		if (h.ko) lines.push('KO chances count from its HP now, if every use hits and none is a crit; nothing healed in between.');
		if (h.ko && m.hp_exact === false) lines.push(`Only its percent bar is seen: the chance is for the highest HP that bar allows (${m.hp} of ${m.max_hp} with this set), so it is at least this.`);
		return lines.join('\n');
	}

	/**
	 * Who moves first. s = the answer's `speed`; -> {text, detail[], first: 'us' | 'them' | 'tie' | 'unsure'}.
	 * The statement is about the speed the turn order reads: stat stages and paralysis are already in both numbers.
	 */
	function speed(s, theirs, known) {
		const detail = [];
		let first;
		let text;
		const them = `${theirs} ${s.theirs}`;
		const likely = s.likely[0] === s.likely[1] ? '' : ` (${s.likely[0]} to ${s.likely[1]} over the likely spreads)`;
		if (known) {
			first = s.ours > s.theirs ? 'us' : s.ours < s.theirs ? 'them' : 'tie';
			text = first === 'us' ? `You move first: you ${s.ours}, ${them}.` : first === 'them' ? `They move first: you ${s.ours}, ${them}.` : `A speed tie at ${s.ours}: a coin flip.`;
		} else if (s.p_faster <= 0.0005 && s.p_tie <= 0.0005) {
			first = 'us';
			text = `You move first: you ${s.ours}, ${them}${likely}.`;
		} else if (s.p_faster >= 0.9995) {
			first = 'them';
			text = `They move first: you ${s.ours}, ${them}${likely}.`;
		} else {
			first = 'unsure';
			const tie = s.p_tie > 0.005 ? `, tied with ${pct(s.p_tie)}` : '';
			text = `Who moves first depends on their spread: you ${s.ours}, ${them}${likely}. They are faster with ${pct(s.p_faster)} of the usual spreads${tie}.`;
		}
		// one line for the panel: the verdict, the two numbers, and whatever bends them
		const range = known || s.likely[0] === s.likely[1] ? '' : ` (${s.likely[0]}–${s.likely[1]} likely)`;
		const nums = `${s.ours} vs ${s.theirs}${range}`;
		let short = first === 'us' ? `You move first: ${nums}` : first === 'them' ? `They move first: ${nums}` : first === 'tie' ? `Speed tie, a coin flip: ${nums}`
			: `Speed unsure: ${nums}; ${pct(s.p_faster)} of usual spreads outspeed you`;
		const bends = [s.our_par && 'you are paralysed', s.their_par && 'they are paralysed', s.our_stage && `your Speed ${s.our_stage > 0 ? '+' : ''}${s.our_stage}`,
			s.their_stage && `their Speed ${s.their_stage > 0 ? '+' : ''}${s.their_stage}`, s.quick_claw[0] && 'your Quick Claw: first 1 turn in 5',
			s.quick_claw[1] && 'their Quick Claw: first 1 turn in 5'].filter(Boolean);
		if (bends.length) short += ` · ${bends.join(', ')}`;
		if (!known) detail.push(`Their spread is assumed. At most ${s.possible[1]}, at least ${s.possible[0]} (31 IVs).`);
		const stage = (n) => (n > 0 ? `+${n}` : String(n));
		if (s.our_stage) detail.push(`Your Speed is at ${stage(s.our_stage)}.`);
		if (s.their_stage) detail.push(`Their Speed is at ${stage(s.their_stage)}.`);
		if (s.our_par) detail.push('You are paralysed (Speed quartered).');
		if (s.their_par) detail.push('They are paralysed (Speed quartered).');
		if (s.quick_claw[0]) detail.push('Your Quick Claw moves you first one turn in five.');
		if (s.quick_claw[1]) detail.push('Quick Claw would move them first one turn in five.');
		return { text, short, detail, first };
	}

	globalThis.Gen3Numbers = { num, span, pct, ko, headline, detail, brief, shorter, full, speed, danger, leading, unsure, deadOn, mark, held, heldBrief, purpose, cure, back, repeat, repeatBrief, endure, people, peopleFull, usual, usualBrief, usualFull,
		believed, setSource, setSourceFull, rare, rareFull };
})();
