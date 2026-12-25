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

	/** The KO chance over the likely sets: "KO", "KO: depends on their set, up to 44%", or "" when no likely set gives one. */
	function koOver(m) {
		const [lo, hi] = m.range.ko_one;
		if (sure(lo)) return 'KO';
		if (hi <= 0) return '';
		if (pct(lo) === pct(hi)) return `KO ${m.hp_exact === false ? 'at least ' : ''}${pct(lo)}`;
		return lo <= 0 ? `KO: depends on their set, up to ${pct(hi)}` : `KO: depends on their set, ${pct(lo)} to ${pct(hi)}`;
	}

	/**
	 * One move's effect on one Pokemon: {text, ko, tone, over}.
	 * text  the damage as a share of the target's full HP ("21.6–25.6%"), or the reason there is none. When the figure
	 *       leans on a set that is only assumed and the likely sets disagree, this is the range over all of them, and
	 *       `over` says so; the one likeliest set's figure follows in `detail`. An opponent's Hidden Power leads with the
	 *       type that does the most ("Grass 4×: 60–71%"), because its type is never shown.
	 * tone  'dmg' | 'none' (it does nothing) | 'unknown' (not calculated) | 'status'
	 */
	function headline(m) {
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
		default:
			return { text: '', ko: '', tone: 'status', over: null };
		}
	}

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
		if (m.acc !== null && m.acc !== undefined && m.acc < 100) out.push(`${num(m.acc)}% to hit`);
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

	/** Everything about one move, for a tooltip. */
	function full(m, who) {
		const h = headline(m);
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

	globalThis.Gen3Numbers = { num, span, pct, ko, headline, detail, brief, full, speed, danger, leading, unsure };
})();
