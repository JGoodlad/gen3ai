// The damage and speed numbers, in words. Plain functions over what `reader_wasm/src/board.rs` answers: no arithmetic
// about the game happens here, only rounding for display. Loaded before `panel.js` on the page, and by the tests.
(() => {
	const num = (x) => (x >= 100 ? String(Math.round(x)) : String(Math.round(x * 10) / 10));
	const span = ([lo, hi]) => (num(lo) === num(hi) ? `${num(lo)}%` : `${num(lo)}–${num(hi)}%`);
	const pct = (p) => (p >= 0.995 && p < 1 ? '>99%' : p > 0 && p < 0.005 ? '<1%' : `${Math.round(p * 100)}%`);
	const sure = (p) => p >= 1 - 1e-9;

	/** "KO", "KO 44%", "2HKO", "2HKO 87%" or "": from the HP it has now, given that every use hits and none is a crit. */
	function ko(m) {
		if (!m.ko) return '';
		if (sure(m.ko.one)) return 'KO';
		if (m.ko.one > 0) return `KO ${pct(m.ko.one)}`;
		if (m.ko.two === undefined) return '';
		if (sure(m.ko.two)) return '2HKO';
		return m.ko.two > 0 ? `2HKO ${pct(m.ko.two)}` : '';
	}

	/**
	 * One move's effect on one Pokemon: {text, ko, tone, why}.
	 * text  the damage as a share of the target's full HP ("21.6–25.6%"), or the reason there is none
	 * tone  'dmg' | 'none' (it does nothing) | 'unknown' (not calculated) | 'status'
	 */
	function headline(m) {
		switch (m.kind) {
		case 'damage': case 'fixed': case 'fixed_range':
			return { text: span(m.pct), ko: ko(m), tone: 'dmg' };
		case 'ohko':
			return { text: 'one-hit KO', ko: 'KO', tone: 'dmg' };
		case 'immune':
			return { text: `no effect (${m.why})`, ko: '', tone: 'none' };
		case 'fails':
			return { text: `fails: ${m.why}`, ko: '', tone: 'none' };
		case 'not_calculated':
			return { text: `not calculated: ${m.why}`, ko: '', tone: 'unknown' };
		default:
			return { text: '', ko: '', tone: 'status' };
		}
	}

	/** What stands beside the headline, each stated on its own: the range over the likely sets, a crit, the chance to hit. */
	function detail(m) {
		const out = [];
		const r = m.range;
		// (left out when every set gives the headline's own numbers: a fixed amount into our own Pokemon)
		const same = r && m.pct && span(r.pct) === span(m.pct) && r.no_damage === 0 && (!m.ko || (r.ko_one[0] === m.ko.one && r.ko_one[1] === m.ko.one));
		if (r && !same && (m.kind === 'damage' || m.kind === 'fixed' || m.kind === 'fixed_range' || r.pct[1] > 0)) {
			let t = `${span(r.pct)} over ${r.sets} likely sets`;
			if (r.ko_one[1] > 0 && !(sure(r.ko_one[0]) && sure(r.ko_one[1]))) t += `, KO ${pct(r.ko_one[0])} to ${pct(r.ko_one[1])}`;
			if (r.no_damage > 0 && r.no_damage < r.sets) t += `, none on ${r.no_damage}`;
			out.push(t);
		}
		if (m.hits) out.push(m.hits[0] === m.hits[1] ? `${m.hits[0]} hits, total shown` : `${m.hits[0]} to ${m.hits[1]} hits, total shown`);
		if (m.kind === 'damage') {
			if (m.crit_pct && m.crit_in > 0) {
				let t = `crit (1 in ${m.crit_in}): ${span(m.crit_pct)}`;
				if (m.ko?.crit !== undefined && m.ko.crit > m.ko.one) t += sure(m.ko.crit) ? ', a KO' : `, KO ${pct(m.ko.crit)}`;
				out.push(t);
			} else if (m.crit_in === 0) out.push('cannot crit');
		}
		if (m.acc !== null && m.acc !== undefined && m.acc < 100) out.push(`${num(m.acc)}% to hit`);
		if (m.priority > 0) out.push(`priority +${m.priority}`);
		else if (m.priority < 0) out.push(`moves late (priority ${m.priority})`);
		for (const n of m.notes || []) out.push(n);
		return out;
	}

	/** The same in a few words, for a window with little room: the range over the sets and the chance to hit. A crit and the
	 *  rest stay one hover away (`full`). */
	function brief(m) {
		const out = [];
		const r = m.range;
		const same = r && m.pct && span(r.pct) === span(m.pct) && r.no_damage === 0;
		if (r && !same && (m.pct || r.pct[1] > 0)) out.push(`sets ${span(r.pct)}`);
		if (m.acc !== null && m.acc !== undefined && m.acc < 100) out.push(`${num(m.acc)}% to hit`);
		if (m.priority > 0) out.push(`priority +${m.priority}`);
		return out;
	}

	/** Everything about one move, for a tooltip. */
	function full(m, who) {
		const h = headline(m);
		const lines = [`${m.name} into ${who}: ${h.text || 'no damage'}${h.ko ? ` (${h.ko})` : ''}`];
		if (m.dmg) lines.push(`${m.dmg[0]} to ${m.dmg[1]} HP of ${m.max_hp}; it has ${m.hp} now${m.bp ? `; power ${m.bp}${m.type ? `, ${m.type}` : ''}${m.eff !== 1 && m.eff !== undefined ? `, x${m.eff}` : ''}` : ''}`);
		lines.push(...detail(m));
		if (h.ko) lines.push('KO chances count from its HP now, if every use hits and none is a crit; nothing healed in between.');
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

	globalThis.Gen3Numbers = { num, span, pct, ko, headline, detail, brief, full, speed };
})();
