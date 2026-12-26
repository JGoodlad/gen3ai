// The notice about Showdown's rules on outside help: its text and the text's number, in ONE place. The panel shows it
// the first time it opens on the public site (`panel.js`), the settings page shows it again (`options.js`), and the core
// asks here whether it has been accepted (`core.js`). A change of the TEXT raises `number`, and the notice then comes
// back once; an update of the add-on alone never brings it back. `js_tests/rules.test.mjs` pins a hash of each number's
// text, so the text cannot change without its number. Loaded as a plain script on the pages, and imported by the core.
(() => {
	const POLICY = 'https://www.smogon.com/forums/threads/initial-policy-on-bots.3789528/';
	const number = 1;
	/** A paragraph is a list of parts: plain words, `{q}` a quotation, or `{a, href}` a link. */
	const text = {
		title: 'Before you use this on the public server',
		paragraphs: [
			['Smogon\'s ', { a: 'policy on bots', href: POLICY }, ' of 9 October 2026 says:'],
			['In tournaments: ', { q: 'using AI tools to assist during tournaments is ghosting, and would result in an immediate ban' }, '.'],
			['On the ladder, help is not forbidden by name, but it is unwelcome: ', { q: 'We don\'t think bot assisted play being the default online is a good outcome' }, '.'],
			['Whether to use it is your decision, and your account\'s risk.'],
		],
	};
	const button = 'I have read this';
	/** The number of the text these settings accepted, or null. 1.2.2 stored `rulesSeen: true` and no number: it showed text 1. */
	const acceptedNumber = (cfg) => cfg?.rulesAccepted ?? (cfg?.rulesSeen ? 1 : null);

	globalThis.Gen3Rules = {
		number, text, button,
		/** True when the text as it is now has been accepted: the panel then never shows it by itself. */
		accepted: (cfg) => acceptedNumber(cfg) === number,
		/** For the settings page: {accepted, earlier: an older text was accepted and this one was not, at: when (ISO), or null when it was not kept}. */
		state: (cfg) => {
			const n = acceptedNumber(cfg);
			return { accepted: n === number, earlier: n !== null && n !== number, at: n === number ? cfg.rulesAcceptedAt ?? null : null };
		},
		/** What pressing the button stores: the number of the text that was on screen, and when. */
		accept: (now) => ({ rulesAccepted: number, rulesAcceptedAt: now.toISOString() }),
	};
})();
