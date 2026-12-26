// One battle command a client sends, taken apart. THE one place that knows what a sent choice looks like on the wire:
// the session, the saver, the page hook and the marks on Showdown's own buttons all read it through here.
//
// After the room's prefix a client sends `/choose move 2|38`, `/move 2|38`, `/choose switch 3|38`, `/undo`, `/undo |38`.
// The part after the bar names the request the choice answers. On the real site that is the request's number, a dot, and
// sixteen hex digits that are new with every message (`/choose switch 2|2.fedcba9876543210`); our own servers send the
// bare number. ONLY THE NUMBER BEFORE THE DOT IS THE REQUEST'S ID. (1.2.2 compared the whole text with the number, so on
// the real site every choice was dropped: "your choice was not seen".)
//
// Loaded as a plain script by the page hook (which takes what it needs and removes the global from the page) and by the
// add-on's own pages, where the modules import it for its effect.
(() => {
	const COMMAND = /^\/([a-z]+)\b[ \t]*([^|\n]*)(?:\|([^\n]*))?$/;
	const TAIL = /^\s*(\d{1,9})(?:\.(\S{0,128}))?\s*$/;
	/** The commands that belong to a battle's choices: everything else a page sends is not this add-on's business. */
	const BATTLE = new Set(['choose', 'move', 'switch', 'team', 'undo', 'forfeit']);

	/**
	 * text   the command as sent, without the room's prefix
	 * -> null when it is no battle command, else
	 *    cmd     'choose' | 'move' | 'switch' | 'team' | 'undo' | 'forfeit'
	 *    what    the choice in the server's own words ('move 2', 'switch 3', 'team 213456'); `/move 2` and `/switch 3`
	 *            get their verb; '' when the command carries none (an undo, a forfeit)
	 *    undo    it takes the choice back
	 *    rqid    the request's number, or null when the message names none
	 *    suffix  what followed the dot (null: nothing did)
	 *    tail    the text after the bar exactly as sent (null: there was no bar)
	 *    odd     there is a tail, and it is no request id this add-on knows how to read: the caller goes by the request
	 *            that is open, and says so
	 */
	function splitChoice(text) {
		const m = COMMAND.exec(String(text ?? ''));
		if (!m || !BATTLE.has(m[1])) return null;
		const [, cmd, arg, tail = null] = m;
		const rest = arg.trim();
		const undo = cmd === 'undo' || (cmd === 'choose' && /^undo\b/.test(rest));
		const what = undo || cmd === 'forfeit' ? '' : cmd === 'choose' ? rest : `${cmd} ${rest}`.trim();
		const t = tail === null || tail.trim() === '' ? null : TAIL.exec(tail);
		return { cmd, what, undo, rqid: t ? Number(t[1]) : null, suffix: t && t[2] !== undefined ? t[2] : null, tail, odd: tail !== null && tail.trim() !== '' && !t };
	}

	/** `<room>|<command>` as it goes to the socket -> {room, ...splitChoice(command)}, or null. */
	function splitSent(text) {
		const s = String(text ?? '');
		const bar = s.indexOf('|');
		if (bar < 0 || !/^battle-[a-z0-9-]+$/.test(s.slice(0, bar))) return null;
		const c = splitChoice(s.slice(bar + 1));
		return c && { room: s.slice(0, bar), ...c };
	}

	/** The one kind of message autoplay may write (the demo's Watch scene): a single move or switch in a battle room,
	 *  named as the reader names it, with no request id or a plain one. Anything else is refused. */
	function autoplayable(text) {
		const c = splitSent(text);
		return !!c && c.cmd === 'choose' && /^(move [a-z0-9]{1,30}|switch [^|\n,]{1,40})$/.test(c.what) && !c.odd && c.suffix === null;
	}

	globalThis.Gen3Choice = Object.freeze({ splitChoice, splitSent, autoplayable });
})();
