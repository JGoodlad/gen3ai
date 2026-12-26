// THE ONE PLACE in this add-on that presses a control of the Showdown client.
//
// Everything else informs. The socket stays closed to the add-on (`hook.js`): nothing here, or anywhere, sends a choice,
// a forfeit or any other message. What this file may do is press, ONCE, a button that the client itself drew, in the
// place where the person could have pressed it themselves:
//   - only on a click the person made (`event.isTrusted`: a script's click does nothing),
//   - only after looking again that the button is still the one it was taken for, there and enabled,
//   - never twice for one click, and never for a second click while the first is being dealt with.
// Today there is one such button: the client's own "Forfeit" in its own forfeit popup. When that popup opens for a
// battle the person is playing, one more button is added below the client's own row, "Forfeit, mark inconclusive". It
// first has the mark stored (the turn and the win estimate; `core.js` `actions.leave`), and only when that is done
// presses the popup's own Forfeit, so that what happens next is exactly what the client does for its own button.
// The client's own buttons are not touched: its Forfeit is a plain forfeit, and closing the popup saves nothing.
//
// A popup that is not recognised with certainty, or whose battle cannot be told with certainty, gets nothing added.
(() => {
	const SURE = 'Forfeiting makes you lose the battle. Are you sure?';
	const LABEL = 'Forfeit, mark inconclusive';
	const OURS = 'data-gen3ai';
	const text = (e) => String(e?.textContent || '').replace(/\s+/g, ' ').trim();
	const all = (e, sel) => [...e.querySelectorAll(sel)].filter((x) => !x.closest(`[${OURS}]`));     // never our own row
	const pressed = new WeakSet();

	/**
	 * The client's own forfeit popup, recognised with certainty, or null. Both public clients are known by their own
	 * source: the older one draws a form with "Close after forfeiting" and one submit button; the newer one two buttons
	 * that carry their command. Anything that differs in any of these is not taken for it.
	 * -> {el, forfeit: its own Forfeit button, row: the paragraph that holds its buttons, client: 'older' | 'newer'}
	 */
	function forfeitPopup(el) {
		if (!el || !el.isConnected) return null;
		const says = all(el, 'p').some((p) => text(p) === SURE);
		if (!says) return null;
		const forms = all(el, 'form');
		if (forms.length === 1) {
			const form = forms[0];
			const submits = all(form, 'button[type=submit]');
			if (submits.length !== 1 || text(submits[0]) !== 'Forfeit' || submits[0].disabled) return null;
			if (all(form, 'input[name=closeroom]').length !== 1 || all(form, 'button[name=close]').length !== 1) return null;
			return { el, forfeit: submits[0], row: submits[0].parentElement, client: 'older' };
		}
		if (forms.length) return null;
		const plain = all(el, 'button[data-cmd="/closeand /inopener /forfeit"]');
		const andClose = all(el, 'button[data-cmd="/closeand /inopener /closeand /forfeit"]');
		if (plain.length !== 1 || andClose.length !== 1 || text(plain[0]) !== 'Forfeit' || plain[0].disabled || !all(el, 'button[data-cmd="/close"]').length) return null;
		return { el, forfeit: plain[0], row: plain[0].parentElement, client: 'newer' };
	}

	/** Press a control of the client's: on the person's own click, once, and only while it is there and enabled. */
	function press(button, ev) {
		if (!ev || ev.isTrusted !== true) return false;
		if (!button || !button.isConnected || button.disabled || pressed.has(button)) return false;
		pressed.add(button);
		button.click();
		return true;
	}

	class ForfeitOption {
		/**
		 * rooms   () => the ids of the battles the person is PLAYING on this page now
		 * store   async (room) => true once the mark's intent is stored for that battle; false when it could not be
		 * doc     the page's document; now: a clock (tests)
		 */
		constructor({ rooms, store, doc = document, now = () => Date.now() }) {
			Object.assign(this, { rooms, store, doc, now });
			this.of = new WeakMap();           // popup element -> the battle it belongs to
			this.busy = new WeakSet();         // popups whose option was clicked and is being dealt with
			this.closed = null;                // {room, at}: the battle whose tab's own close button the person clicked last
		}

		start() {
			// which battle a popup belongs to, when more than one is being played: the one whose own tab was just closed by hand
			this.doc.addEventListener('click', (ev) => this.sawClick(ev), true);
			new MutationObserver(() => this.scan()).observe(this.doc.documentElement, { childList: true, subtree: true });
			this.scan();
		}

		sawClick(ev) {
			if (ev.isTrusted !== true) return;
			const b = ev.target?.closest?.('button[name=closeRoom]');
			const room = b?.getAttribute('value') || '';
			if (/^battle-[a-z0-9-]+$/.test(room)) this.closed = { room, at: this.now() };
		}

		scan() {
			for (const el of this.doc.querySelectorAll('.ps-popup')) this.offer(el);
		}

		/** The battle this popup is about, when that is certain: the only one being played, or the one whose tab was just
		 *  closed by hand. Otherwise null, and nothing is added. */
		roomOf(el) {
			if (this.of.has(el)) return this.of.get(el);
			const mine = this.rooms();
			const room = mine.length === 1 ? mine[0] : mine.length > 1 && this.closed && this.now() - this.closed.at < 3000 && mine.includes(this.closed.room) ? this.closed.room : null;
			if (room) this.of.set(el, room);
			return room;
		}

		offer(el) {
			const pop = forfeitPopup(el);
			if (!pop || el.querySelector(`[${OURS}=leave]`)) return;
			if (!this.roomOf(el)) return;
			const d = this.doc;
			const row = d.createElement('p');
			row.setAttribute(OURS, 'leave');
			row.style.cssText = 'margin:12px 0 0;padding:9px 0 0;border-top:1px dashed #999';
			const button = d.createElement('button');
			button.setAttribute('type', 'button');          // (never a submit: the client's form is the client's)
			button.className = 'button';
			button.style.cssText = 'border-style:dashed';
			button.textContent = LABEL;
			const note = d.createElement('small');
			note.style.cssText = 'display:block;margin-top:4px;color:#777';
			note.textContent = 'gen3ai: forfeits exactly as Showdown\'s own "Forfeit" above does, and saves this game as inconclusive (neither a win nor a loss).';
			row.append(button, note);
			button.addEventListener('click', (ev) => this.click(ev, el, button, note));
			pop.row.parentElement.insertBefore(row, pop.row.nextSibling);
		}

		async click(ev, el, button, note) {
			if (ev.isTrusted !== true || this.busy.has(el)) return;
			this.busy.add(el);
			button.disabled = true;
			const say = (words, again) => {
				note.textContent = words;
				note.style.color = '#b00';
				if (again) {
					this.busy.delete(el);
					button.disabled = false;
				}
			};
			const room = this.of.get(el);
			if (!room || !this.rooms().includes(room)) {
				say('gen3ai: this is not a battle you are playing now. Nothing was saved and nothing was pressed.', false);
				return;
			}
			let stored = false;
			try {
				stored = (await this.store(room)) === true;
			} catch { /* not stored */ }
			if (!stored) {
				say('gen3ai: the mark could not be saved, so nothing was pressed. Showdown\'s own Forfeit above works as always.', true);
				return;
			}
			// looked at again, now: it must still be that popup, with its own Forfeit there and enabled
			const pop = forfeitPopup(el);
			if (!pop || !press(pop.forfeit, ev)) say('gen3ai: the mark is saved, but this popup changed. Press Showdown\'s own Forfeit yourself.', false);
		}
	}

	globalThis.Gen3Press = { forfeitPopup, press, ForfeitOption, LABEL };
})();
