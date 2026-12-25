// The service worker only makes sure the add-on's one background page exists; every bit of state lives there, because
// Chrome stops a service worker after 30 idle seconds and a battle outlasts that.
let making = null;
async function ensure() {
	const have = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] });
	if (have.length) return;
	making ??= chrome.offscreen.createDocument({
		url: 'core.html', reasons: ['WORKERS'], justification: 'Reads the battle and runs the network while a battle is open.',
	}).finally(() => {
		making = null;
	});
	await making;
}
chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
	if (msg !== 'ensure-core') return false;
	ensure().then(() => reply({ ok: true }), (e) => reply({ ok: false, error: String(e) }));
	return true;
});
// The Mac's update helper asks whether a battle is open before it reloads the add-on. It is the ONLY outside sender
// answered, to the ONE question {t: 'battles'}, with two values and nothing else: no name, room or token. With no core
// running there is no answer (the helper then goes by the tabs' addresses). Every other message and sender is left
// alone, unanswered, for any other listener.
const UPDATE_HELPER = 'appegkhdoodcdmbimiekkkeejdbfegak';
chrome.runtime.onMessageExternal.addListener((msg, sender, reply) => {
	if (sender?.id !== UPDATE_HELPER || !msg || typeof msg !== 'object' || msg.t !== 'battles' || Object.keys(msg).length !== 1) return false;
	(async () => {
		const have = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] });
		if (!have.length) return;
		const r = await chrome.runtime.sendMessage({ t: 'battles?' });
		if (r && Number.isInteger(r.live) && r.live >= 0 && typeof r.saved === 'boolean') reply({ live: r.live, saved: r.saved });
	})().catch(() => {});
	return true;
});
chrome.action.onClicked.addListener(() => chrome.runtime.openOptionsPage());
chrome.runtime.onInstalled.addListener(({ reason }) => {
	ensure();
	if (reason === 'install') openSettingsOnce();
});
/** Chrome's openOptionsPage RELOADS a settings tab that is already open, and with it whatever was being typed there. */
async function openSettingsOnce() {
	const open = await chrome.runtime.getContexts({ contextTypes: ['TAB'], documentUrls: [chrome.runtime.getURL('options.html')] });
	if (!open.length) chrome.runtime.openOptionsPage();
}
chrome.runtime.onStartup.addListener(ensure);
