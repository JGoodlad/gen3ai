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
