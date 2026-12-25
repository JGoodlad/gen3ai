// Runs right after the client's own config: this page talks to the box it came from, and to nothing else.
Config.testclient = true;      // the client's own mode for "a page that is not the public site": no login frames
Config.server = { id: 'gen3ai-demo', host: location.hostname, port: window.GEN3AI_DEMO.server_port, registered: false };
Config.routes.client = `${location.host}/ps`;     // sprites, sounds and data
Config.roomsFirstOpenScript = function () {};
window.ramp = { que: [] };
window.ga = function () {};
