// Runs after the client's code and before its app starts: nobody is logged in here and no setting is kept elsewhere, so
// the client's questions to the public site (who is logged in, its news, its colours) are not asked.
Storage.whenAppLoaded(() => {
	$.get = $.post = () => undefined;
});
User.prototype.receiveChallstr = function (challstr) {
	this.challstr = challstr;
};
