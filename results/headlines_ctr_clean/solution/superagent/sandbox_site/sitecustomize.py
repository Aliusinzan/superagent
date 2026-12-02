"""Sandbox network guard (module 3.1). Imported at start-up by every Python process whose PYTHONPATH starts with
this folder (the executor puts it there). Active only with SA_SANDBOX=1: socket connections and name lookups are
refused unless they go to loopback (Windows uses loopback sockets internally, e.g. socket.socketpair)."""
import os

if os.environ.get("SA_SANDBOX") == "1":
    import ipaddress
    import socket

    _MSG = "network access blocked by the superagent sandbox"
    _LOCAL_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost", ""}

    def _is_local(host) -> bool:
        if isinstance(host, bytes):
            host = host.decode("ascii", "replace")
        if host is None:
            return True
        host = str(host).strip("[]").lower()
        if host in _LOCAL_NAMES:
            return True
        try:
            return ipaddress.ip_address(host.split("%")[0]).is_loopback
        except ValueError:
            return False

    def _check(address) -> None:
        if isinstance(address, tuple) and address:
            if not _is_local(address[0]):
                raise PermissionError(_MSG)
        elif not isinstance(address, (str, bytes)):  # AF_UNIX paths are local; anything else is refused
            raise PermissionError(_MSG)

    _connect, _connect_ex, _sendto = socket.socket.connect, socket.socket.connect_ex, socket.socket.sendto
    _getaddrinfo = socket.getaddrinfo

    def connect(self, address):
        _check(address)
        return _connect(self, address)

    def connect_ex(self, address):
        _check(address)
        return _connect_ex(self, address)

    def sendto(self, data, *args):
        _check(args[-1])
        return _sendto(self, data, *args)

    def getaddrinfo(host, *args, **kw):
        if not _is_local(host):
            raise socket.gaierror(socket.EAI_NONAME, _MSG)
        return _getaddrinfo(host, *args, **kw)

    socket.socket.connect, socket.socket.connect_ex, socket.socket.sendto = connect, connect_ex, sendto
    socket.getaddrinfo = getaddrinfo
