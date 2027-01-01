"""The transport forwards one bounded request at a time to this phone."""
import socket,sys
with socket.socket(socket.AF_UNIX) as s:
    s.settimeout(420)
    s.connect('/tmp/awchecks28.sock')
    r=s.makefile('rb')
    for req in sys.stdin.buffer:
        assert len(req)<131072
        s.sendall(req)
        ans=r.readline(33000000)
        if not ans.endswith(b'\n'):raise EOFError()
        sys.stdout.buffer.write(ans);sys.stdout.buffer.flush()
