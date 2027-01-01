"""pytest plugin of our test step for `mailman`. The task's tests open mail connections without a time limit, so a mail server that accepts a connection and never answers blocks them for ever and no grade is written.
600 s without any answer now ends that one connection with an error, so the test FAILS by its own code. 600 s = the longest wait in RFC 5321 4.5.3.2 (end of DATA). Test files, task limits and passing runs (32-40 s) are not changed."""
import os, socket
socket.setdefaulttimeout(float(os.environ.get("PLTEST_SOCKET_SECONDS", "600")))
