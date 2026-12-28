import socket
import threading
import unittest

import app


class StrictJsonTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(app.strict_json(b'{"a": [1, 2.5, "x"]}'), {"a": [1, 2.5, "x"]})

    def test_rejects_bad_input(self):
        cases = [
            b'{"a": 1, "a": 2}',
            b'{"o": {"a": 1, "a": 2}}',
            b'{"a": NaN}',
            b'[Infinity]',
            b'[-Infinity]',
            b'[1e999]',
            b'\xff\xfe',
            b'[' * 1000 + b']' * 1000,
            b'{',
        ]
        for raw in cases:
            with self.subTest(raw=raw[:20]):
                with self.assertRaises(ValueError):
                    app.strict_json(raw)


class ConnectionLimitTests(unittest.TestCase):
    def setUp(self):
        self.socks = []
        self.srv = app.make_server(port=0)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(
            target=self.srv.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self.thread.start()

    def tearDown(self):
        for s in self.socks:
            try:
                s.close()
            except OSError:
                pass
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(5)

    def _connect(self):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=3)
        self.socks.append(s)
        return s

    def test_ninth_connection_gets_503(self):
        # connect() returns once the kernel queues the connection, and the
        # accept queue is FIFO. The server accepts and takes a slot for each
        # of the first 8 before it accepts the 9th, so the order is fixed.
        for _ in range(8):
            s = self._connect()
            # Incomplete headers: no terminating blank line.
            s.sendall(b"POST / HTTP/1.1\r\nHost: localhost\r\n")
        extra = self._connect()
        data = b""
        while True:
            chunk = extra.recv(4096)
            if not chunk:
                break
            data += chunk
        self.assertTrue(data.startswith(b"HTTP/1.1 503"), data)


if __name__ == "__main__":
    unittest.main()
