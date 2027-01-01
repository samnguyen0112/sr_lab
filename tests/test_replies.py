"""Replies that a phone can fetch again after it lost its connection."""
from io import BytesIO
from threading import Event, Thread
import unittest
from unittest.mock import patch
from uuid import uuid4
import weakref

import numpy as np
from PIL import Image

from srlab.core import runtime
from srlab.server import app as server
from srlab.server.app import app
from srlab.server import replies

PAGE = 'https://laptop.tail1234.ts.net'


def photo():
    f = BytesIO()
    Image.fromarray(np.random.default_rng(3).integers(0, 256, (40, 60, 3), np.uint8)).save(f, 'PNG')
    return f.getvalue()


def send(ticket, client=None, **fields):
    data = {'image': (BytesIO(photo()), 'a.png'), 'method': 'photo', **fields}
    return (client or app.test_client()).post('/api/restore', data=data, base_url=PAGE, headers={'X-Ticket': ticket})


def fetch(ticket):
    return app.test_client().get('/api/reply/'+ticket, base_url=PAGE)


class ReplyTests(unittest.TestCase):
    def setUp(self):
        replies._replies.clear()
        self.addCleanup(replies._replies.clear)
        self.ticket = str(uuid4())

    def test_the_missed_reply_is_the_same_as_the_first(self):
        first = send(self.ticket)
        again = fetch(self.ticket)
        self.assertEqual((again.status_code, again.data, again.mimetype), (200, first.data, 'image/png'))
        for name in ('X-Elapsed-Ms', 'X-Applied-Method', 'X-Applied-Strength', 'X-Changed'):
            self.assertEqual(again.headers[name], first.headers[name])
        self.assertEqual(again.headers.getlist('X-Frame-Options'), ['DENY'])
        self.assertEqual(again.headers['Cache-Control'], 'no-store')

    def test_errors_are_kept_too(self):
        first = send(self.ticket, method='khong-co')
        again = fetch(self.ticket)
        self.assertEqual((first.status_code, again.status_code, again.json), (400, 400, first.json))

    def test_says_when_it_is_still_working(self):
        started, go = Event(), Event()
        real = server.restore_image

        def slow(*args, **kwargs):
            started.set()
            go.wait(20)
            return real(*args, **kwargs)
        with patch.object(server, 'restore_image', slow):
            worker = Thread(target=send, args=(self.ticket,))
            worker.start()
            self.assertTrue(started.wait(20))
            self.assertEqual(fetch(self.ticket).status_code, 202)
            go.set()
            worker.join(20)
        self.assertEqual(fetch(self.ticket).status_code, 200)

    def test_the_same_request_sent_twice_is_worked_on_once(self):
        started, go, runs, first, dups = Event(), Event(), [], [], []
        real = server.restore_image

        def slow(*args, **kwargs):
            runs.append(1)
            started.set()
            go.wait(20)
            return real(*args, **kwargs)
        with patch.object(server, 'restore_image', slow):
            worker = Thread(target=lambda: first.append(send(self.ticket)))
            worker.start()
            try:
                self.assertTrue(started.wait(20))
                for _ in range(2):
                    got = []
                    dup = Thread(target=lambda g=got: g.append(send(self.ticket)))
                    dups.append(dup)
                    dup.start()
                    dup.join(2)
                    self.assertFalse(dup.is_alive(), 'duplicate request must return 202 at once')
                    self.assertEqual((got[0].status_code, got[0].data), (202, b''))
                    self.assertIs(replies.find(self.ticket), replies.WORKING)
            finally:
                go.set()
                worker.join(20)
                for dup in dups:
                    dup.join(20)
        self.assertEqual((len(runs), first[0].status_code), (1, 200))
        again = send(self.ticket)
        fetched = fetch(self.ticket)
        self.assertEqual((again.status_code, again.data), (200, first[0].data))
        self.assertEqual((fetched.status_code, fetched.data), (200, first[0].data))

    def test_unknown_or_missing_tickets_keep_nothing(self):
        self.assertEqual(fetch(str(uuid4())).status_code, 404)
        for ticket in ('', 'x'*36, 'a'*65, '../../secret'):
            self.assertEqual(send(ticket).status_code, 200)
        self.assertFalse(replies._replies)

    def test_requests_of_other_pages_are_not_noted(self):
        reply = app.test_client().post('/api/restore', base_url=PAGE, headers={'X-Ticket': self.ticket, 'Origin': 'https://evil.example'})
        self.assertEqual(reply.status_code, 403)
        self.assertEqual(fetch(self.ticket).status_code, 404)

    def test_old_replies_make_room_and_the_newest_always_stays(self):
        with patch.object(replies, 'KEEP_BYTES', 100):
            for name, size in (('aaaaaaaa', 60), ('bbbbbbbb', 60), ('cccccccc', 30)):
                replies.begin(name)
                replies.finish(name, 200, [], b'0'*size)
            self.assertIsNone(replies.find('aaaaaaaa'))
            self.assertIsNotNone(replies.find('bbbbbbbb'))
            working, _ = replies.begin('dddddddd')
            replies.begin('eeeeeeee')
            replies.finish('eeeeeeee', 200, [], b'0'*500)
            self.assertEqual(list(replies._replies), ['dddddddd', 'eeeeeeee'])
            self.assertIs(replies.find(working), replies.WORKING)

    def test_a_reply_that_made_room_leaves_the_memory(self):
        class Headers(list):  # unlike bytes, these can be watched
            pass
        old = Headers()
        gone = weakref.ref(old)
        with patch.object(replies, 'KEEP_BYTES', 100):
            replies.begin('aaaaaaaa')
            replies.finish('aaaaaaaa', 200, old, b'0'*60)
            del old
            self.assertIsNotNone(gone())
            replies.begin('bbbbbbbb')
            replies.finish('bbbbbbbb', 200, [], b'0'*60)
            for _ in range(100):
                if gone() is None:
                    break
                Event().wait(.05)
        self.assertIsNone(gone())

    def test_nobody_waits_for_a_reply_that_never_came(self):
        with patch.object(replies, 'finish', side_effect=MemoryError), self.assertLogs(app.logger, 'ERROR'):
            try:
                send(self.ticket)
            except MemoryError:
                pass
        self.assertIsNone(replies.find(self.ticket))

    def test_the_computer_stays_awake_while_it_works_on_a_photo(self):
        said, real = [], server.restore_image

        def noted(*args, **kwargs):
            said.append('work')
            return real(*args, **kwargs)
        with patch.object(runtime, 'stay_awake', said.append), patch.object(server, 'restore_image', noted):
            self.assertEqual(send(self.ticket).status_code, 200)
            self.assertEqual(said, [True, 'work', False])
            said.clear()
            with patch.object(server, 'restore_image', side_effect=ValueError('Ảnh này không xử lý được.')):
                self.assertEqual(send(str(uuid4())).status_code, 400)
            self.assertEqual(said, [True, False])

    def test_asking_for_a_reply_without_its_photo(self):
        # The page looks this way whether a finished result is still there (resume.js).
        send(self.ticket)
        ask = lambda ticket: app.test_client().head('/api/reply/'+ticket, base_url=PAGE)
        self.assertEqual((ask(self.ticket).status_code, ask(self.ticket).data), (200, b''))
        self.assertEqual(ask(str(uuid4())).status_code, 404)

    def test_the_page_loads_what_brings_a_run_back(self):
        client = app.test_client()
        self.assertIn('src="/resume.js"', client.get('/').get_data(as_text=True))
        with client.get('/resume.js') as reply:
            self.assertEqual((reply.status_code, reply.mimetype), (200, 'text/javascript'))

    def test_forgotten_after_a_while(self):
        with patch.object(replies, 'KEEP_SECONDS', .05):
            send(self.ticket)
            for _ in range(100):
                if replies.find(self.ticket) is None:
                    break
                Event().wait(.05)
        self.assertEqual(fetch(self.ticket).status_code, 404)


if __name__ == '__main__':
    unittest.main()
