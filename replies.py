"""Replies kept for a while, so that a phone can fetch the one it missed.

A phone that locks or switches apps drops its connection while the computer keeps working.
The page gives every request a ticket and asks for the reply again when it is back.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from threading import Condition, Timer, current_thread

KEEP_SECONDS = 15*60
KEEP_BYTES = 128*1024*1024  # the newest reply stays even when it is larger
WORKING = object()
_TICKET = re.compile(r'[0-9a-f-]{8,64}')
_lock = Condition()
_replies: OrderedDict[str, object] = OrderedDict()  # ticket → WORKING or (status, headers, body)
_timers: dict[str, Timer] = {}


def begin(ticket: str):
    """Note that a request is being worked on: (ticket, None), or ('', None) for something that is not a ticket.

    A browser may send a request again by itself when the connection breaks. That one waits
    for the work already going on and gets the same reply: ('', reply).
    """
    if not _TICKET.fullmatch(ticket):
        return '', None
    with _lock:
        while _replies.get(ticket) is WORKING:
            _lock.wait()
        if ticket in _replies:
            return '', _replies[ticket]
        _replies[ticket] = WORKING
    return ticket, None


def finish(ticket: str, status: int, headers: list[tuple[str, str]], body: bytes) -> None:
    timer = Timer(KEEP_SECONDS, _forget, (ticket,))
    timer.daemon = True
    with _lock:
        _replies[ticket] = status, headers, body
        _replies.move_to_end(ticket)
        size = 0
        for name, reply in reversed(list(_replies.items())):
            if reply is WORKING:
                continue
            size += len(reply[2])
            if size > KEEP_BYTES and name != ticket:
                del _replies[name]
                _timers.pop(name).cancel()
        _timers[ticket] = timer
        _lock.notify_all()
    timer.start()


def _forget(ticket: str) -> None:
    with _lock:
        if _timers.get(ticket) is current_thread():  # not of a later reply with the same ticket
            del _timers[ticket]
            _replies.pop(ticket, None)


def drop(ticket: str) -> None:
    """Forget a request that ended without a reply, so that nobody waits for one."""
    with _lock:
        if _replies.get(ticket) is WORKING:
            del _replies[ticket]
            _lock.notify_all()


def find(ticket: str):
    """WORKING, the reply, or None when this request never arrived or is too long ago."""
    with _lock:
        return _replies.get(ticket)
