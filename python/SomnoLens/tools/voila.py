"""Settings file of the Voila server: the `voila` command reads it by itself when it is launched from this folder (tools/).

Without it, a page sometimes stays on its loading screen for ever (6 loads of 40 measured on 2026-12-10, on Windows). Its
kernel has run the cell and its answer has reached the server, but the signal of zmq that should wake the server up is
lost, and the server waits for it without a time limit. Here the server also looks for the answer by itself every 2 s: a
lost signal costs 2 s at most, and a cell can still take as long as it needs.

Not a module of the toolkit: no page imports it. Launch with `voila`, not with `python -m voila`, which would run this
file instead of the Voila package."""
from jupyter_client.channels import AsyncZMQSocketChannel

REPOLL_MS = 2000

get_msg_once = AsyncZMQSocketChannel.get_msg


async def get_msg(self, timeout=None):
    """The next message of a kernel. With a time limit: unchanged. Without one: look again every REPOLL_MS."""
    if timeout is not None:
        return await get_msg_once(self, timeout)
    while not await self.socket.poll(REPOLL_MS):      # poll reads the real state of the socket when its time is up
        pass
    return await self._recv()


AsyncZMQSocketChannel.get_msg = get_msg
