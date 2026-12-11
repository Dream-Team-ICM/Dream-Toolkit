"""tools/voila.py, the settings file of the Voila server (asked on 2026-12-10): a page stayed on its loading screen for ever
when zmq lost the signal announcing the kernel's answer. No kernel and no page here: the lost signal is made on purpose on
a real zmq connection, and Voila is asked whether it reads the file when launched from tools/, and from SomnoLens/
(voila.py there refers to it, asked on 2026-12-11)."""
import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest
import zmq
import zmq.asyncio
from jupyter_client.channels import AsyncZMQSocketChannel
from jupyter_client.session import Session
from traitlets.config.loader import PyFileConfigLoader

pytestmark = pytest.mark.quick

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / 'tools'


async def answer_received(signal_lost):
    """True when the answer of a 'kernel' reaches get_msg() within 4 s. signal_lost: the event loop stops listening to the
    socket while get_msg waits, so that nothing announces the answer (what zmq did by itself now and then)."""
    context = zmq.asyncio.Context()
    kernel, client = context.socket(zmq.ROUTER), context.socket(zmq.DEALER)
    try:
        port = kernel.bind_to_random_port('tcp://127.0.0.1')
        client.setsockopt(zmq.IDENTITY, b'page')
        client.connect(f'tcp://127.0.0.1:{port}')
        session = Session(key=b'test')
        channel = AsyncZMQSocketChannel(client, session)
        session.send(client, 'execute_request', {})                     # the kernel learns who asks
        await asyncio.wait_for(kernel.recv_multipart(), 4)
        waiting = asyncio.ensure_future(channel.get_msg())
        await asyncio.sleep(0.2)
        if signal_lost:
            asyncio.get_running_loop().remove_reader(client.FD)
        session.send(kernel, 'execute_reply', {}, ident=b'page')
        try:
            message = await asyncio.wait_for(waiting, 4)
        except asyncio.TimeoutError:
            return False
        return message['msg_type'] == 'execute_reply'
    finally:
        context.destroy(linger=0)


def test_an_answer_whose_signal_is_lost_is_still_read(monkeypatch):
    # put back at the end of the test, whatever tools/voila.py replaces
    monkeypatch.setattr(AsyncZMQSocketChannel, 'get_msg', AsyncZMQSocketChannel.get_msg)
    assert asyncio.run(answer_received(signal_lost=False))
    assert not asyncio.run(answer_received(signal_lost=True)), 'the signal is not lost: this test proves nothing'
    PyFileConfigLoader('voila.py', path=str(TOOLS)).load_config()       # how Voila reads it
    assert asyncio.run(answer_received(signal_lost=False))
    assert asyncio.run(answer_received(signal_lost=True))


@pytest.mark.parametrize('folder', [TOOLS, ROOT], ids=['tools', 'SomnoLens'])
def test_voila_reads_the_file_whatever_the_launch_folder(folder, tmp_path):
    """As the `voila` command: the folder is not on the import path (-P), or `import voila` would find the settings file."""
    code = ('from voila.app import Voila\n'
            'from jupyter_client.channels import AsyncZMQSocketChannel as Channel\n'
            'before = Channel.get_msg\n'
            'app = Voila()\n'
            'app.initialize(["--no-browser"])\n'
            'print("REPLACED" if Channel.get_msg is not before else "UNCHANGED", app.loaded_config_files)\n')
    env = {**os.environ, 'JUPYTER_CONFIG_DIR': str(tmp_path)}            # not the user's own Voila settings
    done = subprocess.run([sys.executable, '-P', '-c', code], cwd=folder, env=env, capture_output=True, text=True,
                          encoding='utf-8', errors='replace', timeout=120)
    assert 'REPLACED' in done.stdout, done.stdout + done.stderr
    assert 'Exception while loading config file' not in done.stderr, done.stderr
