# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Why fence_remote_engine has to work for a same-node peer that writes over XGMI.

A peer that is stopped with writes left goes on writing when it resumes: deregistering the
memory does not take away its mapping, so a target that has reused the buffer gets it
overwritten. The target therefore needs a fence that turns ok, also when the peer was killed.
"""
import os
import signal
import time

import pytest
import torch

from mori.io import (
    BackendType,
    EngineDesc,
    IOEngine,
    IOEngineConfig,
    MemoryDesc,
    XgmiBackendConfig,
)

SIZE = 256 << 20
WRITTEN, REUSED = 0xA5, 0x11


def _engine(key):
    engine = IOEngine(key=key, config=IOEngineConfig(host="", port=0))
    engine.create_backend(BackendType.XGMI, XgmiBackendConfig())
    return engine


def _writer(conn, target_desc, target_mem):
    """The peer, e.g. a prefill: always has writes into the target's buffer left to do."""
    engine = _engine("writer")
    src = torch.full((SIZE,), WRITTEN, dtype=torch.uint8, device="cuda:0")
    torch.cuda.synchronize(0)
    src_mem = engine.register_torch_tensor(src)
    dst_mem = MemoryDesc.unpack(target_mem)
    engine.register_remote_engine(EngineDesc.unpack(target_desc))
    conn.send(engine.get_engine_desc().pack())
    writes = []
    while True:
        while len(writes) < 16:
            uid = engine.allocate_transfer_uid()
            writes.append(engine.write(src_mem, 0, dst_mem, 0, SIZE, uid))
        status = writes.pop(0)
        while status.InProgress():
            pass


def _wait_until(condition, seconds):
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def _reuse(dst):
    dst.fill_(REUSED)
    torch.cuda.synchronize(1)


def _overwritten(dst):
    return int((dst != REUSED).sum())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 GPUs")
@pytest.mark.parametrize(
    "sig", [signal.SIGSTOP, signal.SIGKILL], ids=["stalled", "killed"]
)
def test_buffer_of_a_stalled_or_dead_xgmi_peer_can_be_reused(sig):
    ctx = torch.multiprocessing.get_context("spawn")
    target = _engine("target")
    dst = torch.zeros(SIZE, dtype=torch.uint8, device="cuda:1")
    torch.cuda.synchronize(1)
    dst_mem = target.register_torch_tensor(dst)
    conn, child_conn = ctx.Pipe()
    peer = ctx.Process(
        target=_writer,
        args=(child_conn, target.get_engine_desc().pack(), dst_mem.pack()),
        daemon=True,
    )
    peer.start()
    try:
        assert conn.poll(120), "the peer did not come up"
        target.register_remote_engine(EngineDesc.unpack(conn.recv()))
        assert _wait_until(lambda: bool((dst == WRITTEN).any()), 60), "no write landed"

        # The hazard, with or without the fix: no fence, so the peer's writes land late.
        os.kill(peer.pid, signal.SIGSTOP)
        time.sleep(1)  # what the GPU already has runs to its end
        target.deregister_memory(dst_mem)
        _reuse(dst)
        time.sleep(1)
        assert not _overwritten(dst), "the peer writes although it is stopped"
        os.kill(peer.pid, signal.SIGCONT)
        assert _wait_until(
            lambda: _overwritten(dst), 10
        ), "no late write: shows nothing"

        # What the target needs: a fence that turns ok, after which nothing lands.
        os.kill(peer.pid, sig)
        results = [target.fence_remote_engine("writer")]
        if sig == signal.SIGSTOP and not results[0].ok:
            os.kill(peer.pid, signal.SIGCONT)  # it had a copy in flight

        def fenced():
            results.append(target.fence_remote_engine("writer"))
            return results[-1].ok

        assert results[0].ok or _wait_until(fenced, 20), (
            f"the target can never reuse its buffer: {len(results)} fences in 20 s, "
            f"none ok (endpoints_failed={results[-1].endpoints_failed}): "
            f"{results[-1].message}"
        )
        _reuse(dst)
        if sig == signal.SIGSTOP:
            os.kill(peer.pid, signal.SIGCONT)
        time.sleep(1)
        assert not _overwritten(dst), "a write landed after the fence was ok"
    finally:
        peer.kill()
        peer.join()
