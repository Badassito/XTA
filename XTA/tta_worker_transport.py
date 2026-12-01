"""Worker-side endpoint for native prepared inference and its scientific results."""
from __future__ import annotations

import os
import socket
import threading
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler

from .native_scheduler import Lease, _MAX_PAYLOAD, recv_dispatch, send_receipt
from .native_detector_handles import close_received_handles, install_detector_handles


class DetectorActorTransportError(OSError):
    """A receipt stream is unusable after a send failure."""


class DetectorActorResultError(RuntimeError):
    """The actor already reported that its scientific result failed validation."""


@dataclass
class _ActorTask:
    lease: Lease
    received: dict[int, int]
    materialized: bool
    computed: bool = False
    finalized: bool = False


class DetectorActorPort:
    """One process owns the socket. Deferred publishers may finish on other threads."""

    def __init__(self, stream, control_results):
        self.stream = stream
        self.control_results = control_results
        self.lock = threading.Lock()
        self.leases = {}
        self.controls = {}
        self._send_failed = False

    def _close_stream_locked(self):
        if self._send_failed:
            return
        self._send_failed = True
        try:
            self.stream.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        for entry in self.leases.values():
            close_received_handles(entry.received)
        self.leases.clear()
        self.controls.clear()

    def _require_stream_locked(self):
        if self._send_failed:
            raise DetectorActorTransportError('Detector receipt stream is closed')

    def _send_locked(self, lease, kind, **kwargs):
        self._require_stream_locked()
        try:
            send_receipt(self.stream, lease, kind, **kwargs)
        except OSError as exc:
            self._close_stream_locked()
            raise DetectorActorTransportError('Detector receipt stream send failed') from exc

    def get(self):
        received = {}
        try:
            lease, payload = recv_dispatch(self.stream, received_handles=received)
        except EOFError:
            return None
        try:
            message = ForkingPickler.loads(payload)
            if lease is not None and lease.control:
                with self.lock:
                    self._require_stream_locked()
                    self.controls[message['task_id']] = lease
            elif lease is not None:
                if lease.pid != os.getpid() or message['task_id'] != lease.task_id:
                    raise RuntimeError('Native inference envelope and worker descriptor disagree')
                with self.lock:
                    self._require_stream_locked()
                    if lease.task_id in self.leases:
                        raise RuntimeError(f'Actor received overlapping lease for task {lease.task_id}')
                    self.leases[lease.task_id] = _ActorTask(
                        lease, received, not received and '_detector_handle_table' not in message)
            return message
        except BaseException as exc:
            close_received_handles(received)
            if lease is not None:
                with self.lock:
                    if lease.control:
                        # No valid control message exists to acknowledge.
                        self._close_stream_locked()
                    else:
                        try:
                            self._send_locked(lease, 'failed', reason=str(exc))
                        except DetectorActorTransportError:
                            pass
            raise

    def materialize(self, task, persistent_sources):
        with self.lock:
            self._require_stream_locked()
            entry = self.leases[task['task_id']]
            # Installation owns these descriptors while the send side may
            # independently close the stream and discard pending leases.
            received, entry.received = entry.received, {}
        transient = install_detector_handles(task, persistent_sources, received)
        with self.lock:
            entry.materialized = True
        return transient

    def installed(self, task_id):
        with self.lock:
            self._require_stream_locked()
            entry = self.leases[task_id]
            if not entry.materialized:
                raise RuntimeError('Worker cannot acknowledge uninstalled detector mappings')
            self._send_locked(entry.lease, 'installed')

    def compute_done(self, task_id):
        with self.lock:
            self._require_stream_locked()
            entry = self.leases[task_id]
            self._send_locked(entry.lease, 'compute')
            entry.computed = True
            if entry.finalized:
                del self.leases[task_id]

    def put(self, message):
        event = message['type']
        task_id = message.get('task_id')
        if event == 'compute_released':
            self.compute_done(task_id)
            return
        if event != 'result' and not (event == 'fatal' and task_id is not None):
            message = dict(message, worker_pid=os.getpid())
            with self.lock:
                self._require_stream_locked()
                control = self.controls.get(task_id)
                if control is not None:
                    self._send_locked(control, 'control',
                                      payload=bytes(ForkingPickler.dumps(message)))
                    del self.controls[task_id]
                else:
                    self.control_results.put(message)
            return
        with self.lock:
            self._require_stream_locked()
            lease = self.leases[task_id].lease
        try:
            cpu = lease.worker_id >= 2**32
            index = message.get('cpu_index' if cpu else 'gpu_index')
            if (message.get('worker_kind', 'gpu') != ('cpu' if cpu else 'gpu')
                    or type(index) is not int or index != lease.worker_id - (2**32 if cpu else 0)
                    or (event == 'result' and type(message.get('ok')) is not bool)):
                raise RuntimeError('Worker result identity conflicts with its native actor lease')
            payload = bytes(ForkingPickler.dumps(message)) if message.get('ok') else None
            if payload is not None and len(payload) > _MAX_PAYLOAD:
                raise ValueError('Worker result exceeds the detector transport limit')
        except Exception as exc:
            with self.lock:
                self._require_stream_locked()
                entry = self.leases.pop(task_id)
                close_received_handles(entry.received)
                self._send_locked(entry.lease, 'failed', reason=str(exc))
            raise DetectorActorResultError(str(exc)) from exc
        with self.lock:
            self._require_stream_locked()
            entry = self.leases[task_id]
            if payload is None:
                close_received_handles(entry.received)
                reason = f'{message.get("error")}\n{message.get("traceback", "")}'
                del self.leases[task_id]
                self._send_locked(entry.lease, 'failed', reason=reason)
                return
            self._send_locked(entry.lease, 'final', payload=payload)
            entry.finalized = True
            if entry.computed:
                del self.leases[task_id]
