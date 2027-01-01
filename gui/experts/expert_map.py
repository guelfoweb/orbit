"""Qwen4 CPU router observations and bounded residency. Never stores text."""
from __future__ import annotations

import contextlib
import ctypes as c
from pathlib import Path
import threading
import time
import uuid

from .expert_history import History
from .expert_residency import TRIM_STEPS


class ExpertMap:
    def __init__(self, admission, model):
        meta = dict(admission.metadata)
        self.model = admission.model_name
        self.identity = admission.artifact_set_sha256
        self.layers = int(meta['qwen4exp.block_count']) - int(meta.get('qwen4exp.nextn_predict_layers', 0))
        self.experts = int(meta['qwen4exp.expert_count'])
        self.k = int(meta['qwen4exp.expert_used_count'])
        self.history = History(self.layers, self.experts, self.k)
        self.lock = threading.Lock()
        self.enabled = False
        self.status = "idle"
        self.run_id = None
        self.started = self.elapsed = 0.0
        self._lib = lib = c.CDLL(str(Path(__file__).parent / 'vendor/lib/liborbit-expert-map.so'))
        ptr = c.c_void_p
        lib.orbit_map_new.argtypes = [c.c_int, c.c_int, c.c_int]
        lib.orbit_map_new.restype = ptr
        for fn, args in ((lib.orbit_map_free, [ptr]), (lib.orbit_map_phase, [ptr, c.c_int]),
                         (lib.orbit_map_reset, [ptr])):
            fn.argtypes = args
            fn.restype = None
        lib.orbit_map_copy.argtypes = [ptr, c.POINTER(c.c_uint32), c.c_size_t]
        lib.orbit_map_copy.restype = c.c_int
        listener = c.CFUNCTYPE(None, c.c_int, c.c_int, c.POINTER(c.c_uint16), c.c_int,
                               c.POINTER(c.c_uint16), c.c_int, c.POINTER(c.c_uint32))
        lib.orbit_map_listener_v4.argtypes = [ptr, listener]
        lib.orbit_map_listener_v4.restype = None
        self.handle = lib.orbit_map_new(self.layers, self.experts, self.k)
        if not self.handle:
            raise ValueError("Invalid expert map dimensions or allocation failure")

        from .expert_residency import Residency
        self.residency = None
        self.problem = ''
        try:
            self.residency = Residency(model, lib, self.identity, self.layers, self.experts, self.k)
            self._routed = listener(self.residency.routed)
            lib.orbit_map_listener_v4(self.handle, self._routed)
        except (ValueError, OSError, AttributeError, RuntimeError) as exc:
            self.problem = str(exc)

    def update(self, payload):
        if set(payload) == {'enabled'}:
            self.enable(payload['enabled'])
            return
        with self.lock:
            if not self.residency or self.status == 'running':
                raise ValueError("Expert selection requires an idle CPU model")
            if payload.get('artifact_set_sha256') != self.identity:
                raise ValueError("The loaded model has changed")
            if payload.get('action') == 'suggest':
                if payload.get('run_id') != self.run_id:
                    raise ValueError("Trace changed. Refresh the selection.")
                from .expert_residency import MAX_MIB, MIB, down, up
                budget = payload.get('budget_mib')
                if type(budget) is not int or not 1 <= budget <= MAX_MIB:
                    raise ValueError(f"Choose a budget from 1 to {MAX_MIB} MiB")
                costs = [sum(up(a+(e+1)*s)-down(a+e*s) for a,s in group)
                         for group in self.residency.groups for e in range(self.experts)]
                proposal = self.history.recommend(payload.get('phase'), costs, budget*MIB)
                return dict(available=True, suggestion=proposal, artifact_set_sha256=self.identity,
                            run_id=self.run_id)
            if payload.get('action') == 'forget':
                self.history.runs.clear()
            elif payload.get('action') == 'mode':
                if set(payload) != {'action', 'artifact_set_sha256', 'mode'}:
                    raise ValueError("Only a profile mode and model identity are accepted")
                if payload['mode'] not in self.residency.store.modes():
                    raise ValueError("Unsupported expert mode for this model")
                self.residency.select_mode(payload['mode'])
            elif payload.get('action') == 'clear':
                self.residency.release(forget=True)
            elif payload.get('action') == 'apply':
                # Another client can change modes while the editor is open.
                if self.residency.profile_mode != 'custom':
                    raise ValueError("Choose Custom before editing expert memory")
                if 'run_id' in payload and self.run_id != payload['run_id']:
                    raise ValueError("Trace changed. Check the selection before saving.")
                self.residency.apply(payload)
            else:
                raise ValueError("Unknown profile action")

    def install(self, params):
        if params.cb_eval:
            raise ValueError("The evaluation slot is already in use")
        params.cb_eval = c.cast(self._lib.orbit_map_eval, c.c_void_p)
        params.cb_eval_user_data = self.handle

    def close(self):
        with self.lock:
            if self.handle and self.residency:
                self.residency.release()
            if self.handle:
                self._lib.orbit_map_free(self.handle)
                self.handle = None

    def enable(self, enabled):
        with self.lock:
            if type(enabled) is not bool:
                raise ValueError("Expected a boolean tracking selection")
            if self.status == 'running' and enabled:
                raise ValueError("Wait for the current inference to finish")
            self.enabled = enabled

    def phase(self, phase):
        flags = 4 if self.status == 'running' else 0
        if self.residency and self.residency.hot:
            flags |= 8
        self._lib.orbit_map_phase(self.handle, (flags | phase) if flags else 0)

    def batch_done(self, prefill=False):
        if self.residency and self.residency.hot:
            self.residency.steps += 1
            if prefill or self.residency.steps >= TRIM_STEPS:
                self.residency.trim()

    @contextlib.contextmanager
    def capture(self):
        with self.lock:
            active = self.enabled and bool(self.handle)
            if active:
                self._lib.orbit_map_reset(self.handle)
                self.run_id = uuid.uuid4().hex
                self.started = time.monotonic()
                self.status = 'running'
        result = {}
        try:
            yield result
        except (BrokenPipeError, ConnectionResetError):
            result["status"] = "cancelled"
            raise
        finally:
            self._lib.orbit_map_phase(self.handle, 0)
            if self.residency:
                self.residency.trim(final=True, completed=result.get('status') == 'complete')
            if active:
                with self.lock:
                    self.status = result.get("status", "error")
                    self.elapsed = time.monotonic() - self.started
                    if self.status == 'complete':
                        output, rejected = self._copy()
                        if not rejected:
                            self.history.record(output)

    def _copy(self):
        output = (c.c_uint32 * (2 * self.layers * (self.experts+self.k)))()
        return output, self._lib.orbit_map_copy(self.handle, output, len(output))

    def snapshot(self):
        with self.lock:
            if not self.handle:
                return {"available": False}
            data = dict(available=True, enabled=self.enabled, model=self.model,
                        artifact_set_sha256=self.identity, layers=self.layers, experts=self.experts,
                        k=self.k, run_id=self.run_id, status=self.status, history_size=len(self.history.runs))
            data["residency"] = (self.residency.snapshot() if self.residency else
                                 dict(available=False, warning=self.problem))
            if not self.run_id:
                return data
            width = self.experts + self.k
            output, data["rejected"] = self._copy()
            data["elapsed"] = round(time.monotonic() - self.started if self.status == "running" else self.elapsed, 2)
        for plane, name in enumerate(("prefill", "decode")):
            offset = plane * self.layers * width
            data[name] = [output[i:i+width] for i in range(offset, offset+self.layers*width, width)]
        return data


def capture_experts(client):
    monitor = getattr(client, "expert_map", None)
    return monitor.capture() if monitor else contextlib.nullcontext({})
