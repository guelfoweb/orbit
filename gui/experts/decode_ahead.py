"""Per-inference Qwen4 read scheduler. The graph always consumes its own top-k."""
from __future__ import annotations

import os
from collections import Counter
import threading
import time

# Ranks just below the gate are an observation, never an expert mask.
EXTRA = 4
LEAD = 3
COLD_PER_STEP = 2
CHUNK = 128 * 1024
MIN_OBSERVATIONS = 12
MIN_PRECISION = .45


def hint(fd, start, end):
    # A single WILLNEED can be capped at the device readahead window.
    for pos in range(start, end, CHUNK):
        os.posix_fadvise(fd, pos, min(end-pos, CHUNK), os.POSIX_FADV_WILLNEED)


class Reader:
    """One bounded queue. New demand outranks speculative work. No copied weights."""
    def __init__(self, fd):
        self.fd = fd
        self.cv = threading.Condition()
        self.pending = {}
        self.trims = {}
        self.issued = set()
        self.closed = False
        self.done = Counter()
        self.thread = threading.Thread(target=self._work, name='orbit-row-io', daemon=True)
        self.thread.start()

    def queue(self, key, spans, *, speculative):
        with self.cv:
            if self.closed or len(self.pending) >= 16:
                return False
            self.pending[key] = (speculative, spans)
            self.cv.notify()
            return True

    def resolve(self, key):
        with self.cv:
            if self.pending.pop(key, None) is not None:
                return 'late'
            if key in self.issued:
                self.issued.remove(key)
                return 'issued'
            return 'incomplete'

    def trim(self, layer, release):
        # A separate, lower priority queue keeps room for actual weights.
        with self.cv:
            if self.closed or len(self.trims) >= 4:
                return False
            self.trims[layer] = release
            self.cv.notify()
            return True

    def _work(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or self.pending or self.trims)
                if self.closed:
                    return
                release = None
                if self.pending:
                    key = min(self.pending, key=lambda x: self.pending[x][0])
                    speculative, spans = self.pending.pop(key)
                else:
                    layer = next(iter(self.trims))
                    release = self.trims.pop(layer)
            try:
                if release is not None:
                    start = time.perf_counter_ns()
                    release(layer)
                    self.done['async_trim_ns'] += time.perf_counter_ns()-start
                    self.done['trim_layers'] += 1
                    continue
                for start, end in spans:
                    hint(self.fd, start, end)
                if speculative:
                    with self.cv:
                        # At most LEAD outstanding guesses, plus late completions.
                        if len(self.issued) >= 16:
                            self.issued.clear()
                        self.issued.add(key)
                self.done['spec_issued' if speculative else 'demand_issued'] += 1
            except OSError:
                self.done['io_errors'] += 1

    def close(self):
        with self.cv:
            self.closed = True
            self.pending.clear()
            self.trims.clear()
            self.cv.notify_all()
        # The model mapping and fd belong to the inference thread.
        self.thread.join()


class DecodeAhead:
    """Only numeric route IDs are retained, and only until the request ends."""
    def __init__(self, fd, groups, k, pagesize, *, index=None, missing=None):
        self.fd, self.groups, self.k, self.page = fd, groups, k, pagesize
        self.index, self.missing = index, missing
        self.ranks = [()] * len(groups)
        self.counts = Counter()
        self.pending = {}
        self.accuracy = [[0., 0.] for _ in range(EXTRA)]
        self.worker = None
        self.disabled = False
        self.left = 0
        self.trim_cursor = 0

    def release_through(self, end, release):
        # The previous layer's products have finished by the next router.
        # Catch up synchronously if the reader falls behind.
        while self.trim_cursor < end:
            layer = self.trim_cursor
            if not self.worker or not self.worker.trim(layer, release):
                start = time.perf_counter_ns()
                release(layer)
                self.counts['trim_ns'] += time.perf_counter_ns()-start
            self.trim_cursor += 1

    def _spans(self, layer, expert):
        if self.index is not None:
            return self.index[layer][expert]
        page = self.page
        return [((a+s*expert)//page*page, ((a+s*(expert+1)+page-1)//page)*page)
                for a,s in self.groups[layer]]

    def _observe(self, layer, current, need, hot, touched):
        # Score before updating the predictor. Even suppressed candidates
        # are evaluated: no selection bias from measuring only issued reads.
        prev = self.ranks[layer]
        c = self.counts
        if prev:
            c['repeat_predictions'] += self.k
            c['repeat_hits'] += sum(e in current for e in prev[:self.k])
            for i, e in enumerate(prev[self.k:]):
                hit = e in current
                c['alternate_predictions'] += 1
                c['alternate_hits'] += hit
                # Calibrate only on experts that would have needed a read
                # before this routing decision. Hits already in cache would
                # overstate the precision of actual speculative reads.
                key = layer, e
                if key in hot or (key in touched and e not in need):
                    continue
                c['cold_predictions'] += 1
                c['cold_hits'] += hit
                stats = self.accuracy[i]
                stats[0] = stats[0]*.98 + hit
                stats[1] = stats[1]*.98 + 1
        e = self.pending.pop(layer, None)
        if e is not None:
            c['spec_resolved'] += 1
            c['spec_hits'] += e in current
            state = self.worker.resolve((layer, e))
            if state == 'late':
                c['spec_late'] += 1
            if state == 'issued' and e in need:
                c['spec_reused'] += 1
                return e
        return None

    def _predict(self, layer, hot, touched):
        # Use the preceding token's ranking three layers ahead of demand.
        # A previous winner already has a kernel cache entry. Only the next
        # few ranks can justify an additional disk read.
        target = layer + LEAD
        if not self.left or target >= len(self.ranks):
            return
        for i, e in enumerate(self.ranks[target][self.k:]):
            key = target, e
            if key in touched or key in hot:
                continue
            hits, seen = self.accuracy[i]
            if seen < MIN_OBSERVATIONS or hits < MIN_PRECISION*seen:
                continue
            spans = self._spans(*key)
            if self.missing:
                spans = tuple(self.missing(spans, self.counts))
            if spans and self.worker.queue(key, spans, speculative=True):
                self.pending[target] = e
                self.counts['spec_queued'] += 1
                self.left -= 1
            return

    def decode(self, layer, current, need, hot, touched):
        if not layer:
            self.counts['steps'] += 1
            self.left = COLD_PER_STEP
        if self.worker is None and not self.disabled:
            try:
                self.worker = Reader(self.fd)
            except (RuntimeError, OSError):
                self.disabled = True
                self.counts['worker_unavailable'] += 1
        issued = self._observe(layer, current[:self.k], need, hot, touched)
        # Submit the gate immediately, then overlap up/down with computation.
        start = time.perf_counter_ns()
        for e in need:
            if e == issued:
                continue
            gate, *rest = self._spans(layer, e)
            if self.missing:
                for span in self.missing([gate], self.counts):
                    hint(self.fd, *span)
                rest = tuple(self.missing(rest, self.counts))
            else:
                hint(self.fd, *gate)
            if rest and (not self.worker or not self.worker.queue((layer, e), rest, speculative=False)):
                for span in rest:
                    hint(self.fd, *span)
        self.counts['demand_ns'] += time.perf_counter_ns()-start
        self.counts['cold_pairs'] += len(need)
        if self.worker:
            self._predict(layer, hot, touched)
        self.ranks[layer] = current

    def finish(self):
        if self.worker:
            self.worker.close()
            self.counts.update(self.worker.done)
            self.worker = None
        return dict(self.counts)
