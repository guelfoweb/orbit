"""Pin selected GGUF pages in the existing CPU mapping, without changing routing."""
from __future__ import annotations

import ctypes as c
from collections import Counter
import mmap
import os
from pathlib import Path
import re
import time

from .expert_modes import ModeStore, write_json
from .decode_ahead import DecodeAhead, hint

PAGE = mmap.PAGESIZE
MIB = 1024**2
MAX_MIB = 512
DYNAMIC_MIB = (0, 2048, 4096, 8192)
TRIM_STEPS = 4


def ranking_limit(mib):
    # Preserve the existing profiles' row cap. An 8 GiB Qwen4 cache can
    # hold over 6,000 pairs, more than the previous 4,096 saved entries.
    return 8192 if mib == 8192 else 4096


def down(n):
    return n // PAGE * PAGE


def up(n):
    return down(n + PAGE - 1)


def merge(ranges):
    result = []
    for a, b in sorted(ranges):
        if a >= b:
            continue
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def minus(ranges, exclude):
    """Difference of two sorted, coalesced lists of half-open intervals."""
    j = 0
    for a, b in ranges:
        while j < len(exclude) and exclude[j][1] <= a:
            j += 1
        i = j
        while i < len(exclude) and exclude[i][0] < b:
            start, end = exclude[i]
            if start > a:
                yield a, start
            a = max(a, end)
            i += 1
        if a < b:
            yield a, b


def size(ranges):
    return sum(b-a for a, b in ranges)


def retention_limit(budget):
    """Reduce retention under pressure. Linux can reclaim all unpinned pages."""
    if not budget:
        return 0
    try:
        with open('/proc/meminfo') as f:
            free = next(int(line.split()[1])*1024 for line in f if line.startswith('MemAvailable:'))
        if Path('/proc/pressure/memory').exists():
            lines = Path('/proc/pressure/memory').read_text().splitlines()
            if any(line.startswith('full ') and float(line.split()[1].split('=')[1]) >= 0.5
                   for line in lines):
                return 0
        return min(budget, max(0, free-8192*MIB))
    except (OSError, ValueError, StopIteration, IndexError):
        return 0


def startup_limit(budget):
    """Leave headroom for the first prompt as well as other desktop applications."""
    limit = retention_limit(budget)
    if not limit:
        return 0
    try:
        relative = next(line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines()
                        if line.startswith('0::'))
        group = Path('/sys/fs/cgroup') / relative.lstrip('/')
        if '..' in group.parts:
            return 0
        if (group / 'memory.current').exists():
            used = int((group / 'memory.current').read_text())
            for name in ('memory.high', 'memory.max'):
                value = (group / name).read_text().strip()
                if value != 'max':
                    limit = min(limit, max(0, int(value) - used - 2048*MIB))
    except (OSError, ValueError, StopIteration):
        return 0
    return limit


class RecentExperts:
    """Retain clean GGUF pages, with no copy or second mlock."""
    def __init__(self, mib=0):
        self.mib = mib
        self.current = Counter()
        self.scores = {}
        self.kept = []
        self.last = {}

    def choose(self, index, cold, limit):
        # A previous hit carries half as much weight on each subsequent turn.
        # Unseen pairs never enter the ranking. No fetch is needed for retention.
        scores = {key: value/2 for key, value in self.scores.items() if value >= 1}
        for key, hits in self.current.items():
            scores[key] = scores.get(key, 0) + hits
        chosen = {}
        spans = []
        left = limit
        for layer, expert in sorted(scores, key=scores.get, reverse=True):
            part = index[layer][expert]
            # Charge a full page for both edges. Account shared pages only
            # once in the final ranges, never crossing into the pinned set.
            cost = size(part)
            if cost <= left:
                left -= cost
                chosen[layer, expert] = scores[layer, expert]
                spans.extend(part)
        discard = list(minus(cold, merge(spans)))
        return chosen, list(minus(cold, discard)), discard

    def commit(self, chosen, kept, limit, resident):
        self.last = dict(requested=len(self.current),
                         reused=sum(key in self.scores for key in self.current),
                         limit_bytes=limit, resident_bytes=resident)
        self.scores, self.kept = chosen, kept
        self.current.clear()

    def snapshot(self):
        return dict(self.last, budget_mib=self.mib, pairs=len(self.scores), selected_bytes=size(self.kept))


def mapping_base(stat, ranges):
    # A model may consist of several adjacent VMAs. Never use an address
    # supplied by a caller, or touch a page outside the verified file mapping.
    candidates = {}
    for line in Path('/proc/self/maps').read_text().splitlines():
        limits, access, offset, dev, inode, *_ = line.split(maxsplit=5)
        if int(inode) != stat.st_ino or not access.startswith('r--'):
            continue
        if tuple(int(x, 16) for x in dev.split(':')) != (os.major(stat.st_dev), os.minor(stat.st_dev)):
            continue
        a, b = [int(x, 16) for x in limits.split('-')]
        start = int(offset, 16)
        candidates.setdefault(a-start, []).append((start, start+b-a))
    hits = [addr for addr, spans in candidates.items() if not list(minus(ranges, merge(spans)))]
    if len(hits) != 1:
        raise ValueError("No unique read-only GGUF mapping covers the routed weights")
    return hits[0]


def tensors(file, lib, layers, experts, *, sparse=None):
    from .gguf_split import _Reader
    reader = _Reader(file)
    magic, version, count, metadata = reader.unpack('<IIQQ')
    if magic != 0x46554747 or version not in (2, 3) or max(count, metadata) > 100000:
        raise ValueError("Unsupported GGUF")
    align = 32
    for _ in range(metadata):
        key = reader.string()
        kind, = reader.unpack('<I')
        value = reader.value(kind, keep=key == 'general.alignment')
        if key == 'general.alignment':
            align = value
    if type(align) is not int or not 1 <= align <= 65536 or align & (align-1):
        raise ValueError("Invalid tensor alignment")
    entries = []
    for _ in range(count):
        name = reader.string()
        dimensions, = reader.unpack('<I')
        if not 1 <= dimensions <= 4:
            raise ValueError("Invalid tensor dimensions")
        shape = reader.unpack('<' + 'Q'*dimensions)
        kind, offset = reader.unpack('<IQ')
        entries.append((offset, name, shape, kind))
    start = (file.tell()+align-1)//align*align
    entries.sort()
    if lib is not None:
        row = lib.ggml_row_size
        row.argtypes, row.restype = [c.c_int, c.c_int64], c.c_size_t
    groups = [{} for _ in range(layers)]
    length = os.fstat(file.fileno()).st_size
    for i, (offset, name, shape, kind) in enumerate(entries):
        end = start+entries[i+1][0] if i+1 < count else length
        if sparse is not None and name == 'per_layer_token_embd.weight':
            # The single-file model also contains the sparse embedding table.
            # Leave both shared edge pages alone and release the interior in
            # small batches rather than accumulating the whole table in RAM.
            first, last = up(start+offset), down(end)
            if first < last <= length:
                sparse.append((first, last))
        match = re.fullmatch(r'blk\.(\d+)\.ffn_(down|gate|up)_exps\.weight', name)
        if not match or int(match[1]) >= layers:
            continue
        group = groups[int(match[1])]
        if (len(shape) != 3 or shape[2] != experts or shape[0] not in (512, 2048)
                or shape[1]*shape[0] != 512*2048 or match[2] in group
                or kind not in (10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23)):
            raise ValueError("Unexpected Qwen4 expert layout")
        if lib is None:
            # Cache advice during sequential verification only. No native calls
            # or model access based on an unverified header. Decline padding
            # or unexpected sizes. Real offsets are rebuilt after attestation.
            stride, tail = divmod(end-start-offset, experts)
            if tail or not 0 < stride <= 2*MIB or stride % PAGE:
                raise ValueError("Non-contiguous advisory expert layout")
        else:
            stride = row(kind, shape[0])*shape[1]
        if not stride or start+offset+stride*experts > min(end, length):
            raise ValueError("Routed tensor overlaps a file boundary")
        group[match[2]] = (start+offset, stride)
    if any(len(group) != 3 for group in groups):
        raise ValueError("Incomplete expert tensors in primary GGUF")
    return [[group[name] for name in ('gate','up','down')] for group in groups]


def page_index(groups, experts):
    """Page-aligned gate/up/down spans by layer and expert, local to this mapping."""
    return tuple(tuple(tuple((down(a+s*e), up(a+s*(e+1))) for a, s in group)
                       for e in range(experts)) for group in groups)


def gaps(a, flags):
    """Return each run of missing pages exactly once. Only mincore bit 0 matters."""
    bits = flags.translate(_RESIDENT_BIT)
    i = bits.find(b'\x00')
    while i != -1:
        j = bits.find(b'\x01', i)
        if j == -1:
            yield a + i*PAGE, a + len(bits)*PAGE
            break
        yield a + i*PAGE, a + j*PAGE
        i = bits.find(b'\x00', j)


_RESIDENT_BIT = bytes(x & 1 for x in range(256))


def pin_plan(profile, identity, groups, experts):
    if (not isinstance(profile, dict) or profile.get('artifact_set_sha256') != identity
            or type(profile.get('version')) is not int or profile['version'] != 1):
        raise ValueError("Profile does not match the loaded model")
    pairs, budget = profile.get('pairs'), profile.get('budget_mib')
    if type(budget) is not int or not 1 <= budget <= MAX_MIB:
        raise ValueError(f"Choose a budget from 1 to {MAX_MIB} MiB")
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= 1024:
        raise ValueError("Choose between 1 and 1,024 experts")
    unique = set()
    for pair in pairs:
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(x) is not int for x in pair)
                or not 0 <= pair[0] < len(groups) or not 0 <= pair[1] < experts
                or tuple(pair) in unique):
            raise ValueError("Invalid or duplicate layer and expert")
        unique.add(tuple(pair))
    hot = merge((down(a+s*e), up(a+s*(e+1))) for l, e in unique for a, s in groups[l])
    if size(hot) > budget*MIB:
        raise ValueError(f"Selection needs {size(hot)/MIB:.2f} MiB. Select fewer experts or increase the budget.")
    return hot, sorted(pairs), budget


def warm_seed(rows, mib, groups, experts, wanted):
    if not isinstance(rows, list) or not 1 <= len(rows) <= ranking_limit(mib):
        raise ValueError("Invalid warm-start list")
    seed = RecentExperts(mib)
    for row in rows:
        if not isinstance(row, list) or len(row) != 3 or any(type(n) is not int for n in row):
            raise ValueError("Invalid warm-start row")
        l, e, score = row
        if (not 0 <= l < len(groups) or not 0 <= e < experts or not 0 < score < 2**40
                or (l, e) in wanted or (l, e) in seed.current):
            raise ValueError("Invalid warm-start expert")
        seed.current[l, e] = score / 16
    return seed


def scan_discards(path, admission):
    """Cold routed ranges that can be released *after* hashing their bytes.

    This is only advice on the open file. It cannot change which bytes are
    checked or which model is admitted. No file offsets come from the profile.
    """
    try:
        if admission.architecture != 'qwen4exp' or admission.engram is not None:
            return ()
        identity = admission.artifact_set_sha256
        if not re.fullmatch('[a-f0-9]{64}', identity):
            return ()
        store = ModeStore(identity)
        profile = store.load(store.selected())
        if not isinstance(profile, dict) or profile.get('warm_start') is not True:
            return ()
        mib = profile.get('dynamic_mib')
        if type(mib) is not int or mib not in DYNAMIC_MIB or not mib or not profile.get('warm_scores'):
            return ()
        meta = dict(admission.metadata)
        layers = int(meta['qwen4exp.block_count']) - int(meta.get('qwen4exp.nextn_predict_layers', 0))
        experts = int(meta['qwen4exp.expert_count'])
        if not 1 <= layers <= 128 or not 1 <= experts <= 1024 or layers*experts > 32768:
            return ()
        with path.open('rb') as fd:
            if os.fstat(fd.fileno()).st_size != admission.artifact_size:
                return ()
            sparse = []
            groups = tensors(fd, None, layers, experts, sparse=sparse)
        hot, pairs, _ = pin_plan(profile, identity, groups, experts)
        seed = warm_seed(profile['warm_scores'], mib, groups, experts, set(map(tuple, pairs)))
        spans = merge((up(a), down(a+s*experts)) for g in groups for a,s in g)
        cold = list(minus(spans, hot))
        _, _, discard = seed.choose(page_index(groups, experts), cold, retention_limit(mib*MIB))
        step = 32*MIB
        return [(pos, min(pos+step, end)) for start, end in merge(discard+sparse)
                for pos in range(start, end, step)]
    except (OSError, EOFError, ValueError, TypeError, RecursionError, KeyError, OverflowError):
        return ()


class Residency:
    def __init__(self, path, lib, identity, layers, experts, k=8):
        if not re.fullmatch('[a-f0-9]{64}', identity):
            raise ValueError("Missing model identity")
        self.k = k
        self.mode = 'auto'
        self.last = {}
        self.forecast = None
        self.recent = RecentExperts()
        self.startup = dict(enabled=False, saved_pairs=0)
        self.identity = identity
        self.experts = experts
        self.store = ModeStore(identity)
        self.file = self.store.custom
        self.profile_mode = 'custom'
        self.fd = Path(path).open('rb')
        self.groups = tensors(self.fd, lib, layers, experts)
        self.index = page_index(self.groups, experts)
        self.ranges = merge((up(a), down(a+s*experts)) for g in self.groups for a, s in g)
        self.base = mapping_base(os.fstat(self.fd.fileno()), merge(
            (down(a), up(a+s*experts)) for g in self.groups for a, s in g))
        self.sys = c.CDLL(None, use_errno=True)
        args = [c.c_void_p, c.c_size_t]
        self.sys.mlock.argtypes = self.sys.munlock.argtypes = args
        self.sys.madvise.argtypes = args + [c.c_int]
        self.sys.mincore.argtypes = args + [c.c_void_p]
        self.hot, self.cold, self.pairs = [], [], []
        self.budget = MAX_MIB
        self.warning = ''
        self.cold_bytes = None
        self.trim_count = self.steps = 0
        self.origin = 'default'
        try:
            self.select_mode(self.store.selected(), startup=True)
        except (ValueError, OSError, TypeError, RecursionError) as exc:
            self.warning = f"Expert profile ignored. {exc}"

    def select_mode(self, mode, *, startup=False):
        profile = self.store.load(mode)
        if profile is None:
            # No previous Custom selection. Do not copy or overwrite a preset.
            if not startup:
                self.store.choose(mode)
                self.release(forget=False, keep_open=True)
            return
        if mode != 'custom':
            warm_seed(profile.get('warm_scores'), profile['dynamic_mib'], self.groups,
                      self.experts, set(map(tuple, profile['pairs'])))
        self.apply(profile, restore=True, profile_mode=mode, remember=not startup)

    def plan(self, profile):
        return pin_plan(profile, self.identity, self.groups, self.experts)

    def _call(self, fn, a, b, *args):
        if fn(self.base+a, b-a, *args):
            error = c.get_errno()
            raise OSError(error, os.strerror(error))

    def _save(self, pairs, budget, dynamic, warm=False, scores=None, *, learned=False):
        data = dict(version=1, artifact_set_sha256=self.identity, pairs=pairs, budget_mib=budget)
        if dynamic:
            data['dynamic_mib'] = dynamic
        if warm:
            data['warm_start'] = True
            if scores:
                # choose() has already sorted the retained scores. Fixed-point
                # ranking metadata only: no prompts, byte offsets or weights.
                data['warm_scores'] = [[l, e, max(1, round(hits * 16))]
                                       for (l, e), hits in list(scores.items())[:ranking_limit(dynamic)]]
        if learned:
            data = {key: data[key] for key in ('version', 'artifact_set_sha256', 'warm_scores')}
        write_json(self.store.adaptive if learned else self.file, data)
        return len(data.get('warm_scores', ()))

    def _restore_scores(self, rows):
        seed = warm_seed(rows, self.recent.mib, self.groups, self.experts, self.wanted)
        self.startup['saved_pairs'] = len(rows)
        started = time.monotonic()
        # Drop process mappings first. Existing clean pages from loading the
        # GGUF are useful, so don't evict the chosen pages only to read them back.
        for a, b in self.cold:
            self._call(self.sys.madvise, a, b, mmap.MADV_DONTNEED)
        limit = retention_limit(seed.mib*MIB)
        chosen, kept, discard = seed.choose(self.index, self.cold, limit)
        self._evict(discard)
        before = self._resident(kept)
        # Account for the clean pages still held by the loader and kernel.
        # File cache eviction is advisory even on a freshly started server.
        residual = max(0, self._resident(self.cold) - before)
        target = min(max(0, limit - residual), before + startup_limit(size(kept) - before))
        if target < size(kept):
            chosen, kept, discard = seed.choose(self.index, self.cold, target)
            self._evict(discard)
            before = self._resident(kept)
        self.startup.update(limit_bytes=limit, resident_before_bytes=before)
        issued = 0
        self.startup.update(hint_bytes=0, hint_runs=0)
        for a, b in self._missing(kept):
            if issued >= 128*MIB:
                if startup_limit(128*MIB) < 128*MIB:
                    self.startup['skipped'] = 'memory'
                    return
                issued = 0
            hint(self.fd.fileno(), a, b)
            self.startup['hint_bytes'] += b-a
            self.startup['hint_runs'] += 1
            issued += b-a
        # A hint can pull in adjacent file pages. Trim the lowest-ranked
        # tail if a second eviction still leaves the measured set over budget.
        self._evict(discard)
        self.cold_bytes = self._resident(self.cold)
        if self.cold_bytes > limit:
            target = max(0, size(kept) - (self.cold_bytes - limit) - 16*MIB)
            chosen, kept, discard = seed.choose(self.index, self.cold, target)
            self._evict(discard)
            self.cold_bytes = self._resident(self.cold)
        if not chosen or self.cold_bytes > limit:
            self.startup['skipped'] = 'memory'
            return
        seed.current.clear()
        seed.commit(chosen, kept, limit, self._resident(kept))
        self.recent = seed
        self.trim_count += 1
        self.startup.update(restored_pairs=len(chosen),
                            resident_bytes=seed.last['resident_bytes'],
                            elapsed_ms=round(1000*(time.monotonic()-started), 1))

    def apply(self, profile, *, restore=False, profile_mode='custom', remember=False):
        hot, pairs, budget = self.plan(profile)
        dynamic = profile.get('dynamic_mib', 0)
        if type(dynamic) is not int or dynamic not in DYNAMIC_MIB:
            raise ValueError("Choose Off, 2 GiB, 4 GiB or 8 GiB for the dynamic cache")
        warm = profile.get('warm_start', False)
        if type(warm) is not bool or (warm and not dynamic):
            raise ValueError("Warm start requires a dynamic cache and a boolean setting")
        keep = (not restore and self.profile_mode == 'custom' and warm and pairs == self.pairs and self.recent.mib == dynamic)
        mode = profile.get('read_ahead', 'auto')
        if mode not in ('auto', 'baseline'):
            raise ValueError("Invalid read-ahead mode")
        added = []
        try:
            for a, b in minus(hot, self.hot):
                self._call(self.sys.mlock, a, b)
                added.append((a, b))
            if not restore:
                saved = self._save(pairs, budget, dynamic, warm, self.recent.scores if keep else None)
            if remember or (not restore and self.profile_mode != 'custom'):
                self.store.choose(profile_mode)
        except (ValueError, OSError) as exc:
            for a, b in added:
                self._call(self.sys.munlock, a, b)
            raise ValueError(f"Cannot pin or store this selection. {exc}") from exc
        for a, b in minus(self.hot, hot):
            self._call(self.sys.munlock, a, b)
        self.hot, self.pairs, self.budget = hot, pairs, budget
        self.startup = dict(enabled=warm, saved_pairs=0 if restore else saved)
        self.mode = mode
        self.profile_mode = profile_mode
        self.last = {}
        self.origin = 'restored' if restore else 'saved'
        self.cold = list(minus(self.ranges, hot))
        self.wanted = set(map(tuple, pairs))
        self.hinted = set()
        self.by_layer = [
            list(minus(merge((up(a), down(a+s*self.experts)) for a, s in group), hot))
            for group in self.groups
        ]
        self.warning = ''
        if keep:
            return
        self.recent = RecentExperts(dynamic)
        if restore and warm and 'warm_scores' in profile:
            try:
                self._restore_scores(profile['warm_scores'])
                if self.recent.scores:
                    return
            except (OSError, ValueError) as exc:
                self.warning = f"Warm start skipped. {exc}"
        self.trim(final=True)

    def routed(self, layer, phase, ids, count, ranks=None, rank_count=0, hits=None):
        if not self.hot or not 0 <= layer < len(self.groups):
            return
        if phase == 1 and layer:
            self.trim_layer(layer-1)
        if self.forecast is None:
            self.forecast = DecodeAhead(self.fd.fileno(), self.groups, self.k, PAGE,
                                        index=self.index, missing=self._missing if self.recent.mib else None)
        current = ranks[:rank_count] if rank_count else ()
        try:
            need = []
            for expert in ids[:count]:
                key = (layer, expert)
                if self.recent.mib and key not in self.wanted:
                    self.recent.current[key] += hits[expert] if hits is not None else 1
                if key not in self.hinted and key not in self.wanted:
                    self.hinted.add(key)
                    need.append(expert)
            if phase == 2 and self.mode != 'baseline' and current:
                self.forecast.decode(layer, current, need, self.wanted, self.hinted)
                if self.steps == TRIM_STEPS-1 and self.forecast.worker:
                    self.forecast.release_through(layer, self.trim_layer)
                return
            # Keep GGUF offset order and the original prefill strategy.
            self.forecast.ranks[layer] = current
            start = time.perf_counter_ns()
            rows = self.index[layer]
            spans = (span for expert in need for span in rows[expert])
            if self.recent.mib:
                spans = self._missing(merge(spans), self.forecast.counts)
            else:
                spans = sorted(spans)
            for begin, end in spans:
                hint(self.fd.fileno(), begin, end)
            if phase == 2:
                self.forecast.counts['demand_ns'] += time.perf_counter_ns()-start
                self.forecast.counts['cold_pairs'] += len(need)
        except OSError as exc:
            self.warning = f"Read-ahead unavailable. {exc}"

    def _drain(self):
        if self.forecast is not None:
            self.last = self.forecast.finish()
            self.forecast = None
            if self.last.get('io_errors'):
                self.warning = "Some read-ahead hints failed. Weights remain available on demand."

    def trim_layer(self, layer):
        # Discard only the process mappings. Leave the kernel file cache
        # reusable across this prompt and its decode until trim(final=True).
        if not self.hot or not 0 <= layer < len(self.by_layer):
            return
        try:
            for a, b in self.by_layer[layer]:
                self._call(self.sys.madvise, a, b, mmap.MADV_DONTNEED)
        except OSError as exc:
            self.warning = f"Could not release an expert layer. {exc}"

    def _flags(self, a, b):
        vector = c.create_string_buffer((b-a)//PAGE)
        self._call(self.sys.mincore, a, b, vector)
        return vector.raw

    def _missing(self, ranges, counts=None):
        # Only the first demand for an expert is examined. No mapping-wide
        # scan per token, and no "resident" claim survives a request.
        for a, b in ranges:
            flags = self._flags(a, b)
            if counts is not None:
                counts['checked_bytes'] += b-a
            for start, end in gaps(a, flags):
                if counts is not None:
                    counts['hint_bytes'] += end-start
                    counts['hint_runs'] += 1
                yield start, end

    def _resident(self, ranges):
        return sum(self._flags(a,b).translate(_RESIDENT_BIT).count(b'\x01')*PAGE for a,b in ranges)

    def _evict(self, ranges):
        for a, b in ranges:
            os.posix_fadvise(self.fd.fileno(), a, b-a, os.POSIX_FADV_DONTNEED)

    def _retain(self, completed):
        cache = self.recent
        limit = retention_limit(cache.mib*MIB) if completed else 0
        target = limit
        # DONTNEED is advisory and the kernel can retain adjacent pages.
        # Check the measured cold set and leave room for that overhead.
        for attempt in range(4):
            if not target:
                self._evict(self.cold)
                self.cold_bytes = self._resident(self.cold)
                if completed and cache.mib:
                    # The retained set is empty even if the kernel still has
                    # other cold pages. Report those separately in cold_bytes.
                    cache.commit({}, [], limit, 0)
                    cache.last['release_reason'] = 'over_budget' if limit else 'memory'
                else:
                    self.recent = RecentExperts(cache.mib)
                return
            chosen, kept, discard = cache.choose(self.index, self.cold, target)
            self._evict(discard)
            self.cold_bytes = self._resident(self.cold)
            if self.cold_bytes <= limit:
                cache.commit(chosen, kept, limit, self._resident(kept))
                cache.last['trim_retries'] = attempt
                return
            # A second measurement can still exceed the cap when eviction
            # was delayed. Keep a smaller hot set before dropping it entirely.
            if attempt >= 2 or not chosen:
                target = 0
            else:
                margin = 16*MIB if attempt == 0 else max(16*MIB, limit//8)
                target = max(0, target - (self.cold_bytes - limit) - margin)

    def trim(self, *, final=False, completed=False):
        if not self.hot:
            return
        self.steps = 0
        if not final and self.forecast and self.forecast.trim_cursor:
            self.forecast.release_through(len(self.groups), self.trim_layer)
            self.forecast.trim_cursor = 0
            self.trim_count += 1
            return
        if final:
            self._drain()
            self.hinted.clear()
        ts = time.perf_counter_ns()
        try:
            for a, b in self.cold:
                self._call(self.sys.madvise, a, b, mmap.MADV_DONTNEED)
            if not final and self.forecast:
                self.forecast.counts['trim_ns'] += time.perf_counter_ns()-ts
            self.trim_count += 1
            if final:
                self._retain(completed)
                if (completed and self.profile_mode != 'optimized'
                        and self.startup['enabled'] and self.recent.scores):
                    if self.startup.get('restored_pairs') and 'first_reused' not in self.startup:
                        self.startup['first_reused'] = self.recent.last['reused']
                    try:
                        self.startup['saved_pairs'] = self._save(
                            self.pairs, self.budget, self.recent.mib, True, self.recent.scores,
                            learned=self.profile_mode == 'adaptive')
                    except (OSError, ValueError) as exc:
                        self.warning = f"Could not save warm-start ranking. {exc}"
        except OSError as exc:
            self.warning = f"Could not release all cold pages. {exc}"
            self.cold_bytes = None
            self.recent = RecentExperts(self.recent.mib)

    def release(self, *, forget=False, keep_open=False):
        if forget and self.profile_mode != 'custom':
            raise ValueError("Switch to Custom before removing a manual selection")
        self._drain()
        if self.recent.mib and self.hot:
            self.trim(final=True)
        self.recent = RecentExperts()
        self.startup = dict(enabled=False, saved_pairs=0)
        self.last = {}
        self.mode = 'auto'
        self.profile_mode = 'custom'
        if forget:
            self.store.choose('custom')
            self.file.unlink(missing_ok=True)
        for a, b in self.hot:
            self._call(self.sys.munlock, a, b)
        self.hot, self.cold, self.pairs = [], [], []
        self.cold_bytes = None
        self.origin, self.warning = 'default', ''
        self.budget = MAX_MIB
        if not forget and not keep_open:
            self.fd.close()

    def snapshot(self):
        return dict(available=True, origin=self.origin, read_ahead=self.mode,
                    profile_mode=self.profile_mode, profile_modes=self.store.modes(),
                    decode_stats=self.last, budget_mib=self.budget, max_mib=MAX_MIB,
                    dynamic_options_mib=list(DYNAMIC_MIB),
                    dynamic=self.recent.snapshot(), warm_start=dict(self.startup),
                    locked_bytes=size(self.hot), pairs=self.pairs, cold_cache_bytes=self.cold_bytes,
                    page_size=PAGE, trim_count=self.trim_count, warning=self.warning or self.store.problem,
                    # Strides and alignment only. No memory addresses or paths.
                    layout=[[[a%PAGE, s] for a, s in g] for g in self.groups])
