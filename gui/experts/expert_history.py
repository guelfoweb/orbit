"""Model-local frequency estimates with chronological out-of-sample checks."""
from array import array
from collections import deque
from math import fsum

WINDOW = 16
DECAY = 0.9


class History:
    def __init__(self, layers, experts, k):
        self.layers, self.experts, self.k = layers, experts, k
        self.runs = deque(maxlen=WINDOW)

    def record(self, values):
        # Exclude the last-k display IDs. Keep 2 * 40 * 256 uint32 per run.
        width = self.experts + self.k
        if len(values) != 2 * self.layers * width:
            return
        planes = []
        for phase in range(2):
            plane = array('I')
            for layer in range(self.layers):
                start = (phase*self.layers+layer)*width
                row = values[start:start+self.experts]
                if sum(row) % self.k:
                    return
                plane.extend(row)
            planes.append(plane)
        if any(planes[0]) or any(planes[1]):
            self.runs.append(planes)

    def _samples(self, phase):
        if phase not in ('prefill','decode','all'):
            raise ValueError("Choose prefill, decode or all")
        for prefill, decode in self.runs:
            if phase == 'all':
                counts = [p+d for p, d in zip(prefill, decode)]
            else:
                counts = decode if phase == 'decode' else prefill
            if any(counts):
                yield counts

    @staticmethod
    def _choose(scores, costs, budget):
        ranked = sorted((i for i, score in enumerate(scores) if score),
                        key=lambda i: -scores[i]/costs[i])
        chosen = []
        for i in ranked:
            if costs[i] <= budget:
                chosen.append(i)
                budget -= costs[i]
        return chosen

    def recommend(self, phase, costs, budget):
        runs = list(self._samples(phase))
        if len(runs) < 2:
            raise ValueError("Complete at least two traces for this phase")
        scores = [0.0]*len(costs)
        tests = []
        for n, counts in enumerate(runs):
            total = sum(counts)
            # Predictions for run n are frozen before processing its counts.
            if n >= 2:
                prior = self._choose(scores, costs, budget)
                last = self._choose(runs[n-1], costs, budget)
                tests.append((sum(counts[i] for i in prior)/total,
                              sum(counts[i] for i in last)/total,
                              sum(counts[i] > 0 for i in prior), len(prior)))
            # Normalize each trace so one long prompt cannot dominate.
            scores = [score*DECAY + hits/total for score, hits in zip(scores, counts)]
        choice = self._choose(scores, costs, budget)
        if not choice:
            raise ValueError("No experts fit. Increase the budget")
        data = dict(runs=len(runs), phase=phase, checks=len(tests),
                    pairs=[list(divmod(i,self.experts)) for i in choice])
        if tests:
            data.update(coverage=fsum(t[0] for t in tests)/len(tests),
                        last_only=fsum(t[1] for t in tests)/len(tests),
                        used=sum(t[2] for t in tests), predicted=sum(t[3] for t in tests))
        return data
