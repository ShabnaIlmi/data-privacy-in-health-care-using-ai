"""Globally-optimal full-domain anonymization with tuple suppression (paper, Methods).

ARX builds a search space (lattice) of all combinations of generalization levels, one level
per quasi-identifier, classifies every transformation as anonymous or not for the chosen
privacy criteria, and returns the anonymous transformation with the lowest information loss
(the "global optimum"). Records in classes that violate the criteria are suppressed, as long
as the number of suppressed records stays under a limit.

ARX uses the Flash algorithm for the traversal. This module classifies the same lattice with
an exhaustive traversal (non-monotonic configurations) or, for monotonic ones, a simplified
Flash-style traversal (binary search along paths of generalizations) with the
monotonicity-based pruning ARX relies on (predictive tagging): when a configuration is monotonic, generalizations
of an anonymous transformation are tagged anonymous and specializations of a non-anonymous
transformation are tagged non-anonymous without being checked. For a monotonic utility metric
the global optimum is then among the minimal anonymous transformations. Flash and this
traversal find the same optimum; only the number of checks and the run time differ.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .criteria import (Criterion, EqualDistanceTCloseness, HierarchicalDistanceTCloseness)
from .hierarchy import TOP, Hierarchy, encode

METRICS = ("nue", "precision", "height", "dm", "dm_star", "aecs")
METRIC_LABELS = {
    "nue": "Non-uniform entropy",
    "precision": "Precision (Sweeney)",
    "height": "Height",
    "dm": "Discernibility (DM)",
    "dm_star": "Discernibility (DM*)",
    "aecs": "Average equivalence class size",
}


@dataclass
class ARXConfiguration:
    criteria: list[Criterion]
    max_outliers: float = 0.0          # fraction of (subset) records that may be suppressed
    metric: str = "nue"                # metric that defines the global optimum
    prune: bool = True                 # use monotonicity for predictive tagging
    compute_all: bool = True           # compute utility for every anonymous transformation

    def label(self) -> str:
        crit = " + ".join(c.label() for c in self.criteria)
        return f"{crit}, suppression <= {self.max_outliers:.0%}"

    @property
    def monotonic(self) -> bool:
        return self.max_outliers == 0 and all(c.monotonic for c in self.criteria)


@dataclass
class Transformation:
    levels: tuple[int, ...]
    anonymous: bool
    checked: bool                      # False if classified by predictive tagging
    suppressed: int = 0
    classes: int = 0
    min_class: int = 0
    loss: dict[str, float] = field(default_factory=dict)


class ARXResult:
    def __init__(self, anonymizer: "ARXAnonymizer", config: ARXConfiguration,
                 nodes: dict[tuple, Transformation], seconds: float):
        self.anonymizer = anonymizer
        self.config = config
        self.nodes = nodes
        self.seconds = seconds
        anon = [n for n in nodes.values() if n.anonymous and config.metric in n.loss]
        self.optimum = (min(anon, key=lambda n: (n.loss[config.metric], sum(n.levels), n.levels))
                        if anon else None)

    @property
    def n_checked(self) -> int:
        return sum(n.checked for n in self.nodes.values())

    def lattice(self) -> pd.DataFrame:
        rows = []
        for n in self.nodes.values():
            r = {q: l for q, l in zip(self.anonymizer.qis, n.levels)}
            r.update(anonymous=n.anonymous, checked=n.checked, suppressed=n.suppressed,
                     classes=n.classes, min_class=n.min_class)
            r.update({f"loss_{k}": v for k, v in n.loss.items()})
            rows.append(r)
        return pd.DataFrame(rows)

    def get_output(self, node: Transformation | None = None) -> pd.DataFrame:
        """Apply a transformation (default: the global optimum) to the data."""
        node = node or self.optimum
        if node is None:
            raise ValueError("no anonymous transformation exists for this configuration")
        return self.anonymizer.apply(node.levels, self.config)


class ARXAnonymizer:
    """Holds the encoded data so several configurations can be run on the same input."""

    def __init__(self, data: pd.DataFrame, qis: list[str], hierarchies: dict[str, Hierarchy],
                 sensitive: str | None = None, sensitive_hierarchy: Hierarchy | None = None,
                 subset: np.ndarray | None = None):
        self.data = data.reset_index(drop=True)
        self.qis = list(qis)
        self.h = {q: hierarchies[q] for q in qis}
        self.heights = [self.h[q].height for q in qis]
        self.n = len(self.data)
        self.subset = np.ones(self.n, bool) if subset is None else np.asarray(subset, bool)
        self.has_subset = subset is not None
        self.n_sub = int(self.subset.sum())
        self.codes = [encode(self.data[q].astype(str), self.h[q]) for q in qis]
        self.radix = [max(int(c.max()) + 1 for c in codes) for codes in self.codes]
        self.sensitive = sensitive
        self.sensitive_hierarchy = sensitive_hierarchy
        if sensitive is not None:
            s = self.data[sensitive].astype(str)
            self.sens_values = sorted(s.unique())
            self.sens_code = pd.Categorical(s, categories=self.sens_values).codes.astype(np.int64)
            sub_counts = np.bincount(self.sens_code[self.subset], minlength=len(self.sens_values))
            self.sens_overall = sub_counts / sub_counts.sum()
        # counts for non-uniform entropy, computed on the (subset) input data
        self._nue = []
        for qi, q in enumerate(qis):
            per_level = []
            for lvl in range(self.heights[qi]):
                c = self.codes[qi][lvl]
                cnt = np.bincount(c[self.subset], minlength=int(c.max()) + 1)
                per_level.append(cnt[c].astype(float))
            self._nue.append(per_level)

    # ------------------------------------------------------------------ helpers
    def lattice_nodes(self) -> list[tuple[int, ...]]:
        nodes = list(itertools.product(*[range(h) for h in self.heights]))
        return sorted(nodes, key=lambda n: (sum(n), n))

    def _classes(self, levels):
        key = np.zeros(self.n, dtype=np.int64)
        mult = 1
        for qi, lvl in enumerate(levels):
            key += self.codes[qi][lvl] * mult
            mult *= self.radix[qi]
        _, ids = np.unique(key, return_inverse=True)
        return ids

    def _prepare(self, config: ARXConfiguration):
        for c in config.criteria:
            if c.needs_sensitive and self.sensitive is None:
                raise ValueError(f"{c.label()} needs a sensitive attribute")
            if c.needs_subset and not self.has_subset:
                raise ValueError(f"{c.label()} needs a research subset")
            if isinstance(c, (EqualDistanceTCloseness, HierarchicalDistanceTCloseness)):
                c.overall = self.sens_overall

    def _evaluate(self, levels, config: ARXConfiguration) -> Transformation:
        ids = self._classes(levels)
        n_cls = int(ids.max()) + 1
        pop_size = np.bincount(ids, minlength=n_cls)
        size = np.bincount(ids[self.subset], minlength=n_cls)
        sens = None
        if self.sensitive is not None:
            m = len(self.sens_values)
            sens = np.bincount(ids[self.subset] * m + self.sens_code[self.subset],
                               minlength=n_cls * m).reshape(n_cls, m)
        ok = np.ones(n_cls, bool)
        for c in config.criteria:
            ok &= c.class_ok(size, pop_size, sens)
        ok |= size == 0  # a class without research-subset records releases nothing
        suppressed = int(size[~ok].sum())
        anonymous = suppressed <= np.floor(config.max_outliers * self.n_sub + 1e-9)
        kept = ok & (size > 0)
        t = Transformation(levels, anonymous, True, suppressed, int(kept.sum()),
                           int(size[kept].min()) if kept.any() else 0)
        if anonymous:
            t.loss = self._loss(levels, ids, size, ok, suppressed)
        return t

    def _loss(self, levels, ids, size, ok, suppressed) -> dict[str, float]:
        sup_rec = ~ok[ids] & self.subset            # suppressed records
        keep_rec = ok[ids] & self.subset
        n = self.n_sub
        nq = len(self.qis)
        # non-uniform entropy: sum over records and QIs of -log2 P(original | generalized)
        nue = 0.0
        for qi in range(nq):
            orig = self._nue[qi][0]
            gen = self._nue[qi][levels[qi]]
            nue += -np.log2(orig[keep_rec] / gen[keep_rec]).sum()
            nue += -np.log2(orig[sup_rec] / n).sum()
        prec = sum(levels[qi] / (self.heights[qi] - 1) * keep_rec.sum() + sup_rec.sum()
                   for qi in range(nq)) / (n * nq)
        kept_sizes = size[ok & (size > 0)]
        dm_star = float((kept_sizes.astype(float) ** 2).sum())
        dm = dm_star + suppressed * n
        n_cls = len(kept_sizes) + (1 if suppressed else 0)
        return {"nue": float(nue), "precision": float(prec), "height": float(sum(levels)),
                "dm": dm, "dm_star": dm_star, "aecs": n / max(n_cls, 1)}

    # ------------------------------------------------------------------ public API
    def anonymize(self, config: ARXConfiguration) -> ARXResult:
        self._prepare(config)
        t0 = time.perf_counter()
        nodes: dict[tuple, Transformation] = {}
        order = self.lattice_nodes()
        prune = config.prune and config.monotonic
        if not prune:
            for lv in order:
                nodes[lv] = self._evaluate(lv, config)
        else:
            self._flash_like(order, nodes, config)
        if prune and config.compute_all:
            for lv, t in nodes.items():
                if t.anonymous and not t.checked:
                    full = self._evaluate(lv, config)
                    full.checked = False
                    nodes[lv] = full
        return ARXResult(self, config, nodes, time.perf_counter() - t0)

    def _tag(self, t: Transformation, order, nodes) -> None:
        """Predictive tagging: generalizations of an anonymous transformation are anonymous,
        specializations of a non-anonymous one are not (monotonic configurations only)."""
        for other in order:
            if other in nodes:
                continue
            if t.anonymous and all(o >= l for o, l in zip(other, t.levels)):
                nodes[other] = Transformation(other, True, False)
            elif not t.anonymous and all(o <= l for o, l in zip(other, t.levels)):
                nodes[other] = Transformation(other, False, False)

    def _flash_like(self, order, nodes, config) -> None:
        """Traversal in the spirit of Flash (Kohlmayer et al. 2012): starting from the lowest
        unclassified node, build a path of unclassified generalizations, binary-search it for
        the lowest anonymous node, and tag everything that monotonicity implies."""
        for start in order:
            if start in nodes:
                continue
            path, cur = [start], start
            while True:
                nxt = None
                for i, l in enumerate(cur):
                    if l < self.heights[i] - 1:
                        cand = cur[:i] + (l + 1,) + cur[i + 1:]
                        if cand not in nodes:
                            nxt = cand
                            break
                if nxt is None:
                    break
                path.append(nxt)
                cur = nxt
            lo, hi = 0, len(path) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                lv = path[mid]
                if lv in nodes:
                    t = nodes[lv]
                else:
                    t = self._evaluate(lv, config)
                    nodes[lv] = t
                    self._tag(t, order, nodes)
                if t.anonymous:
                    hi = mid - 1
                else:
                    lo = mid + 1

    def apply(self, levels, config: ARXConfiguration) -> pd.DataFrame:
        """Generalize the QIs, suppress records of failing classes (all QIs -> '*'),
        and return the research subset. Column ``_suppressed`` flags suppressed rows."""
        self._prepare(config)
        ids = self._classes(levels)
        n_cls = int(ids.max()) + 1
        pop_size = np.bincount(ids, minlength=n_cls)
        size = np.bincount(ids[self.subset], minlength=n_cls)
        sens = None
        if self.sensitive is not None:
            m = len(self.sens_values)
            sens = np.bincount(ids[self.subset] * m + self.sens_code[self.subset],
                               minlength=n_cls * m).reshape(n_cls, m)
        ok = np.ones(n_cls, bool)
        for c in config.criteria:
            ok &= c.class_ok(size, pop_size, sens)
        ok |= size == 0
        out = self.data.copy()
        for q, lvl in zip(self.qis, levels):
            out[q] = self.h[q].generalize(out[q].astype(str), lvl)
        sup = ~ok[ids]
        out.loc[sup, self.qis] = TOP
        out["_suppressed"] = sup
        out["_class"] = ids
        return out[self.subset].reset_index(drop=True)
