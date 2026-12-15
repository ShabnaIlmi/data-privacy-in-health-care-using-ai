"""Privacy criteria implemented by ARX (paper, Background and Methods).

* k-anonymity (Sweeney 2002)
* l-diversity, all three variants named in the paper: distinct, entropy and
  recursive-(c,l) (Machanavajjhala et al. 2007)
* t-closeness, the two variants named in the paper: equal-distance EMD and
  hierarchical-distance EMD (Li et al. 2007)
* delta-presence (Nergiz et al. 2007), with a research subset

Each criterion decides, for every equivalence class, whether the class satisfies it.
A class is a set of records that share the same generalized quasi-identifier values.
The search suppresses records in failing classes, up to the suppression limit, as ARX does.

Each check receives, per class:
  ``size``      records of the research subset in the class (all records if no subset)
  ``pop_size``  records of the whole population table in the class (delta-presence only)
  ``sens``      a (classes x sensitive values) count matrix for the subset records
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hierarchy import Hierarchy


class Criterion:
    #: True if every generalization of a transformation that satisfies the criterion
    #: also satisfies it, when no records are suppressed. Used for pruning, as ARX does.
    monotonic = True
    needs_sensitive = False
    needs_subset = False

    def class_ok(self, size, pop_size, sens) -> np.ndarray:
        raise NotImplementedError

    def label(self) -> str:
        raise NotImplementedError


@dataclass
class KAnonymity(Criterion):
    k: int

    def class_ok(self, size, pop_size, sens):
        return size >= self.k

    def label(self):
        return f"{self.k}-anonymity"


@dataclass
class DistinctLDiversity(Criterion):
    l: int
    needs_sensitive = True

    def class_ok(self, size, pop_size, sens):
        return (sens > 0).sum(axis=1) >= self.l

    def label(self):
        return f"distinct-{self.l}-diversity"


@dataclass
class EntropyLDiversity(Criterion):
    l: float
    needs_sensitive = True

    def class_ok(self, size, pop_size, sens):
        tot = sens.sum(axis=1, keepdims=True)
        p = np.divide(sens, tot, out=np.zeros_like(sens, dtype=float), where=tot > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
        return ent >= np.log(self.l) - 1e-12

    def label(self):
        return f"entropy-{self.l:g}-diversity"


@dataclass
class RecursiveCLDiversity(Criterion):
    c: float
    l: int
    needs_sensitive = True
    monotonic = True

    def class_ok(self, size, pop_size, sens):
        r = -np.sort(-sens, axis=1)  # descending counts per class
        if r.shape[1] < self.l:
            return np.zeros(len(sens), dtype=bool)
        tail = r[:, self.l - 1:].sum(axis=1)
        return r[:, 0] < self.c * tail

    def label(self):
        return f"recursive-({self.c:g},{self.l})-diversity"


@dataclass
class EqualDistanceTCloseness(Criterion):
    t: float
    needs_sensitive = True
    overall: np.ndarray | None = None  # distribution of the sensitive attribute in the whole table

    def class_ok(self, size, pop_size, sens):
        tot = sens.sum(axis=1, keepdims=True)
        p = sens / np.maximum(tot, 1)
        emd = 0.5 * np.abs(p - self.overall[None, :]).sum(axis=1)
        return emd <= self.t + 1e-12

    def label(self):
        return f"{self.t:g}-closeness (equal distance)"


class HierarchicalDistanceTCloseness(Criterion):
    """EMD with the ground distance given by a generalization hierarchy of the
    sensitive attribute (Li et al. 2007, as used in the paper's Figure 8 example)."""
    needs_sensitive = True

    def __init__(self, t: float, hierarchy: Hierarchy, values: list[str]):
        self.t = t
        self.overall = None
        H = hierarchy.max_level
        # For every internal node (level >= 1) the indices of the leaves below it
        self.nodes = []  # (cost weight = level / H, child groups as lists of leaf-index arrays)
        for lvl in range(1, H + 1):
            parents: dict[str, dict[str, list[int]]] = {}
            for i, v in enumerate(values):
                row = hierarchy.table[v]
                parents.setdefault(row[lvl], {}).setdefault(row[lvl - 1], []).append(i)
            for children in parents.values():
                self.nodes.append((lvl / H, [np.array(ix) for ix in children.values()]))

    def class_ok(self, size, pop_size, sens):
        tot = sens.sum(axis=1, keepdims=True)
        extra = sens / np.maximum(tot, 1) - self.overall[None, :]  # leaf extras p_i - q_i
        cost = np.zeros(len(sens))
        for w, children in self.nodes:
            ch = np.stack([extra[:, ix].sum(axis=1) for ix in children], axis=1)
            pos = np.where(ch > 0, ch, 0).sum(axis=1)
            neg = -np.where(ch < 0, ch, 0).sum(axis=1)
            cost += w * np.minimum(pos, neg)
        return cost <= self.t + 1e-12

    def label(self):
        return f"{self.t:g}-closeness (hierarchical distance)"


@dataclass
class DPresence(Criterion):
    """delta-presence: for every class, the share of its population records that are in
    the research subset must lie in [dmin, dmax]. Not monotonic (paper, Scalability)."""
    dmin: float
    dmax: float
    monotonic = False
    needs_subset = True

    def class_ok(self, size, pop_size, sens):
        d = size / np.maximum(pop_size, 1)
        return (d >= self.dmin - 1e-12) & (d <= self.dmax + 1e-12)

    def label(self):
        return f"({self.dmin:g},{self.dmax:g})-presence"
