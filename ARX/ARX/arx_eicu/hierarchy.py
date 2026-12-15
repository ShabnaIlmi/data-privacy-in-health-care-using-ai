"""Generalization hierarchies, built the way ARX's hierarchy wizards build them.

ARX represents a hierarchy as a table: one row per original value, one column per
level, level 0 = the original value and the last level = "*" (fully suppressed).
We use the same tabular form, so every hierarchy can be written to a ';'-separated
CSV and imported into the ARX GUI or API (Hierarchy.create(file, ';')) for cross-checks.

Missing values are handled as in ARX (paper, Methods): a missing value is an ordinary
value ("NA") that matches other missing values and is generalized to "NA" until the top
level, where it becomes "*".
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING = "NA"
TOP = "*"


@dataclass
class Hierarchy:
    """A generalization hierarchy for one attribute.

    ``table`` maps each original value (as a string) to its label on every level.
    """
    name: str
    table: dict[str, list[str]]
    level_names: list[str] = field(default_factory=list)

    @property
    def height(self) -> int:
        """Number of levels, including level 0 (ARX calls this the hierarchy height)."""
        return len(next(iter(self.table.values())))

    @property
    def max_level(self) -> int:
        return self.height - 1

    def generalize(self, values: pd.Series, level: int) -> pd.Series:
        return values.map(lambda v: self.table[v][level])

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([row for row in self.table.values()])

    def save_arx_csv(self, path: str) -> None:
        """Write in the format ARX imports: no header, ';' separated, level 0 first."""
        self.to_frame().to_csv(path, sep=";", header=False, index=False)

    def validate(self) -> None:
        heights = {len(r) for r in self.table.values()}
        if len(heights) != 1:
            raise ValueError(f"hierarchy {self.name}: rows have different heights {heights}")
        for v, row in self.table.items():
            if row[0] != v:
                raise ValueError(f"hierarchy {self.name}: level 0 of {v!r} is {row[0]!r}")
            if row[-1] != TOP:
                raise ValueError(f"hierarchy {self.name}: top level of {v!r} is not '*'")
        # every level must be a function of the level below it (a proper tree)
        for lvl in range(1, self.height):
            parent: dict[str, str] = {}
            for row in self.table.values():
                c, p = row[lvl - 1], row[lvl]
                if parent.setdefault(c, p) != p:
                    raise ValueError(f"hierarchy {self.name}: {c!r} has two parents on level {lvl}")


def _fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


def interval_hierarchy(name: str, values, widths: list[float], lower: float, upper: float,
                       bottom_label: str | None = None, top_label: str | None = None) -> Hierarchy:
    """Interval-based hierarchy, like ARX's HierarchyBuilderIntervalBased.

    ``widths`` are the interval widths of levels 1..n (each a multiple of the previous one,
    so intervals nest as when ARX groups intervals). Values below ``lower`` / at or above
    ``upper`` are bottom/top coded into one interval on every level (ARX's top and bottom
    coding). The final level is always "*".
    """
    table: dict[str, list[str]] = {}
    for raw in values:
        v = str(raw)
        if v == MISSING:
            table[v] = [v] + [MISSING] * len(widths) + [TOP]
            continue
        x = float(v)
        row = [v]
        for w in widths:
            if x < lower:
                row.append(bottom_label or f"<{_fmt(lower)}")
            elif x >= upper:
                row.append(top_label or f">={_fmt(upper)}")
            else:
                lo = lower + math.floor((x - lower) / w) * w
                hi = min(lo + w, upper)
                row.append(f"[{_fmt(lo)}-{_fmt(hi)})")
        row.append(TOP)
        table[v] = row
    h = Hierarchy(name, table, ["value"] + [f"width {_fmt(w)}" for w in widths] + ["*"])
    h.validate()
    return h


def mapping_hierarchy(name: str, values, levels: list[dict[str, str]], default: list[str] | None = None) -> Hierarchy:
    """Categorical hierarchy from explicit value->group maps (ARX's order/group based builder).

    ``levels[i]`` maps a level-i label to its level-(i+1) label. Unknown labels use
    ``default[i]`` if given. "*" is appended as the top level.
    """
    table: dict[str, list[str]] = {}
    for raw in values:
        v = str(raw)
        row = [v]
        cur = v
        for i, m in enumerate(levels):
            if cur == MISSING:
                nxt = MISSING
            else:
                nxt = m.get(cur, default[i] if default else cur)
            row.append(nxt)
            cur = nxt
        row.append(TOP)
        table[v] = row
    h = Hierarchy(name, table)
    h.validate()
    return h


def flat_hierarchy(name: str, values) -> Hierarchy:
    """Two levels: the value itself or "*" (e.g. gender)."""
    return mapping_hierarchy(name, values, [])


def encode(series: pd.Series, h: Hierarchy) -> list[np.ndarray]:
    """Integer codes of every record on every level (fast grouping in the search)."""
    out = []
    for lvl in range(h.height):
        labels = series.map(lambda v: h.table[v][lvl])
        out.append(pd.factorize(labels, sort=True)[0].astype(np.int64))
    return out
