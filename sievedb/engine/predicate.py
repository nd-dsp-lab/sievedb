import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math

@dataclass
class RangePredicate:
    ranges: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    table_name: str = ""

    def add_bound(self, attr: str, lower: float = -math.inf, upper: float = math.inf):
        if attr in self.ranges:
            old_lo, old_hi = self.ranges[attr]
            self.ranges[attr] = (max(old_lo, lower), min(old_hi, upper))
        else:
            self.ranges[attr] = (lower, upper)

    def get_bound(self, attr: str) -> Tuple[float, float]:
        return self.ranges.get(attr, (-math.inf, math.inf))

    def to_dict(self) -> Dict[str, Tuple[float, float]]:
        return dict(self.ranges)

    def volume(self, global_ranges: Dict[str, float]) -> float:
        product = 1.0
        for attr, (lo, hi) in self.ranges.items():
            if attr in global_ranges and global_ranges[attr] > 0:
                effective_lo = lo if lo != -math.inf else 0
                effective_hi = hi if hi != math.inf else global_ranges[attr]
                coverage = (effective_hi - effective_lo) / global_ranges[attr]
                product *= max(0.0, min(1.0, coverage))
        return product

    def contains(self, other: "RangePredicate") -> bool:
        for attr, (o_lo, o_hi) in other.ranges.items():
            s_lo, s_hi = self.get_bound(attr)
            if o_lo < s_lo or o_hi > s_hi:
                return False
        return True

    def overlaps(self, other: "RangePredicate") -> bool:
        for attr in set(self.ranges) | set(other.ranges):
            s_lo, s_hi = self.get_bound(attr)
            o_lo, o_hi = other.get_bound(attr)
            if s_lo > o_hi or o_lo > s_hi:
                return False
        return True

    def compute_residual(self, cached: "RangePredicate") -> Optional["RangePredicate"]:
        boxes = self.compute_residual_boxes(cached)
        if boxes is None:
            return None
        if len(boxes) == 1:
            return boxes[0]
        return self

    def compute_residual_boxes(
        self, cached: "RangePredicate"
    ) -> Optional[List["RangePredicate"]]:
        if cached.contains(self):
            return None

        partial_dims: List[Tuple[str, List[Tuple[float, float]]]] = []
        full_dims: Dict[str, Tuple[float, float]] = {}

        for attr, (n_lo, n_hi) in self.ranges.items():
            c_lo, c_hi = cached.get_bound(attr)

            if c_lo <= n_lo and c_hi >= n_hi:
                full_dims[attr] = (n_lo, n_hi)
                continue

            intervals: List[Tuple[float, float]] = []
            if n_lo < c_lo:
                intervals.append((n_lo, min(c_lo, n_hi)))
            if n_hi > c_hi:
                intervals.append((max(c_hi, n_lo), n_hi))
            if not intervals:
                intervals.append((n_lo, n_hi))

            partial_dims.append((attr, intervals))

        if not partial_dims:
            return None

        boxes: List["RangePredicate"] = []
        for i, (attr_i, intervals_i) in enumerate(partial_dims):
            for res_lo, res_hi in intervals_i:
                box = RangePredicate(table_name=self.table_name)

                skip = False
                for j in range(i):
                    attr_j = partial_dims[j][0]
                    n_lo_j, n_hi_j = self.ranges[attr_j]
                    c_lo_j, c_hi_j = cached.get_bound(attr_j)
                    ov_lo = max(n_lo_j, c_lo_j)
                    ov_hi = min(n_hi_j, c_hi_j)
                    if ov_lo >= ov_hi:
                        skip = True
                        break
                    box.ranges[attr_j] = (ov_lo, ov_hi)
                if skip:
                    continue

                box.ranges[attr_i] = (res_lo, res_hi)

                for j in range(i + 1, len(partial_dims)):
                    attr_j = partial_dims[j][0]
                    box.ranges[attr_j] = self.ranges[attr_j]

                for attr_f, bounds in full_dims.items():
                    box.ranges[attr_f] = bounds

                boxes.append(box)

        return boxes if boxes else None

    def __repr__(self):
        parts = []
        for attr, (lo, hi) in sorted(self.ranges.items()):
            lo_s = f"{lo:.2f}" if lo != -math.inf else "-inf"
            hi_s = f"{hi:.2f}" if hi != math.inf else "+inf"
            parts.append(f"{lo_s} <= {attr} <= {hi_s}")
        return f"RangePredicate({', '.join(parts)})"

def parse_where_clause(sql: str, table_name: str = "") -> RangePredicate:
    pred = RangePredicate(table_name=table_name)

    where_match = re.search(r'\bWHERE\b\s+(.+?)(?:\bGROUP\b|\bORDER\b|\bLIMIT\b|\bHAVING\b|$)',
                            sql, re.IGNORECASE | re.DOTALL)
    if not where_match:
        return pred

    where_text = where_match.group(1)

    between_pattern = re.compile(
        r'(\w+(?:\.\w+)?)\s+BETWEEN\s+([\d.]+)\s+AND\s+([\d.]+)',
        re.IGNORECASE
    )
    for m in between_pattern.finditer(where_text):
        col = m.group(1).split('.')[-1]
        lo = float(m.group(2))
        hi = float(m.group(3))
        pred.add_bound(col, lo, hi)

    remaining = between_pattern.sub('', where_text)

    conditions = re.split(r'\bAND\b', remaining, flags=re.IGNORECASE)

    for cond in conditions:
        cond = cond.strip()
        if not cond:
            continue

        if re.match(r'^\s*\w+\.\w+\s*=\s*\w+\.\w+', cond):
            continue

        if re.search(r'\bBETWEEN\b', cond, re.IGNORECASE):
            continue

        comp_match = re.match(
            r'(\w+(?:\.\w+)?)\s*(>=|<=|>|<|=)\s*([\d.]+)', cond
        )
        if comp_match:
            col = comp_match.group(1).split('.')[-1]
            op = comp_match.group(2)
            val = float(comp_match.group(3))
            if op == '>':
                pred.add_bound(col, lower=val)
            elif op == '>=':
                pred.add_bound(col, lower=val)
            elif op == '<':
                pred.add_bound(col, upper=val)
            elif op == '<=':
                pred.add_bound(col, upper=val)
            elif op == '=':
                pred.add_bound(col, lower=val, upper=val)
            continue

        rev_match = re.match(
            r'([\d.]+)\s*(>=|<=|>|<|=)\s*(\w+(?:\.\w+)?)', cond
        )
        if rev_match:
            val = float(rev_match.group(1))
            op = rev_match.group(2)
            col = rev_match.group(3).split('.')[-1]
            if op == '>':
                pred.add_bound(col, upper=val)
            elif op == '>=':
                pred.add_bound(col, upper=val)
            elif op == '<':
                pred.add_bound(col, lower=val)
            elif op == '<=':
                pred.add_bound(col, lower=val)
            elif op == '=':
                pred.add_bound(col, lower=val, upper=val)

    return pred
