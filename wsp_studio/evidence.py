"""Strict paired behavior and 2×2 intervention summaries from frozen assignment IDs.

Labels are local inputs. Return example IDs, transitions and counts only.
"""
from __future__ import annotations

from collections import Counter
from itertools import product
from math import fsum, isfinite

from .record import tally


def _population(groups,*maps):
    if type(groups) is not dict or not groups or len(groups)>4096:
        raise ValueError("provide a nonempty, bounded ID to group map")
    for table in maps:
        if type(table) is not dict or table.keys() != groups.keys():
            raise ValueError("missing, extra or substituted assignments")
    for field in (*groups.keys(),*groups.values()):
        if type(field) is not str or not field.strip() or not field.isprintable() or len(field)>96:
            raise ValueError("expected a short ID or group")


def predictions(groups, labels, before, after):
    """Compare two complete maps of ID to integer or string class. None means ungraded.

    Missing keys are errors. Never substitute a default outcome for an absent ID.
    """
    _population(groups, labels,before,after)
    pairs, changed, shifts = [],[],[]
    for k,g in groups.items():
        y,b,a=labels[k],before[k],after[k]
        if type(y) not in (int,str) or any(v is not None and type(v) is not type(y) for v in (b,a)):
            raise ValueError("predictions must match label type or be None")
        if type(y) is str and any(v is not None and not v.strip() for v in (y,b,a)):
            raise ValueError("expected a nonempty class name")
        row = dict(id=k,group=g,before=None if b is None else b==y,after=None if a is None else a==y)
        pairs.append(row)
        if b is not None and a is not None and b != a:
            changed.append(k)
            if a!=y and b!=y:
                shifts.append(k)
    return dict(pairs=pairs,counts=tally(pairs,groups),changed_ids=changed,
                wrong_to_wrong_ids=shifts)


def factorial(groups, base, left, right, both, *, margins=None):
    """Compare four correctness maps. Bit order is base, left, right, both.

    Classify only joint-arm rescues. Retain all 16 patterns including harms.
    Optionally pass four aligned maps of continuous scores in the same order.
    """
    arms=(base,left,right,both)
    _population(groups,*arms)
    if margins is not None:
        if type(margins) not in (tuple,list) or len(margins)!=4:
            raise ValueError("expected four margin maps")
        _population(groups,*margins)
    patterns={"".join(p):[] for p in product("01", repeat=4)}
    interaction={}
    for k in groups:
        if not all(type(a[k]) is bool for a in arms):
            raise ValueError("factorial effects require four explicit booleans per ID")
        key="".join(str(int(a[k])) for a in arms)
        patterns[key].append(k)
        if margins is not None:
            v=[a[k] for a in margins]
            if any(type(x) not in (int,float) or not isfinite(x) for x in v):
                raise ValueError("expected finite margins")
            interaction[k]=fsum((v[3],-v[1],-v[2],v[0]))
    counts=Counter({p:len(ids) for p,ids in patterns.items()})
    rescued={kind:patterns[key] for kind,key in (
        ("left_only","0101"),("right_only","0011"),("either","0111"),("joint_only","0001"))}
    lost=[k for k in groups if base[k] and not both[k]]
    return dict(n=len(groups),patterns=patterns,counts=dict(counts),rescued=rescued,lost=lost,
                interaction=interaction,
                mean_interaction=fsum(interaction.values())/len(groups) if interaction else None)
