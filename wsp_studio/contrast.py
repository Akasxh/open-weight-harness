"""Calibrate last-layer feature ablations from a binary vocabulary contrast.

This module never runs a model. Supply the final normalized state and two
unembedding rows. Use a separate confirmation set and verify the actual logits.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import numpy as np


def _array(x, rank):
    v=np.asarray(x)
    if v.ndim!=rank or v.dtype.kind not in "fiu" or not v.size or not np.isfinite(v).all():
        raise ValueError("expected a finite, nonempty real array")
    return v.astype(np.float64, copy=False)


@dataclass(frozen=True)
class Selection:
    """Ordered physical indices for three policies. A one-feature plan can tie."""
    adverse: tuple[int,...]
    single: tuple[int,...]
    weight: tuple[int,...]
    contributions: tuple[float,...]

    @property
    def distinct(self):
        return len({frozenset(v) for v in (self.adverse,self.single,self.weight)})==3


def select(hidden, unembedding, labels, gain, *, limit=16):
    """Order adverse coordinates for class 0 (+1) versus class 1 (−1).

    hidden contains one post-normalization state per example. unembedding
    contains the two corresponding rows. Labels must be balanced and explicit.
    Returns an empty adverse set when all estimated contributions are nonnegative.
    """
    z,u,w=_array(hidden,2),_array(unembedding,2),_array(gain,1)
    n,d=z.shape
    y=_array(labels,1)
    if u.shape!=(2,d) or w.shape!=(d,) or y.shape!=(n,):
        raise ValueError("expected hidden [n,d], two [d] rows, gain [d] and labels [n]")
    if not np.all((y==1)|(y==-1)) or np.sum(y)!=0:
        raise ValueError("expected an equal number of +1 and -1 labels")
    if type(limit) is not int or not 1<=limit<=64:
        raise ValueError("choose 1 to 64 features")
    with np.errstate(over="raise", invalid="raise"):
        diff=u[0]-u[1]
        scores=diff*(z*y[:,None]).sum(axis=0)/n
        magnitude=np.abs(w*diff)
    eligible=[i for i in range(d) if w[i]!=0]
    adverse=tuple(sorted((i for i in eligible if scores[i]<0),key=lambda j:(scores[j],j))[:limit])
    weight=tuple(sorted(eligible,key=lambda j:(-magnitude[j],j))[:len(adverse)])
    return Selection(adverse,adverse[:1],weight,tuple(float(x) for x in scores))


def zero_parameters(model, path, indices):
    """Return reversible zero edits for the scale and any nonzero additive bias.

    The caller must check that this is an ordinary diagonal normalization layer
    with no other read paths. The adapter refuses shared storage.
    """
    from .torch_edit import propose
    if not isinstance(indices,(tuple,list)) or not 1<=len(indices)<=64:
        raise ValueError("select 1 to 64 distinct indices")
    if any(type(i) is not int or i<0 for i in indices) or len(set(indices))!=len(indices):
        raise ValueError("invalid or repeated feature index")
    mod=model.get_submodule(path)
    w=mod.weight
    if w.ndim!=1 or max(indices)>=w.numel() or any(float(w.detach()[i])==0 for i in indices):
        raise ValueError("expected live one-dimensional scales")
    patches=[propose(model,path+".weight",{i:0 for i in indices})]
    bias=getattr(mod,"bias",None)
    if bias is not None:
        if bias.shape!=w.shape:
            raise ValueError("shift and gain shapes differ")
        coords={i:0 for i in indices if float(bias.detach()[i])!=0}
        if coords:
            patches.append(propose(model,path+".bias",coords))
    return tuple(patches)


@contextmanager
def apply_set(model, patches, *, run=None):
    """Apply distinct parameter edits on a dedicated model, restore in reverse."""
    from .torch_edit import branch
    patches=tuple(patches)
    if not patches or len({p.name for p in patches})!=len(patches):
        raise ValueError("expected distinct edited parameter names")
    with ExitStack() as stack:
        yield tuple(stack.enter_context(branch(model,p,run=run)) for p in patches)
