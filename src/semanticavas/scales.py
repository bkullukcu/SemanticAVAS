"""Declared rating-scale semantics. Raw ratings are never silently reversed."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ScaleSpec:
    name: str
    minimum: float = 0.
    maximum: float = 100.
    direction: str = "higher_is_more"

    def __post_init__(self):
        lo, hi = float(self.minimum), float(self.maximum)
        if not isinstance(self.name,str) or not self.name or not np.isfinite([lo,hi]).all() or lo >= hi:
            raise ValueError("invalid scale name or bounds")
        if self.direction not in ("higher_is_more","higher_is_less"):
            raise ValueError("invalid scale direction")
        object.__setattr__(self,"minimum",lo)
        object.__setattr__(self,"maximum",hi)

    @property
    def width(self):
        return self.maximum-self.minimum

    def validate(self, values, *, allow_missing=False):
        a=np.asarray(values,float)
        observed=a[~np.isnan(a)] if allow_missing else a
        if not np.isfinite(observed).all() or np.any((observed<self.minimum)|(observed>self.maximum)):
            raise ValueError(f"{self.name}: ratings outside declared {self.minimum:g}–{self.maximum:g} scale bounds")
        return a

    def normalize(self, values, *, orient=False):
        z=(self.validate(values)-self.minimum)/self.width
        return 1-z if orient and self.direction=="higher_is_less" else z


def resolve_scales(names, specs=None):
    names=list(names)
    if not names or len(set(names))!=len(names):
        raise ValueError("unique scales required")
    if specs is None:
        return {name:ScaleSpec(name) for name in names}
    if set(names)-set(specs):
        raise ValueError("scale specifications must cover selected scales")
    result={}
    for name in names:
        item=specs[name]
        if isinstance(item,ScaleSpec):
            spec=item
        elif isinstance(item,dict):
            spec=ScaleSpec(name,item["min"],item["max"],item.get("direction","higher_is_more"))
        else:
            spec=ScaleSpec(name,*item)
        if spec.name!=name:
            raise ValueError("scale name mismatch")
        result[name]=spec
    return result


def target_loss(values,target,weights,widths):
    """Weighted squared target distance in scale-width units."""
    a,t,w,r=(np.asarray(v,float) for v in (values,target,weights,widths))
    if (t.ndim!=1 or w.shape!=t.shape or r.shape!=t.shape or a.ndim<1 or a.shape[-1]!=len(t)
            or not all(np.isfinite(v).all() for v in (a,t,w,r))
            or np.any(w<0) or w.sum()<=0 or np.any(r<=0)):
        raise ValueError("invalid target/weights/widths or nonfinite means")
    return np.sum(w*((a-t)/r)**2,axis=-1)/w.sum()


def normalized_mae(prediction,truth,bounds=None):
    error=np.abs(np.asarray(prediction)-np.asarray(truth))
    if bounds is not None:
        lo,hi=map(np.asarray,bounds)
        error=error/(hi-lo)
    return float(error.mean())
