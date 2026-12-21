"""First-exit classification in the source cup's local frame."""
import numpy as np


def exits(previous, current, active, wall):
    def crossing(axis, sign, plane):
        start, end = sign*previous[:,axis], sign*current[:,axis]
        fraction = np.full(len(current), np.inf)
        np.divide(plane-start,end-start,out=fraction,where=(start<=plane)&(end>plane))
        return fraction
    rim = crossing(2,1,.085)
    solid = np.minimum.reduce([crossing(0,1,.025+wall),crossing(0,-1,.025+wall),
        crossing(1,1,.025+wall),crossing(1,-1,.025+wall),crossing(2,-1,wall)])
    leakage = active & (solid<rim)
    poured = active & (rim<=solid) & np.isfinite(rim)
    return leakage, poured
