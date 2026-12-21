"""Exact lumped evolution between contact updates (constant conductances and heater powers)."""
import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import expm_multiply


def advance(temperature, capacity, ambient, loss, power, fixed, pairs, dt):
    """Return temperatures and signed external energy [heater input, ambient loss] in joules."""
    n = len(capacity)
    i, j, conductance = pairs
    net = coo_matrix((np.r_[conductance, conductance], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    net -= diags(np.asarray(net.sum(axis=1)).ravel() + loss)
    mobility = (~fixed) / capacity
    # At a thermostat the external supply cancels all conduction and ambient flux.
    heater = csr_matrix(-np.asarray(fixed.astype(float) @ net).reshape(1, n))
    matrix = bmat([[diags(mobility) @ net, csr_matrix((power * mobility)[:, None]), csr_matrix((n, 2))],
                   [csr_matrix((1, n)), csr_matrix((1, 1)), csr_matrix((1, 2))],
                   [heater, csr_matrix([[power.sum()]]), csr_matrix((1, 2))],
                   [csr_matrix(loss[None, :]), csr_matrix((1, 1)), csr_matrix((1, 2))]], format='csr')
    result = expm_multiply(matrix * dt, np.r_[temperature - ambient, 1., 0., 0.])
    return result[:n] + ambient, result[-2:]
