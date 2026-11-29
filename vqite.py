"""
Variational imaginary-time evolution (VarQITE) implementation.

The module contains:

    QAnsatz
        Qiskit implementation used for circuit statistics and validation.

    FastAnsatz
        NumPy implementation of the same circuit used for optimization
        and imaginary-time evolution.

The variational state is evolved using a McLachlan imaginary-time update
and integrated with RK4.
"""

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector, SparsePauliOp


class QAnsatz:
    def __init__(self, nq, L):
        self.nq, self.L, self.p = nq, L, nq*(L+1)
        self.theta = ParameterVector("t", self.p)
        t = np.array(self.theta, dtype=object).reshape(L+1, nq)
        qc = QuantumCircuit(nq)
        for l in range(L+1):
            for q in range(nq):                     # Remeber Little Endian convention:
                qc.ry(t[l, q], nq-1-q)              # logical q -> Qiskit qubit nq-1-q
            if l < L:
                for q in range(nq-1):
                    qc.cx(nq-1-q, nq-2-q)           # logical q -> q+1
        self.qc = qc
    def bound(self, th):
        return self.qc.assign_parameters({self.theta[i]: float(th[i]) for i in range(self.p)})
    def state(self, th):
        return Statevector(self.bound(th)).data.real
    def shifted(self, th, i, d):
        t = th.copy(); t[i] += d; return self.state(t)
    def stats(self, seed=0):
        # Gate counts / depth after transpiling to a typical native gate set.
        th = np.random.default_rng(seed).uniform(0.3, 2.8, self.p)
        tc = transpile(self.bound(th), basis_gates=["rz", "sx", "x", "cx"], optimization_level=1)
        ops = dict(tc.count_ops())
        return dict(depth=tc.depth(), cx=ops.get("cx", 0), total=sum(ops.values()), ops=ops)

class QAnsatzRing:
    def __init__(self, nq, L):
        self.nq, self.L, self.p = nq, L, nq*(L+1)
        self.theta = ParameterVector("t", self.p)
        t = np.array(self.theta, dtype=object).reshape(L+1, nq)
        qc = QuantumCircuit(nq)
        for l in range(L+1):
            for q in range(nq):                     # Remeber Little Endian convention:
                qc.ry(t[l, q], nq-1-q)              # logical q -> Qiskit qubit nq-1-q
            if l < L:
                for q in range(nq-1):
                    qc.cx(
                        nq-1-q,
                        nq-2-q
                    )
                
                qc.cx(
                    0,
                    nq-1
                )         # logical q -> q+1
        self.qc = qc
    def bound(self, th):
        return self.qc.assign_parameters({self.theta[i]: float(th[i]) for i in range(self.p)})
    def state(self, th):
        return Statevector(self.bound(th)).data.real
    def shifted(self, th, i, d):
        t = th.copy(); t[i] += d; return self.state(t)
    def stats(self, seed=0):
        # Gate counts / depth after transpiling to a typical native gate set.
        th = np.random.default_rng(seed).uniform(0.3, 2.8, self.p)
        tc = transpile(self.bound(th), basis_gates=["rz", "sx", "x", "cx"], optimization_level=1)
        ops = dict(tc.count_ops())
        return dict(depth=tc.depth(), cx=ops.get("cx", 0), total=sum(ops.values()), ops=ops)

def pauli_op(S, tol=1e-10):
    # S as a SparsePauliOp. len(op) -> number of Pauli terms.
    return SparsePauliOp.from_operator(S.toarray()).simplify(atol=tol)

class FastAnsatz:
    def __init__(self, nq, L):
        self.nq, self.L, self.N, self.p = nq, L, 2**nq, nq*(L+1)
        idx = np.arange(self.N)
        self.cx = [idx ^ (((idx >> (nq-1-q)) & 1) << (nq-2-q)) for q in range(nq-1)]   # CNOT(q -> q+1), Qiskit bit order
    def _ry(self, V, ang, q):
        B = V.shape[0]; st = np.moveaxis(V.reshape((B,)+(2,)*self.nq), q+1, 1)
        shp = (B,)+(1,)*(self.nq-1); c = np.cos(ang/2).reshape(shp); s = np.sin(ang/2).reshape(shp)
        out = np.stack([c*st[:, 0]-s*st[:, 1], s*st[:, 0]+c*st[:, 1]], axis=1)
        return np.moveaxis(out, 1, q+1).reshape(B, -1)
    def batch(self, th, shift):
        # Row i (i<p): circuit with angle i moved by `shift`.  Row p: unshifted circuit.
        B = self.p+1; V = np.zeros((B, self.N)); V[:, 0] = 1.0
        th = th.reshape(self.L+1, self.nq)
        for l in range(self.L+1):
            for q in range(self.nq):
                ang = np.full(B, th[l, q]); ang[l*self.nq+q] += shift
                V = self._ry(V, ang, q)
            if l < self.L:
                for f in self.cx: V = V[:, f]
        return V
    def state(self, th):
        return self.batch(th, 0.0)[-1]
    def phi_and_V(self, th):
        # phi, and V[:, i] = phi(theta + pi e_i)
        R = self.batch(th, np.pi); return R[-1], R[:-1].T

class FastAnsatzRing(FastAnsatz):

    def __init__(self, nq, L):

        super().__init__(nq, L)

        idx = np.arange(self.N)

        ring = idx.copy()

        control_bit = idx & 1

        ring = ring ^ (
            control_bit << (nq - 1)
        )

        self.cx.append(ring)
    
def fit_state(ans, target, starts=3, maxiter=300, seed=0):
    t = target/np.linalg.norm(target); rng = np.random.default_rng(seed); best = None
    def fg(th):
        phi, V = ans.phi_and_V(th); ov = phi @ t
        return 1-ov**2, -2*ov*(0.5*V.T @ t)
    for _ in range(starts):
        r = minimize(fg, rng.uniform(-1.5, 1.5, ans.p), jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter))
        if best is None or r.fun < best.fun: best = r
    return best.x, 1-best.fun

def rhs(ans, S, y, rcond, param_shift=False):
    th = y[:-1]; phi, V = ans.phi_and_V(th); Sphi = S @ phi; E0 = float(phi @ Sphi)
    if param_shift:      # hardware-style: E(th+pi/2) - E(th-pi/2) from shifted circuits
        Ep = ans.batch(th, np.pi/2)[:-1]; Em = ans.batch(th, -np.pi/2)[:-1]
        dE = 0.5*((Ep*(S @ Ep.T).T).sum(1) - (Em*(S @ Em.T).T).sum(1))   # E_i = <phi_i|S|phi_i> per row
    else:                # statevector shortcut, same quantity: dE_i = 2<d_i phi|S|phi> = V_i . S phi
        dE = V.T @ Sphi
    A = 0.25*(V.T @ V)
    thd = np.linalg.lstsq(A, -0.5*dE, rcond=rcond)[0]
    return np.append(thd, -E0)

def run_vqite(ans, S, th0, s_grid, ds=0.005, rcond=1e-6, param_shift=False):
    y = np.append(th0, 0.0); s = 0.0; out = {}
    f = lambda z: rhs(ans, S, z, rcond, param_shift)
    for sf in s_grid:
        n = max(1, int(round((sf-s)/ds))); h = (sf-s)/n
        for _ in range(n):
            k1 = f(y); k2 = f(y+h/2*k1); k3 = f(y+h/2*k2); k4 = f(y+h*k3)
            y = y + h/6*(k1+2*k2+2*k3+k4)
        s = sf; out[sf] = (ans.state(y[:-1]), float(np.exp(y[-1])), y[:-1].copy())
    return out