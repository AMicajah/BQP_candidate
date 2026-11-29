"""
Run VQITE benchmarking experiments.

The script generates VQITE results for different:
    - shell geometries (beta)
    - mesh sizes
    - ansatz depths

Outputs are saved to results_qiskit.csv.

Command-line options:
    quick       Run only the smallest mesh.
    verify      Verify FastAnsatz against the Qiskit implementation.
    pauli       Compute Pauli-term counts.
    paramshift  Use parameter-shift gradients.
    ring        Use ring-entangling ansatz instead of ladder connectivity.
"""

import sys, time, numpy as np
import pandas as pd
from shell_mesh import build_mesh
from shell_operator import build_operators, initial_state
from shell_reference import evolve, quantities
from vqite import (
    QAnsatz,
    QAnsatzRing,
    FastAnsatz,
    FastAnsatzRing,
    pauli_op,
    fit_state,
    run_vqite,
)

VERIFY = "verify" in sys.argv
COUNT_PAULIS = "pauli" in sys.argv
USE_RING = "ring" in sys.argv

DS, RCOND = 0.005, 1e-6
meshes = [(8, 16)] if "quick" in sys.argv else [(8, 16), (16, 32), (32, 64)]
depths = [1, 2, 4, 8]
cols = ["ansatz", "beta","nq","L","n_params","cx_count","depth","runtime_fit",
"runtime_vqite", "runtime_total", "init_fidelity","pauli_terms","s",
        "heat_ref","heat_vqite","err_heat","norm_ref","norm_vqite","err_norm","fidelity_vs_exact"]

def main():
    rows = []
    for beta in (0.0, 0.2):
        for nt, nph in meshes:
            X, tri = build_mesh(beta, nt, nph); W, m, S = build_operators(X, tri); u0, psi0 = initial_state(X, m)
            nq = int(np.log2(nt*nph)); n0 = np.linalg.norm(psi0); 
            if COUNT_PAULIS:
                nterms = len(pauli_op(S))
            else:
                nterms = np.nan
                
            for L in depths:
                t0 = time.time() 
                if USE_RING:
                    qa = QAnsatzRing(nq, L)
                    fa = FastAnsatzRing(nq, L)
                    ansatz_name = "ring"
                else:
                    qa = QAnsatz(nq, L)
                    fa = FastAnsatz(nq, L)
                    ansatz_name = "ladder"
                
                st = qa.stats()

                t_fit0 = time.perf_counter()
                th, F = fit_state(fa, psi0)
                runtime_fit = time.perf_counter() - t_fit0
                if VERIFY:
                    assert np.abs(qa.state(th)-fa.state(th)).max() < 1e-9, "fast engine disagrees with Qiskit circuit"
                t_v0 = time.perf_counter()
    
                out = run_vqite(
                    fa,
                    S,
                    th,
                    [0.1, 1.0],
                    ds=DS,
                    rcond=RCOND,
                    param_shift="paramshift" in sys.argv
                )
                
                runtime_vqite = time.perf_counter() - t_v0
                runtime_total = runtime_fit + runtime_vqite
                
                for s, (phi, nr, _) in out.items():
                    ex = evolve(S, psi0, s); hr, nrr = quantities(X, m, psi0, ex)
                    hv, _ = quantities(X, m, psi0, n0*nr*phi); fid = abs(phi @ ex)/np.linalg.norm(ex)
                    rows.append([
                        ansatz_name,
                        beta,
                        nq,
                        L,
                    
                        fa.p,
                        st["cx"],
                        st["depth"],
                    
                        runtime_fit,
                        runtime_vqite,
                        runtime_total,
                    
                        F,
                        nterms,
                        s,
                    
                        hr,
                        hv,
                        abs(hv-hr),
                    
                        nrr,
                        nr,
                        abs(nr-nrr),
                    
                        fid
                    ])
                    print(beta, nq, L, s, "err_heat %.2e err_norm %.2e fid %.5f" % (abs(hv-hr), abs(nr-nrr), fid), flush=True)
                print("   L=%d done in %.1fs" % (L, time.time()-t0), flush=True)
        
    
    df = pd.DataFrame(
        rows,
        columns=cols
    )
    
    print(df.head())
    print(f"Dataframe shape: {df.shape}")
    
    filename = (
    "results_ring.csv"
    if USE_RING
    else "results_vqite.csv"
    )
    
    df.to_csv(
        filename,
        index=False
    )
    
    print(
        f"Saved {len(df)} rows "
        f"to {filename}"
    )
    
if __name__ == "__main__":
    main()
    
    