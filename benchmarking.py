import time
import pandas as pd
from shell_mesh import build_mesh
from shell_operator import build_operators, initial_state
from shell_reference import evolve, quantities

def bad_solver_no_evolution(result):

    psi_bad = result["psi0"]

    hf_bad, nr_bad = quantities(
        result["X"],
        result["m"],
        result["psi0"],
        psi_bad
    )

    return hf_bad, nr_bad

def run_reference(beta, n_theta, n_phi, s):

    X, tri = build_mesh(beta, n_theta, n_phi)

    W, m, S = build_operators(X, tri)

    u0, psi0 = initial_state(X, m)

    t0 = time.perf_counter()

    psi = evolve(S, psi0, s)

    runtime = time.perf_counter() - t0

    hf, nr = quantities(
        X,
        m,
        psi0,
        psi
    )

    return {
        "vertices": len(X),
        "runtime": runtime,
        "X": X,
        "m": m,
        "S": S,
        "psi0": psi0,
        "psi": psi,
        "heat_fraction": hf,
        "norm_retention": nr
    }

def compute_errors(
    ref_heat,
    ref_norm,
    test_heat,
    test_norm
):
    return {
        "heat_error":
            abs(ref_heat - test_heat),
        "norm_error":
            abs(ref_norm - test_norm)
    }
        
def benchmark_reference():
    
    rows = []
    for beta in [0.0, 0.2]:
        for n_theta, n_phi in [
            (8,16),
            (16,32),
            (32,64)
        ]:

            for s in [0.1, 1.0]:

                result = run_reference(
                    beta,
                    n_theta,
                    n_phi,
                    s
                )

                rows.append({
                    "beta": beta,
                    "mesh": f"{n_theta}x{n_phi}",
                    "vertices": result["vertices"],
                    "s": s,
                    "runtime": result["runtime"],
                    "heat_fraction": result["heat_fraction"],
                    "norm_retention": result["norm_retention"]
                })
    df = pd.DataFrame(rows)

    return df
    
def benchmark_bad_solver():

    ref = run_reference(
        beta=0.0,
        n_theta=16,
        n_phi=32,
        s=1.0
    )

    hf_bad, nr_bad = bad_solver_no_evolution(ref)

    errors = compute_errors(
        ref["heat_fraction"],
        ref["norm_retention"],
        hf_bad,
        nr_bad
    )

    print("Bad Solver Results")
    print(f"Heat Error: {errors['heat_error']:.6f}")
    print(f"Norm Error: {errors['norm_error']:.6f}")
    print("")
    
def main():

    benchmark_bad_solver()

    df = benchmark_reference()
    
    df.to_csv(
    "reference_benchmark.csv",
    index=False
    )   

    print(df)
    
if __name__ == "__main__":

    main()