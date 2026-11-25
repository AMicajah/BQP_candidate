import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse.linalg import eigsh

from shell_mesh import build_mesh
from shell_operator import build_operators

def analyze_mesh(beta, n_theta, n_phi):

    X, tri = build_mesh(beta, n_theta, n_phi)

    W, m, S = build_operators(X, tri)

    print("")
    print(f"beta={beta}")
    print(f"mesh={n_theta}x{n_phi}")
    print("")

    n = S.shape[0]

    print(f"dimension = {n}")
    print(f"nonzeros  = {S.nnz}")

    density = S.nnz / (n*n)

    print(f"density   = {density:.6e}")

    small_eigs = eigsh(S,
                       k=20,
                       which="SM",
                       return_eigenvectors=False)

    small_eigs = np.sort(small_eigs)

    print("\nFirst 20 eigenvalues")

    for i, val in enumerate(small_eigs):
        print(f"{i:2d}: {val:.8e}")

    largest = eigsh(S,
                    k=1,
                    which="LA",
                    return_eigenvectors=False)[0]

    print(f"\nLargest eigenvalue = {largest:.8e}")

    return small_eigs

def plot_spectrum(beta):

    plt.figure(figsize=(8,6))

    for n_theta, n_phi in [
        (8,16),
        (16,32),
        (32,64)
    ]:
    
        eigs = analyze_mesh(
            beta,
            n_theta,
            n_phi
        )
    
        plt.semilogy(
            eigs[1:],   # skip zero eigval
            marker="o",
            label=f"{n_theta}x{n_phi}"
        )
    
    plt.title(f"Spectral Analysis beta={beta}")
    plt.xlabel("Index")
    plt.ylabel("Eigenvalue")
    
    plt.legend()
    
    plt.tight_layout()
    
    plt.show()
    
if __name__ == "__main__":
    plot_spectrum(beta = 0.0)