import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results_qiskit.csv")

BETAS = [0.0, 0.2]
TIMES = [0.1, 1.0]

def get_subset(beta, s):
    return df[
        (df["beta"] == beta)
        & (df["s"] == s)
    ]


def plot_metric(beta, column, ylabel,
                title_prefix,
                logy=False,
                s=None):

    plt.figure(figsize=(6, 4))

    if s is None:
        sub = df[
            (df["beta"] == beta)
            & (df["s"] == 1.0)
        ]
    else:
        sub = get_subset(beta, s)

    for nq in sorted(sub["nq"].unique()):

        tmp = sub[sub["nq"] == nq]

        if logy:
            plt.semilogy(
                tmp["L"],
                tmp[column],
                marker="o",
                label=f"{nq} qubits"
            )
        else:
            plt.plot(
                tmp["L"],
                tmp[column],
                marker="o",
                label=f"{nq} qubits"
            )

    plt.xlabel("Ansatz Depth L")
    plt.ylabel(ylabel)
    
    if s is None:
        title = f"{title_prefix}\nbeta={beta}"
    else:
        title = f"{title_prefix}\nbeta={beta}, s={s}"
    
    plt.title(title)

    plt.legend()
    plt.tight_layout()
    
# Figure 1: Heat Error vs Depth
for beta in BETAS:
    for s in TIMES:

        plot_metric(
            beta,
            s=s,
            column="err_heat",
            ylabel="Heat Fraction Error",
            title_prefix="Heat Error vs Depth",
            logy=True,
        )

# Figure 2: Fidelity vs Depth
for beta in BETAS:
    for s in TIMES:

        plot_metric(
            beta,
            s=s,
            column="fidelity_vs_exact",
            ylabel="Fidelity",
            title_prefix="Fidelity vs Depth"
        )

# Figure 3: Runtime vs Depth
for beta in BETAS:
        plot_metric(
            beta,
            s=None,
            column="runtime_total",
            ylabel="Runtime (s)",
            title_prefix="Runtime vs Depth"
        )

plt.show()