import sys
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

SHOW_ALL = len(sys.argv) == 1

SHOW_LADDER = SHOW_ALL or "ladder" in sys.argv
SHOW_COMPARE = SHOW_ALL or "compare" in sys.argv
SHOW_TABLE = SHOW_ALL or "table" in sys.argv

SHOW_HEAT = SHOW_ALL or "heat" in sys.argv
SHOW_NORM = SHOW_ALL or "norm" in sys.argv
SHOW_FIDELITY = SHOW_ALL or "fidelity" in sys.argv
SHOW_RUNTIME = SHOW_ALL or "runtime" in sys.argv

ladder = pd.read_csv("results_vqite.csv")
ring = pd.read_csv("results_ring.csv")

BETAS = [0.0, 0.2]
TIMES = [0.1, 1.0]

def get_subset(df, beta, s):
    return ladder[
        (df["beta"] == beta)
        & (df["s"] == s)
    ]


def plot_metric(df, beta, column, ylabel,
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
        sub = get_subset(df, beta, s)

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
    
if SHOW_LADDER and SHOW_HEAT:
    # Figure 1: Heat Error vs Depth
    for beta in BETAS:
        for s in TIMES:
    
            plot_metric(
                ladder, 
                beta,
                s=s,
                column="err_heat",
                ylabel="Heat Fraction Error",
                title_prefix="Heat Error vs Depth",
                logy=True,
            )
    
if SHOW_LADDER and SHOW_FIDELITY:
    # Figure 2: Fidelity vs Depth
    for beta in BETAS:
        for s in TIMES:
    
            plot_metric(
                ladder,
                beta,
                s=s,
                column="fidelity_vs_exact",
                ylabel="Fidelity",
                title_prefix="Fidelity vs Depth"
            )
if SHOW_LADDER and SHOW_RUNTIME:
    # Figure 3: Runtime vs Depth
    for beta in BETAS:
            plot_metric(
                ladder,
                beta,
                s=None,
                column="runtime_total",
                ylabel="Runtime (s)",
                title_prefix="Runtime vs Depth"
            )

if SHOW_LADDER and SHOW_NORM:
    # Figure 4: Norm Retention vs Depth
    for beta in BETAS:
        for s in TIMES:
            plot_metric(
                ladder,
                beta,
                s=s,
                column="err_norm",
                ylabel="Norm Retention Error",
                title_prefix="Norm Error vs Depth"
            )
            
if SHOW_COMPARE and SHOW_HEAT:
    # Comparison Plot 1: Heat Error Comparison Ring vs Ladder
    for beta in BETAS:
        for s in TIMES:
    
            plt.figure(figsize=(7, 5))
    
            for nq in sorted(ladder["nq"].unique()):
    
                tmp_l = ladder[
                    (ladder["beta"] == beta)
                    & (ladder["s"] == s)
                    & (ladder["nq"] == nq)
                ]
    
                tmp_r = ring[
                    (ring["beta"] == beta)
                    & (ring["s"] == s)
                    & (ring["nq"] == nq)
                ]
    
                plt.semilogy(
                    tmp_l["L"],
                    tmp_l["err_heat"],
                    "o-",
                    label=f"Ladder {nq} qubits"
                )
    
                plt.semilogy(
                    tmp_r["L"],
                    tmp_r["err_heat"],
                    "s--",
                    label=f"Ring {nq} qubits"
                )
    
            plt.xlabel("Ansatz Depth L")
            plt.ylabel("Heat Fraction Error")
            plt.title(
                f"Ring vs Ladder Heat Error\n"
                f"beta={beta}, s={s}"
            )
    
            plt.legend()
            plt.tight_layout()

if SHOW_COMPARE and SHOW_FIDELITY:
    # Comparison Plot 2: Fidelity vs Exact for Ladder and Ring Ansatz
    for beta in BETAS:
        for s in TIMES:
    
            plt.figure(figsize=(7,5))
    
            for nq in sorted(ladder["nq"].unique()):
    
                tmp_l = ladder[
                    (ladder["beta"] == beta)
                    & (ladder["s"] == s)
                    & (ladder["nq"] == nq)
                ]
    
                tmp_r = ring[
                    (ring["beta"] == beta)
                    & (ring["s"] == s)
                    & (ring["nq"] == nq)
                ]
    
                plt.plot(
                    tmp_l["L"],
                    tmp_l["fidelity_vs_exact"],
                    "o-",
                    label=f"Ladder {nq}q"
                )
    
                plt.plot(
                    tmp_r["L"],
                    tmp_r["fidelity_vs_exact"],
                    "s--",
                    label=f"Ring {nq}q"
                )
    
            plt.xlabel("Ansatz Depth")
            plt.ylabel("Fidelity")
            plt.title(
                f"Ring vs Ladder Fidelity\n"
                f"beta={beta}, s={s}"
            )
    
            plt.legend()
            plt.tight_layout()

if SHOW_COMPARE and SHOW_RUNTIME:
    # Comparison Plot 3: Runtime Ring vs Ladder
    for beta in BETAS:
    
        plt.figure(figsize=(7,5))
    
        for nq in sorted(ladder["nq"].unique()):
    
            tmp_l = ladder[
                (ladder["beta"] == beta)
                & (ladder["s"] == 1.0)
                & (ladder["nq"] == nq)
            ]
    
            tmp_r = ring[
                (ring["beta"] == beta)
                & (ring["s"] == 1.0)
                & (ring["nq"] == nq)
            ]
    
            plt.plot(
                tmp_l["L"],
                tmp_l["runtime_total"],
                "o-",
                label=f"Ladder {nq}q"
            )
    
            plt.plot(
                tmp_r["L"],
                tmp_r["runtime_total"],
                "s--",
                label=f"Ring {nq}q"
            )
    
        plt.xlabel("Ansatz Depth")
        plt.ylabel("Runtime (s)")
        plt.title(
            f"Runtime Comparison\n"
            f"beta={beta}"
        )
    
        plt.legend()
        plt.tight_layout()
        
plt.show()

if SHOW_COMPARE and SHOW_NORM:
    # Comparison Plot 4: Norm Error Comparison Ring vs Ladder
    for beta in BETAS:
        for s in TIMES:
    
            plt.figure(figsize=(7, 5))
    
            for nq in sorted(ladder["nq"].unique()):
    
                tmp_l = ladder[
                    (ladder["beta"] == beta)
                    & (ladder["s"] == s)
                    & (ladder["nq"] == nq)
                ]
    
                tmp_r = ring[
                    (ring["beta"] == beta)
                    & (ring["s"] == s)
                    & (ring["nq"] == nq)
                ]
    
                plt.semilogy(
                    tmp_l["L"],
                    tmp_l["err_norm"],
                    "o-",
                    label=f"Ladder {nq} qubits"
                )
    
                plt.semilogy(
                    tmp_r["L"],
                    tmp_r["err_norm"],
                    "s--",
                    label=f"Ring {nq} qubits"
                )
    
            plt.xlabel("Ansatz Depth L")
            plt.ylabel("Norm Retention Error")
            plt.title(
                f"Ring vs Ladder Norm Error\n"
                f"beta={beta}, s={s}"
            )
    
            plt.legend()
            plt.tight_layout()

if SHOW_TABLE:
    # Table 1: classical baseline runtimes (mean over s = 0.1 and 1.0)
    ref = pd.read_csv("reference_benchmark.csv")

    t1 = (
        ref.groupby(["beta", "mesh", "vertices"], as_index=False)["runtime"]
        .mean()
        .sort_values(["beta", "vertices"])
    )
    t1["qubits"] = np.log2(t1["vertices"]).round().astype(int)

    lines = [r"\hline $\beta$ & Mesh & Vertices & Qubits & Runtime (s)\\", r"\hline"]
    prev_beta = None
    for _, r in t1.iterrows():
        if prev_beta is not None and r["beta"] != prev_beta:
            lines.append(r"\hline")
        prev_beta = r["beta"]
        mesh = r["mesh"].replace("x", r"$\times$")
        lines.append(
            f"{r['beta']:.1f} & {mesh} & {int(r['vertices'])} & "
            f"{r['qubits']} & {r['runtime']:.6f} \\\\"
        )
    lines.append(r"\hline")

    print("\n".join(lines))