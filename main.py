"""Run credit.py (its asserts are the checks), draw the figure, write generated/values.tex and table.tex."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import credit

GEN, FIG = os.path.join(credit.ROOT, "generated"), os.path.join(credit.ROOT, "figures")
os.makedirs(GEN, exist_ok=True); os.makedirs(FIG, exist_ok=True)
o = credit.run()

m = {}
f4 = lambda v: f"{v:.4f}"
t2 = o["t2"]
m.update(TtwoRF=f4(t2["pRF"]), TtwoRT=f4(t2["pRT"]), TtwoMCRF=f4(t2["mc_rf"]), TtwoMCRT=f4(t2["mc_rt"]))
m.update(DzeroRF=f4(o["d0_RF"]), DzeroPzero=f4(o["d0_p0"]), NegGap=f"{o['neg_gap']:.5f}")
c = o["const"]; m.update(ConstRF=f4(c["rf"]), ConstRT=f4(c["rt"]))
last = o["table"][-1]; m.update(ThirtyRF=f4(last["pRF"]), ThirtyPzero=f4(last["p0"]))
with open(os.path.join(GEN, "values.tex"), "w") as fh:
    for k, v in m.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

rows = [f"{r['T']} & {r['Qdef']:.4f} & {r['p0']:.4f} & {r['p1']:.4f} & {r['pRT']:.4f} & {r['pRF']:.4f} & {r['gap']:.4f}"
        f" & {r['mc_rt']:.4f} & {r['mc_rf']:.4f}\\\\" for r in o["table"]]
with open(os.path.join(GEN, "table.tex"), "w") as fh:
    fh.write("\\begin{tabular}{rrrrrrrrr}\\toprule $T$ & $\\mathbb Q[\\tau\\le T]$ & $p_0$ & $p_1$ & $p_1^{RT}$ & $p_1^{RF}$ & RF$-$RT"
             " & MC RT & MC RF\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")

INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
cv = o["curve"]
fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9))
a.plot(cv["T"], cv["p0"], color="#7f7f7f", lw=1.6, ls="--", label=r"$p_0$ default-free")
a.plot(cv["T"], cv["pRF"], color="#CC0000", lw=2.0, label=r"$p_1^{RF}$")
a.plot(cv["T"], cv["pRT"], color="#1f4e8c", lw=2.0, label=r"$p_1^{RT}$")
a.plot(cv["T"], cv["p1"], color=INK, lw=1.2, ls=":", label=r"$p_1$ zero recovery")
a.set_xlabel("maturity $T$ (years)"); a.set_ylabel("price at $t=0$"); a.legend(frameon=False, fontsize=9)
a.set_title("Prices, Weibull hazard of lecture 10", loc="left", color=INK)
b.plot(cv["T"], cv["gap"], color=INK, lw=2.0)
b.set_xlabel("maturity $T$ (years)"); b.set_ylabel(r"$p_1^{RF}-p_1^{RT}$")
b.set_title("Value of getting the recovery early", loc="left", color=INK)
for ax in (a, b):
    ax.grid(color="#e6e5e0", lw=0.7); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "rf_vs_rt.pdf")); fig.savefig(os.path.join(FIG, "rf_vs_rt.png"), dpi=170)
print(m)
