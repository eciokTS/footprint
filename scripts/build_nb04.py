"""Builds notebooks/04_generalization.ipynb (run from the repo root: python scripts/build_nb04.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md = lambda s: nbf.v4.new_markdown_cell(s.strip())
code = lambda s: nbf.v4.new_code_cell(s.strip())

nb.cells = [
md("""
# 04 · Generalization to held-out designs

1. **Held-out glazing levels:** all buildings with 10% glazing (or 25%) removed from training and used as the test set.
2. **Leave one shape out:** each of the 12 shapes held out in turn (12 trainings). The shapes at each end of a height's
   range are labeled *extrapolation*, the inner ones *interpolation*.

Training recipe as in notebook 02; linear regression is fit on the same rows.
"""),
code("""
import sys; sys.path.insert(0, "../src")
import json, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from footprint import data, model as M, plotstyle as ps
ps.apply()
df = data.load()

def fit_and_score(train_df, test_df, seed=0):
    \"\"\"Train the network (15% of train_df held for early stopping) and linear regression; MAE on test_df.\"\"\"
    tr, va = train_test_split(train_df, test_size=0.15, random_state=seed)
    xs = data.Standardizer().fit(tr[data.FEATURES]); ys = data.Standardizer().fit(tr[data.TARGETS])
    X = lambda d: xs.transform(d[data.FEATURES]); Y = lambda d: ys.transform(d[data.TARGETS])
    torch.manual_seed(seed)
    net, hist = M.train(M.EnergyNet(hidden=64, dropout=0.1), X(tr), Y(tr), X(va), Y(va),
                        lr=1e-3, l2=0.0, lr_decay=0.999, patience=150, batch=32, seed=seed, verbose=False)
    net.eval()
    with torch.no_grad():
        p = ys.inverse(net(torch.tensor(X(test_df))).numpy())
    lp = LinearRegression().fit(train_df[data.FEATURES], train_df[data.TARGETS]).predict(test_df[data.FEATURES])
    t = test_df[data.TARGETS].values
    return {"NN heating": mean_absolute_error(t[:, 0], p[:, 0]), "NN cooling": mean_absolute_error(t[:, 1], p[:, 1]),
            "linear heating": mean_absolute_error(t[:, 0], lp[:, 0]), "linear cooling": mean_absolute_error(t[:, 1], lp[:, 1]),
            "n train": len(train_df), "n test": len(test_df)}
"""),
md("## Held-out glazing levels"),
code("""
t0 = time.time()
glaze = {}
for g in [0.10, 0.25]:
    held = np.isclose(df.glazing_area, g)
    glaze[f"{int(g * 100)}% glazing never seen"] = fit_and_score(df[~held], df[held])
glaze = pd.DataFrame(glaze).T
print(f"{time.time() - t0:.0f}s")
glaze.round(3)
"""),
md("## Leave one shape out"),
code("""
t0 = time.time()
shapes = df[["overall_height", "relative_compactness"]].drop_duplicates().sort_values(["overall_height", "relative_compactness"])
rows = []
for _, s in shapes.iterrows():
    held = (df.overall_height == s.overall_height) & np.isclose(df.relative_compactness, s.relative_compactness)
    r = fit_and_score(df[~held], df[held])
    group = df[df.overall_height == s.overall_height].relative_compactness
    r.update({"height": s.overall_height, "compactness": s.relative_compactness,
              "kind": "extrapolation (end of range)" if s.relative_compactness in (group.min(), group.max()) else "interpolation"})
    rows.append(r)
loso = pd.DataFrame(rows)
print(f"{time.time() - t0:.0f}s")
loso[["height", "compactness", "kind", "NN heating", "NN cooling", "linear heating", "linear cooling"]].round(2)
"""),
code("""
summary = loso.groupby("kind")[["NN heating", "NN cooling", "linear heating", "linear cooling"]].mean()
summary.round(2)
"""),
code("""
fig, ax = plt.subplots(figsize=(11, 4.2))
x = np.arange(len(loso))
nn = (loso["NN heating"] + loso["NN cooling"]) / 2
lin = (loso["linear heating"] + loso["linear cooling"]) / 2
ax.bar(x - 0.2, lin, 0.38, color=ps.NEUTRAL, label="Linear regression")
ax.bar(x + 0.2, nn, 0.38, color=ps.HEAT, label="Neural network")
ax.set_xticks(x, [f"{c:.2f}\\n{h:g} m" + ("\\n(end)" if k.startswith("extra") else "") for c, h, k in zip(loso.compactness, loso.height, loso.kind)])
ax.set_ylabel("MAE on the unseen shape, kWh/m²·yr"); ax.set_title("Error on a shape the model never saw")
ax.legend(loc="upper left")
fig.savefig("../figures/04_leave_one_shape_out.png"); plt.show()
"""),
code("""
results = {"glazing": glaze.reset_index().rename(columns={"index": "experiment"}).to_dict(orient="records"),
           "shapes": loso.to_dict(orient="records"), "summary": summary.reset_index().to_dict(orient="records")}
json.dump(results, open("../figures/04_generalization.json", "w"), indent=1, default=float)
print("saved figures/04_generalization.json")
"""),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/04_generalization.ipynb")
print("built notebooks/04_generalization.ipynb")
