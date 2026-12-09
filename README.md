# Footprint

CPE 595 Applied Machine Learning · course project · Evan Ciok

A neural network predicts a building's heating and cooling load from its design. The trained network is then frozen,
and Adam searches the design inputs for the lowest load under cost, site-footprint and daylight constraints. The web
app runs both in the browser.

## Repository

```
data/energy_efficiency.csv        UCI Energy Efficiency dataset (Tsanas & Xifara, 2012), renamed columns
notebooks/01_data_exploration     dataset structure and plots
notebooks/02_model_training       linear baseline, neural network, validation sweep, test-set evaluation
notebooks/03_design_optimizer     frozen network + Adam on the design inputs, checks, scenarios, footprint sweep
notebooks/04_generalization       held-out glazing levels, leave-one-shape-out
src/footprint/data.py             loading, fixed 70/15/15 split, standardization
src/footprint/model.py            EnergyNet, training loop (Adam, L2, dropout, early stopping, LR decay)
src/footprint/design.py           design -> features (shape geometry), cost (illustrative unit prices), footprint
src/footprint/optimize.py         DesignOptimizer: penalty loss, batched Adam search, brute-force check
app/static/                       the web app (static site)
app/static/engine.js              forward pass, input gradients and Adam optimizer in JavaScript
app/static/model.json             exported weights, scalers and shape table
app/server.py                     optional FastAPI server: serves app/static plus /api endpoints
scripts/export_model.py           writes app/static/model.json and parity reference results
scripts/parity_test.mjs           compares engine.js with PyTorch (predictions, gradients, optimizer)
scripts/build_nb04.py             generates notebooks/04_generalization.ipynb
.github/workflows/pages.yml       deploys app/static to GitHub Pages on push to main
models/energy_net.{pt,json}       trained weights + scaler statistics
figures/                          figures written by the notebooks
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

**Notebooks**, in order (02 writes the model file used by 03, 04 and the app):

```bash
jupyter lab notebooks/
```

**App** (static site, any web server works):

```bash
cd app/static
python -m http.server 8000
# open http://127.0.0.1:8000
```

`uvicorn app.server:app --reload` serves the same page plus the Python `/api` endpoints.

**After retraining**, re-export the model for the browser and check it against PyTorch:

```bash
python scripts/export_model.py
node scripts/parity_test.mjs
```

## Deploy (GitHub Pages)

Push the repo to GitHub, then set *Settings › Pages › Build and deployment › Source* to **GitHub Actions**. The workflow
publishes `app/static` on every push to `main`, at `https://<your-username>.github.io/<repo-name>/`.

## Citation

A. Tsanas and A. Xifara, "Accurate quantitative estimation of energy performance of residential buildings using
statistical machine learning tools," *Energy and Buildings*, vol. 49, pp. 560–567, 2012.
Dataset: UCI Machine Learning Repository, Energy Efficiency (id 242), CC BY 4.0.
