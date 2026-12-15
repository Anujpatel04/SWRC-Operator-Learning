# SWRC Operator Learning

Code, data, and pretrained weights for physics-informed neural models of the **soil water retention curve (SWRC)**.

Three models share the same inputs and evaluation setup:

| Model | Role |
|---|---|
| **DD-NN** | Data-driven neural network baseline |
| **PINN** | Physics-informed neural network with an embedded capillary-bundle operator |
| **PI-DeepONet** | Physics-informed deep operator network with the same operator |

Frozen saturated-water-content networks (**θ_s**) used by PINN and PI-DeepONet are included under `Models/theta_s` and `Models/theta_s_deeponet`.

---

## Repository layout

```
SWRC-Operator-Learning/
├── data/
│   ├── development/     # UNSODA, GRIZZLY, Hanford (model development)
│   ├── german/          # Unseen German database
│   └── kansas/          # Unseen Kansas database
└── Models/
    ├── DD_NN/
    ├── PINN/
    ├── PI_DeepONet/
    ├── theta_s/
    ├── theta_s_deeponet/
    └── Final_Models/    # Pretrained ensembles used in the paper
```

---

## Pretrained weights

Weights used for the reported results are in `Models/Final_Models/`:

| File | Model |
|---|---|
| `Model_DD_NN.pt` | DD-NN (5-member ensemble) |
| `Model_PINN.pt` | PINN (5-member ensemble) |
| `Model_PI_DeepONet.pt` | PI-DeepONet (5-member ensemble) |
| `Model_theta_s.pt` | PINN θ_s network (10-member ensemble) |
| `Model_theta_s_deeponet.pt` | PI-DeepONet θ_s network (10-member ensemble) |

Large `.pt` files are stored with **Git LFS**.

---

## Data

- **Development set:** UNSODA + GRIZZLY + Hanford (`data/development/`)
- **Unseen evaluation:** German and Kansas (`data/german/`, `data/kansas/`)

Each subset provides soil properties (including PSD percentiles) and water-retention measurements.

---

## Requirements

- Python 3.10+ recommended  
- PyTorch, NumPy, SciPy, pandas, scikit-learn  
- (Optional) Optuna, SHAP for tuning / attribution workflows  

Install PyTorch for your platform from [pytorch.org](https://pytorch.org), then the usual scientific stack.
