# ⚡ Topology & Line Parameter Estimation for Power Distribution Networks

An end-to-end, physics-informed Deep Learning framework and interactive web dashboard for real-time **distribution network topology identification** and **line parameter (impedance) estimation** using nodal voltage magnitudes ($|V|$) and branch current magnitudes ($|I|$).

Developed as an industrial internship research project at **Malaviya National Institute of Technology (MNIT) Jaipur**.

---

## 📌 Project Overview

Modern active distribution networks (ADNs) experience frequent topology reconfigurations due to distributed energy resource (DER) integration, switching operations, fault isolation, and load balancing. Accurate knowledge of active network connectivity and line parameters is critical for:
- **State Estimation & Volt-VAR Control**
- **Optimal Power Flow & Loss Minimization**
- **Fault Location, Isolation, and Service Restoration (FLISR)**
- **DER Hosting Capacity Management**

This project formulates topology and parameter estimation as a multi-task deep learning problem that maps smart meter measurements ($|V|$ and $|I|$) directly to the **BIBC** (Bus-Injection to Branch-Current) matrix and **BCBV** (Branch-Current to Bus-Voltage) matrix using a unified residual neural network (`Regressor`), paired with physics-based post-processing and an interactive Flask + Plotly + `vis-network` dashboard.

---

## 🔬 Theoretical & Mathematical Formulation

### 1. Direct Backward-Forward Sweep (BFS) Load Flow
In radial distribution networks, branch currents $[B]$ and bus voltage drops $[\Delta V]$ from the slack bus (Bus 1) are related to nodal current injections $[I_{inj}]$ through two topological/electrical matrices:

$$[B] = [BIBC] \cdot [I_{inj}]$$

$$[\Delta V] = [BCBV] \cdot [B] = [BCBV] \cdot [BIBC] \cdot [I_{inj}] = [DLF] \cdot [I_{inj}]$$

During synthetic data generation (`generate_data.py`), iterative Backward-Forward Sweep updates bus voltages $V[2:] = 1.0 - \Delta V$ using $I_{inj} = (S / V)^*$ until convergence ($\max |\Delta V| < 10^{-8}$, up to 100 iterations), and computes branch current magnitudes as $I_{br} = |(V_f - V_t) / Z|$.

### 2. Target Matrices
- **$[BIBC]$ Matrix (Topology)** — shape `(num_branches, num_non_slack)`: Binary matrix with entries $\in \{0, 1\}$. Entry $BIBC_{i, j} = 1$ indicates that branch $i$ lies on the unique radial path from the slack bus (Bus 1) to non-slack bus $j + 2$.
- **$[BCBV]$ Matrix (Line Parameters)** — shape `(num_non_slack, num_branches)`: Encodes branch impedances along the path from the slack bus to each bus. In `generate_data.py`, while complex impedance $Z = R + jX$ is used for the BFS power flow, the saved regression target stores the real part (`z.real`, per-unit branch resistance $R$).

### 3. Physics-Informed Post-Processing
After neural network inference, physical consistency is enforced across the predicted matrices:
1. **Sparsity Masking**: Predicted `BCBV` entries are masked by the transpose of the predicted `BIBC` matrix (`active_mask = bibc_mat.T`) so inactive branches are zeroed out.
2. **Column-Wise Consensus (`enforce_bcbv_consistency`)**: Every active entry in column $j$ of `BCBV` corresponds to the same branch $j$, so active entries are reconciled to a single consistent impedance value using `median` (default), `mean`, or `diagonal`.
3. **Graph Reconstruction (`bibc_to_edges`)**: Directed radial edges `(from_bus, to_bus)` are reconstructed from the binary `BIBC` matrix by matching each bus's path vector against upstream parent buses rooted at Bus 1.

---

## 📊 Datasets & Supported Distribution Systems

All systems use a common power base of **1,000 kVA (1 MVA)** and are zero-padded into a unified representation so a single model handles all three feeder sizes:

| System | Buses | Branches | Base Voltage / Impedance | Topologies (Train / Test) | Samples (Train / Test) | Generation Method |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **5-Bus** | 5 | 4 | Direct p.u. `rx_5` values | 19 / 5 | 950 / 250 | Exhaustive (all 24 radial trees) |
| **15-Bus** | 15 | 14 | $11.0\text{ kV}$ ($Z_{base} = 121\,\Omega$) | 1,000 / 200 | 50,000 / 10,000 | Disjoint random radial sampling |
| **18-Bus** | 18 | 17 | $11.0\text{ kV}$ ($Z_{base} = 121\,\Omega$) | 1,000 / 200 | 50,000 / 10,000 | Disjoint random radial sampling |
| **Total** | — | — | — | **2,019 / 405** | **100,950 / 20,250** | **50 noisy load profiles / topology** |

- **Load Variation & Noise**: Each topology is simulated across **50 random load profiles** ($\pm 10\%$ uniform scaling on nominal $P, Q$), with **1% Gaussian measurement noise** added to both $|V|$ and $|I|$.
- **Standardized Padding**:
  - **Inputs (`35` features)**: `V1`–`V18` (18 bus voltage magnitudes) + `I1`–`I17` (17 branch current magnitudes).
  - **Targets (`578` values)**: `289` flattened $17 \times 17$ `BIBC` elements + `289` flattened $17 \times 17$ `BCBV` elements.
- **Disjoint Splits**: Test topologies are strictly unseen during training.

---

## 🧠 Neural Network Architecture & Training

Defined identically in `train_model.py`, `app.py`, `eval_test_accuracy.py`, `evaluate_train.py`, `predict_test.py`, and `visualize_prediction.py`:

- **Input Preprocessing**: Input features (`X`) and `BCBV` targets are standardized using `scikit-learn` `StandardScaler` (`x_scaler.pkl`, `bcbv_scaler.pkl`).
- **Model (`Regressor`)**:
  - **Input Layer**: `Linear(35, 512)` $\rightarrow$ `BatchNorm1d(512)` $\rightarrow$ `ReLU` $\rightarrow$ `Dropout(0.2)`
  - **4× Residual Blocks (`ResidualBlock`)**: Each block applies `Linear(512, 512) -> BatchNorm1d -> ReLU -> Dropout(0.2) -> Linear(512, 512) -> BatchNorm1d`, adds the residual skip connection (`out + res`), and applies `ReLU -> Dropout(0.2)`
  - **Output Layer**: `Linear(512, 578)`
    - `[0 : 289]`: `BIBC` logits (evaluated with `sigmoid > 0.5`)
    - `[289 : 578]`: Scaled `BCBV` predictions (inverted with `bcbv_scaler.inverse_transform`)
- **Training Setup (`train_model.py`)**:
  - **Loss Function**: `BCEWithLogitsLoss` (BIBC) + `MSELoss` (BCBV)
  - **Optimizer & Scheduler**: `AdamW(lr=1e-3, weight_decay=1e-5)` with `ReduceLROnPlateau(patience=10, factor=0.5)`
  - **Schedule**: `300` epochs, batch size `128`, 80/20 train/validation split (`random_state=42`)
  - **Checkpoints**: `unified_best.pth` (lowest validation loss) and `unified_final.pth` (final epoch weights)

---

## 📁 Repository Structure

```text
├── app.py                      # Flask web server & REST API (runs on port 5050, uses unified_final.pth)
├── requirements.txt            # Python package dependencies
├── generate_data.py            # BFS power flow simulator & train/test CSV generator
├── train_model.py              # PyTorch multi-task ResNet training script
├── eval_test_accuracy.py       # Bulk evaluation on all 405 unseen test topologies (uses unified_best.pth)
├── evaluate_train.py           # Single-sample or full training-set evaluation CLI
├── predict_test.py             # CLI sample inspector & interactive V/I prediction mode
├── visualize_prediction.py     # Matplotlib & NetworkX visualization generator
├── unified_best.pth            # Best validation-loss PyTorch model weights
├── unified_final.pth           # Final epoch PyTorch model weights
├── x_scaler.pkl                # Fitted StandardScaler for 35 V/I input features
├── bcbv_scaler.pkl             # Fitted StandardScaler for 289 BCBV target values
├── vi_train.csv                # Training inputs (100,950 rows × 38 columns)
├── vi_test.csv                 # Testing inputs (20,250 rows × 38 columns)
├── bibc_bcbv_train.csv         # Training ground-truth matrices (2,019 topologies × 580 columns)
├── bibc_bcbv_test.csv          # Testing ground-truth matrices (405 unseen topologies × 580 columns)
├── templates/
│   └── index.html              # Web dashboard HTML layout
└── static/
    ├── css/
    │   └── style.css           # Dark glassmorphism dashboard styling
    └── js/
        └── app.js              # Plotly charts, vis-network topology renderer & UI controller
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.9+
- Virtual environment (`venv` or `conda`) recommended

### 2. Installation
```bash
git clone https://github.com/divishamb123/Topology_Estimation_for_Power_Distribution_Network.git
cd Topology_Estimation_for_Power_Distribution_Network

# Create and activate a virtual environment (optional)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🖥️ Usage Instructions

### 1. Interactive Web Dashboard (`app.py`)
Start the Flask server:
```bash
python3 app.py
```
Then open your browser at:
```text
http://localhost:5050
```

**Dashboard Capabilities:**
- **System Switcher**: Switch between **5-Bus**, **15-Bus**, and **18-Bus** systems, step through test sample indices, or load random unseen samples.
- **Custom Input Prediction**: Click **Custom Input** to paste space- or comma-separated voltage and current values (`V1...Vn I1...Im`). The backend automatically detects the feeder size (9 values $\rightarrow$ 5-Bus, 29 values $\rightarrow$ 15-Bus, or 35-feature padded vectors) and matches against test ground truth if present.
- **Metrics Summary**: Displays BIBC element-level accuracy (%), active-branch BCBV MAE ($\Omega$), system configuration, and Topology ID with an **Exact Match / Mismatch** indicator.
- **Interactive Charts & Graphs**:
  - **Input Sensor Data (Plotly)**: Bus voltage profile line chart and branch current magnitude bar chart.
  - **BIBC & BCBV Heatmaps (Plotly)**: Side-by-side Ground Truth vs. AI Predicted matrices.
  - **Network Topology Reconstruction (`vis-network`)**: Interactive hierarchical directed graphs comparing the True Physical Layout and AI Reconstructed Layout (supports node dragging, panning, and zooming; slack Bus 1 highlighted in amber).

### 2. Bulk Unseen Test Topology Evaluation (`eval_test_accuracy.py`)
Evaluate `unified_best.pth` across all 405 unseen test topologies (one representative sample per topology):
```bash
python3 eval_test_accuracy.py
```
**Observed Output:**
- **Total test topologies evaluated**: `405`
- **BIBC element-level accuracy**: `91.66%`
- **Topology-match accuracy (exact edge-set equality)**: `0.25%` (`1/405`)

### 3. Training Set Evaluation (`evaluate_train.py`)
Evaluate either a single training sample or the entire 100,950-sample training dataset:
```bash
# Inspect training sample #0
python3 evaluate_train.py --sample 0

# Evaluate the full training dataset with median BCBV consistency
python3 evaluate_train.py --bcbv-method median
```
Available `--bcbv-method` options: `median` (default), `mean`, `diagonal`.

### 4. CLI Sample Inspection & Interactive Prediction (`predict_test.py`)
Run predictions on a test-set sample or launch interactive paste-and-predict mode:
```bash
# Inspect test sample #42
python3 predict_test.py --sample 42 --bcbv-method median

# Launch interactive mode to paste custom V/I readings
python3 predict_test.py
```

### 5. Generating Matplotlib & NetworkX Plots (`visualize_prediction.py`)
Produce visual sensor plots, BIBC/BCBV matrix heatmaps, and NetworkX directed topology comparison graphs for a test sample:
```bash
python3 visualize_prediction.py --sample 100 --bcbv-method median
```

### 6. Regenerating Synthetic Data & Retraining
```bash
# Regenerate vi_train.csv, vi_test.csv, bibc_bcbv_train.csv, bibc_bcbv_test.csv
python3 generate_data.py

# Train the unified ResNet model and save weights & scalers
python3 train_model.py
```

---

## 🌐 REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive web dashboard (`templates/index.html`) |
| `GET` | `/api/systems` | Returns available bus systems (`5`, `15`, `18`), bus/branch counts, and test sample counts |
| `GET` | `/api/sample/<system_id>/<idx>` | Returns V/I inputs, true & predicted BIBC/BCBV matrices, reconstructed edges, and accuracy/MAE metrics |
| `GET` | `/api/random/<system_id>` | Picks a random test sample for `system_id` and returns its prediction payload |
| `POST` | `/api/predict` | Accepts JSON `{"values": [...], "system_id": "5"}` and returns predicted matrices and edges (plus ground-truth comparison if matched in `vi_test.csv`) |

---

## 👥 Authors & Acknowledgments

- **Divisha Manak Bohra** — Project Researcher & Developer
- **Malaviya National Institute of Technology (MNIT) Jaipur** — Department of Electrical Engineering
- Special thanks to faculty advisors and mentors at MNIT Jaipur for guidance on distribution system load flow methods and deep learning applications in smart grids.
