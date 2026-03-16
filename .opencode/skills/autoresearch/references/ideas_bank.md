# Ideas Bank: MBIS Multipole Model Improvements

This is the experiment ideas bank for the autoresearch agent. Each idea has a priority, estimated complexity, and rationale. The agent should work through these systematically, starting with high-priority / low-complexity ideas.

## Baseline

- **Model**: AtomMPNN (ap2_atom_model.py)
- **Validation MAE targets** (from 500-epoch training on full dataset, spec_type=3):
  - Charge: 0.0031
  - Dipole: 0.0019
  - Quadrupole: 0.0026
- **Architecture**: n_message=3, n_rbf=8, n_neuron=128, n_embed=8, r_cut=5.0, lr=5e-4
- **Training**: Adam optimizer, MSE loss (equal weight on charge + dipole + quadrupole)

## Previous Attempts (Failed)

These were tried in `agent_scratch/e3nn_sweep/` and **all failed** to beat the baseline:
- e3nn lmax=1 einsum legacy: charge=0.0051, dipole=0.0022, qpole=0.0036
- e3nn lmax=2 einsum l2q: charge=0.0049, dipole=0.0031, qpole=0.0032
- e3nn lmax=2 tensor_product l2q: charge=0.0049, dipole=0.0031, qpole=0.0032
- e3nn lmax=3 fully_connected_tp: CRASHED (missing dependency)

**Lesson**: Full e3nn replacements add complexity without improvement. Incremental modifications to the existing MPNN are more promising.

---

## Tier 1: High Priority, Low Complexity

### 1.1 Loss Weighting
**Idea**: The current loss weights charge, dipole, and quadrupole equally (MSE sum). Quadrupole MAE is worst relative to baseline — try upweighting it.
**Change**: Modify the loss computation in AtomMPNN or AtomModel.train() to use weighted MSE.
**Variants**:
- Equal: [1.0, 1.0, 1.0] (current)
- Quadrupole-heavy: [1.0, 1.0, 2.0]
- Adaptive: weight inversely proportional to current MAE
**Complexity**: ~5 lines changed
**Expected impact**: Moderate — may improve quadrupole at slight cost to charge/dipole

### 1.2 Learning Rate Schedule
**Idea**: Current training uses constant LR (5e-4). Add cosine annealing or step decay.
**Change**: Add `torch.optim.lr_scheduler.CosineAnnealingLR` or `ReduceLROnPlateau` to the training loop.
**Variants**:
- CosineAnnealing with T_max=n_epochs
- ReduceLROnPlateau with patience=10
- Warmup (linear 0→lr over first 10% of epochs) + cosine decay
**Complexity**: ~10 lines
**Expected impact**: Moderate — better convergence, especially in later epochs

### 1.3 Increase Message Passes
**Idea**: Current n_message=3. More message passes = larger receptive field.
**Change**: CLI parameter only: `--n_message_atom 4` or `5`
**Variants**: n_message=4, n_message=5
**Complexity**: Zero code change (hyperparameter only)
**Expected impact**: Low-moderate. More passes help for larger molecules but may overfit on small ones.

### 1.4 Increase RBF Resolution
**Idea**: Current n_rbf=8. More radial basis functions = finer distance resolution.
**Change**: CLI parameter: `--n_rbf_atom 12` or `16`
**Complexity**: Zero code change
**Expected impact**: Low-moderate. Diminishing returns beyond ~12.

### 1.5 Layer Normalization
**Idea**: Add LayerNorm to the update MLPs to stabilize training.
**Change**: Insert `nn.LayerNorm(n_embed)` after each update MLP in the message-passing loop.
**Complexity**: ~10 lines
**Expected impact**: Moderate — may enable higher learning rates and faster convergence.

---

## Tier 2: Medium Priority, Medium Complexity

### 2.1 Residual Connections in Message Passing
**Idea**: Current hidden states are overwritten each message pass. Add skip connections: `h_new = h_old + update(h_old, messages)`.
**Change**: Modify the message-passing loop in `AtomMPNN.forward()`.
**Complexity**: ~5 lines per update (charge, dipole, qpole)
**Expected impact**: Moderate-high — residual connections are standard in modern GNNs and help gradient flow.

### 2.2 Separate Charge Conservation Strategy
**Idea**: Current charge conservation subtracts mean error across all atoms. Try a learned correction or per-element correction.
**Change**: Modify the charge conservation block in `AtomMPNN.forward()`.
**Variants**:
- Per-element mean correction (instead of global mean)
- Learned correction via small MLP
- Softmax-based charge allocation
**Complexity**: ~15-20 lines
**Expected impact**: Moderate — better charge conservation may improve downstream dipole/quadrupole.

### 2.3 Attention-Based Message Aggregation
**Idea**: Current messages use scatter_sum (equal weight from all neighbors). Add attention weights based on distance or hidden state similarity.
**Change**: Replace `scatter_sum` with attention-weighted aggregation in `AtomMPNN.message()` and `AtomMPNN.aggregate()`.
**Complexity**: ~20-30 lines
**Expected impact**: Moderate-high — attention helps distinguish important neighbors.

### 2.4 Edge Feature Augmentation
**Idea**: Current edge features are RBF-only (distance). Add angular information or bond-order estimates.
**Change**: Extend the message construction to include angle features or 3-body terms.
**Variants**:
- Add angle between incoming edges (DimeNet-style)
- Add unit displacement vectors (direction info)
**Complexity**: 20-40 lines
**Expected impact**: Moderate-high for dipoles/quadrupoles (directional properties need directional input).

### 2.5 Wider Hidden Layers
**Idea**: Current n_neuron=128. Try 256 (if CPU timing allows).
**Change**: CLI parameter: `--n_neuron_atom 256`
**Complexity**: Zero code change
**Expected impact**: Low-moderate. More capacity, but may need regularization.

---

## Tier 3: Lower Priority, Higher Complexity

### 3.1 PaiNN-Style Vector Features
**Idea**: Replace the scalar-only hidden state with scalar+vector (equivariant) representation. PaiNN naturally supports dipoles through vector channels.
**Change**: Refactor AtomMPNN to carry both scalar features `s` and vector features `v` (3D). Update messages to interact between s and v channels.
**Reference**: SchNetPack PaiNN implementation, Schutt et al. 2021
**Complexity**: 80-120 lines (major refactor)
**Expected impact**: High for dipoles, moderate for quadrupoles. But risky — may not converge easily.

### 3.2 Multi-Head Readout
**Idea**: Instead of single readout MLPs per multipole order, use multiple heads and average predictions.
**Change**: Create N parallel readout MLPs for each of charge/dipole/quadrupole, average outputs.
**Complexity**: ~30 lines
**Expected impact**: Low-moderate — ensemble-like effect within a single model.

### 3.3 Gated Equivariant Block
**Idea**: Use gated nonlinearities where scalar features gate vector/tensor features. Common in MACE and NequIP.
**Change**: Add a GatedEquivariantBlock layer that takes (scalar, vector) → applies scalar gate → outputs gated vector.
**Reference**: MACE (Batatia et al.), NequIP (Batzner et al.)
**Complexity**: 40-60 lines
**Expected impact**: Moderate-high — principled equivariant nonlinearity.

### 3.4 Auxiliary Loss: ESP Reconstruction
**Idea**: Add an auxiliary loss term that penalizes error in the electrostatic potential (ESP) reconstructed from predicted multipoles vs reference ESP.
**Change**: Implement ESP evaluation from multipoles at a set of grid points; add to loss.
**Complexity**: 50-80 lines
**Expected impact**: High — directly optimizes for physical observability of multipoles.

### 3.5 Dropout / Regularization
**Idea**: Add dropout to update MLPs to prevent overfitting, especially with small datasets.
**Change**: Add `nn.Dropout(p)` layers in the MLPs.
**Variants**: p=0.1, p=0.2, p=0.05
**Complexity**: ~5 lines
**Expected impact**: Low on full dataset, moderate on small subsets.

---

## Tier 4: Radical / Experimental

### 4.1 Distillation from Larger Model
**Idea**: Train a large, slow model first (e.g., n_message=5, n_neuron=256). Then distill its predictions into a smaller, faster model.
**Change**: Two-phase training script.
**Complexity**: 50+ lines
**Expected impact**: Potentially high — larger models learn better features.

### 4.2 Curriculum Learning
**Idea**: Train on easy molecules first (small, simple elements), then gradually add harder molecules.
**Change**: Modify dataset ordering/sampling in the training loop.
**Complexity**: 20-30 lines
**Expected impact**: Unknown — may help or hurt.

### 4.3 Shared vs. Separate Update MLPs
**Idea**: Currently, charge/dipole/quadrupole have completely separate update MLPs. Try sharing early layers across all three, with task-specific heads.
**Change**: Refactor update MLPs to share a common trunk.
**Complexity**: 30-40 lines
**Expected impact**: Moderate — shared representations may help if tasks are correlated.

---

## Literature References

| Paper | Key Idea | Relevance |
|-------|----------|-----------|
| Thurlemann et al. 2022 | Equivariant GNN for atomic multipoles | Direct multipole prediction architecture |
| Mills et al. 2021 | Cartesian MPNN for directional properties | Fast transferable atomic multipoles |
| Schutt et al. 2021 (PaiNN) | Scalar+vector equivariant messages | Natural dipole/quadrupole support |
| Batatia et al. (MACE) | Many-body equivariant with electrostatics | MACE-POLAR for multipoles |
| Batzner et al. (NequIP) | E(3)-equivariant convolutions | Strong backbone for custom multipole head |
| MBIS-Constrained 2025 | Constrained MBIS labels | Better targets may help more than better architecture |
| DCM-net 2025 | Distributed charge models | Alternative to strict atomic multipoles |
| PiNet2 2025 | Quadrupole-aware training | Improved ESP recovery |

## Experiment Ordering Strategy

1. **Exhaust hyperparameter-only changes first** (Tier 1.3, 1.4, 2.5) — zero code risk
2. **Try training improvements** (Tier 1.1, 1.2) — low code risk, high potential
3. **Add architectural improvements incrementally** (Tier 1.5, 2.1, 2.3) — moderate risk
4. **Combine winning changes** — stack improvements that worked individually
5. **Try radical changes only if stuck** (Tier 3, 4) — high risk, high reward
