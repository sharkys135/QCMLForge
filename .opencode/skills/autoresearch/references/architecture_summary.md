# AtomMPNN Architecture Summary

Quick reference for the autoresearch agent. Read this before modifying `ap2_atom_model.py`.

## Model Class: AtomMPNN

**File**: `src/apnet_pt/AtomModels/ap2_atom_model.py`
**Base**: `torch_geometric.nn.MessagePassing`
**Purpose**: Predict per-atom MBIS multipoles (charge, dipole, quadrupole) from molecular geometry.

## Architecture Diagram

```
Input: Z (atomic numbers), R (positions), edge_index, batch
  |
  v
[Embedding Layer]
  h0 = embedding(Z)          # shape: (n_atoms, n_embed)
  h  = zeros(n_atoms, n_embed)  # learnable hidden state
  |
  v
[Distance Layer]
  dR = R[j] - R[i]           # displacement vectors
  dist = ||dR||               # scalar distances
  rbf = BesselRBF(dist)       # shape: (n_edges, n_rbf)
  envelope = smooth_cutoff(dist, r_cut)
  rbf = rbf * envelope
  |
  v
[Message Passing Loop] x n_message iterations:
  |
  +--[Message Construction]
  |    m_ij = concat(h0[i], h0[j], h[i], h[j]) * rbf
  |    # shape: (n_edges, 4*n_embed*n_rbf + 4*n_embed + n_rbf)
  |
  +--[Aggregation]
  |    M_i = scatter_sum(m_ij, target_index)
  |    # shape: (n_atoms, message_dim)
  |
  +--[Update MLPs] (separate for each multipole)
  |    delta_q  = charge_update_MLP(M_i)    # (n_atoms, n_embed)
  |    delta_d  = dipole_update_MLP(M_i)    # (n_atoms, n_embed)
  |    delta_Q1 = qpole_update1_MLP(M_i)    # (n_atoms, n_embed)
  |    delta_Q2 = qpole_update2_MLP(M_i)    # (n_atoms, n_embed)
  |
  +--[Readout] (cumulative across message passes)
       charge += charge_readout(delta_q)     # (n_atoms, 1)
       dipole += dipole_readout(delta_d)     # (n_atoms, 1) [per-component]
       qpole  += qpole_readout(delta_Q1, delta_Q2)  # (n_atoms, 1) [per-component]
  |
  v
[Post-Processing]
  charge = enforce_charge_conservation(charge, batch)
  qpole  = enforce_traceless(qpole)
  |
  v
Output: charge (n_atoms,), dipole (n_atoms, 3), qpole (n_atoms, 3, 3)
```

## MLP Structure

All update/readout MLPs follow this pattern:
```
[input_size] -> [2*n_neuron] -> [n_neuron] -> [n_neuron//2] -> [output_size]
Activations: ReLU, ReLU, ReLU, None (linear output)
```

For n_neuron=128:
- Update MLP: input → 256 → 128 → 64 → n_embed
- Charge Readout: n_embed → 256 → 128 → 64 → 1
- Dipole/Qpole Readout: n_embed → 1 (linear projection)

## Key Hyperparameters

| Parameter | Default | CLI Flag | Effect |
|-----------|---------|----------|--------|
| n_message | 3 | --n_message_atom | Message-passing iterations (receptive field) |
| n_rbf | 8 | --n_rbf_atom | Radial basis functions (distance resolution) |
| n_neuron | 128 | --n_neuron_atom | MLP hidden width (model capacity) |
| n_embed | 8 | --n_embed_atom | Atom embedding dimension |
| r_cut | 5.0 | --r_cut_atom | Neighbor cutoff radius (Angstroms) |
| lr | 5e-4 | --lr | Adam learning rate |
| batch_size | 16 | (hardcoded) | Training batch size |

## Loss Function

```python
loss = MSE(charge_pred, charge_target)
     + MSE(dipole_pred, dipole_target)
     + MSE(qpole_pred, qpole_target)
```

Equal weighting. No per-component scaling.

## Training Output Format

```
EPOCH: 0042 (5.32 sec) MAE: 0.0234/0.0267 0.0145/0.0189 0.0412/0.0531 *
       ^^^^  ^^^^^^^^       ^^^^^^/^^^^^^  ^^^^^^/^^^^^^  ^^^^^^/^^^^^^
       epoch  time          charge t/v     dipole t/v     qpole t/v
```

The `*` suffix indicates a new best validation loss. The regex to parse:
```
EPOCH:\s*(\d+).*MAE:\s*([0-9.]+)/([0-9.]+)\s+([0-9.]+)/([0-9.]+)\s+([0-9.]+)/([0-9.]+)
```

## Charge Conservation

After all message passes, charge is corrected per molecule:
```python
total_charge = scatter_sum(predicted_charge, mol_index)  # per-molecule sum
target_charge = known_total_charge  # from input data
correction = (target_charge - total_charge) / n_atoms_per_mol
corrected_charge = predicted_charge + correction[mol_index]
```

## Traceless Quadrupole Enforcement

Quadrupoles are enforced traceless via `multipole.ensure_traceless_qpole()`:
```python
trace = qpole[..., 0, 0] + qpole[..., 1, 1] + qpole[..., 2, 2]
qpole[..., i, i] -= trace / 3  # for i in {0, 1, 2}
```

## Harness Class: AtomModel

The `AtomModel` class wraps `AtomMPNN` and handles:
- Dataset loading from QCArchive (via `ds_root`, `ds_spec_type`)
- Train/val splitting (`split_percent=0.9`)
- Training loop (Adam, early stopping via best val loss)
- Model save/load (`save_model()`, `set_pretrained_model()`)
- Prediction interface (`predict()`, `predict_qcel_mols()`)
- DDP support (`world_size > 1`)

## Dataset Details

- **Format**: PyTorch Geometric `Data` objects (one per molecule)
- **Fields per Data**: `z` (atomic numbers), `R` (positions), `edge_index`, `charge`, `dipole`, `qpole`
- **Spec type**: 3 (MBIS multipoles)
- **Full dataset**: ~47,855 molecules
- **Subsetting**: `ds_max_size=N` slices to first N molecules

## Important Code Locations

| What | File | Lines (approx) |
|------|------|----------------|
| AtomMPNN.__init__ | ap2_atom_model.py | 171-320 |
| AtomMPNN.forward | ap2_atom_model.py | 322-464 |
| AtomMPNN.message | ap2_atom_model.py | 466-510 |
| AtomModel.__init__ | ap2_atom_model.py | 512-630 |
| AtomModel.train | ap2_atom_model.py | 720-900 |
| Loss computation | ap2_atom_model.py | 760-790 |
| Charge conservation | ap2_atom_model.py | 430-450 |
| DistanceLayer | layers.py | 25-55 |
| Envelope | layers.py | 8-22 |
