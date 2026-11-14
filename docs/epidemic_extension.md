# Epidemic extension: the 2TPRM simulator, DynGFN (hypernet and JSP), Dyn-DiBS and Dyn-BCD

A two-time-slice probabilistic relational model (2TPRM) of an epidemic on a known
contact graph, with a ground-truth sampler, a simulator and a Lightning datamodule
(sections 1-10), and four inference methods for `(G, θ)` on the same target:
DynGFN-hypernet (sections 11-17), Dyn-DiBS and Dyn-BCD (section 18) and DynGFN-JSP
(section 19). Section 20 is the benchmark that compares them.

## 0. How to run

All commands are run from the repository root in the project environment
(`pip install -r requirements.txt`). Everything is configured with Hydra: any key of a
config file can be set on the command line as `key=value`.

### 0.1 The four inference methods

Each method has an experiment config in `configs/experiment/` that selects its model
config (`configs/model/`), the epidemic datamodule (`configs/datamodule/epidemic.yaml`)
and a GPU trainer.

| method | command | model config | section |
|---|---|---|---|
| DynGFN-hypernet | `python train.py experiment=epidemic_dyn_gfn` | `configs/model/epidemic_dyn_gfn.yaml` | 11-17 |
| DynGFN-JSP | `python train.py experiment=epidemic_dyn_gfn_jsp` | `configs/model/epidemic_dyn_gfn_jsp.yaml` | 19 |
| Dyn-DiBS | `python train.py experiment=epidemic_dyn_dibs` | `configs/model/epidemic_dyn_dibs.yaml` | 18 |
| Dyn-BCD | `python train.py experiment=epidemic_dyn_bcd` | `configs/model/epidemic_dyn_bcd.yaml` | 18 |

A run simulates the dataset (cached under `data/`), trains, evaluates on the
validation split every `trainer.check_val_every_n_epoch` epochs and on the test split
at the end. Metrics go to
`logs/experiments/runs/<name>/<date>/csv/<name>/version_0/metrics.csv`.

Short check of any method (20 epochs; the GFN methods take about a minute on a GPU):

```bash
python train.py experiment=epidemic_dyn_gfn_jsp trainer.max_epochs=20 trainer.min_epochs=1 trainer.check_val_every_n_epoch=10 print_config=False
```

Without a GPU add `trainer.accelerator=cpu`.

### 0.2 Setting hyperparameters

Hyperparameters live in three groups; prefix the key with the group name.

| group | file | examples |
|---|---|---|
| `datamodule.` | `configs/datamodule/epidemic.yaml` | `N`, `K`, `T`, `n_epidemics`, `p_contact`, `p_intra`, `p_self`, `p_contact_edge`, `share_contact_graph`, `theta_*_mean/std`, `beta_*_mean/std`, `n_init_infected`, `test_policy`, `B`, `seed`, `batch_size` |
| `model.` | `configs/model/epidemic_dyn_*.yaml` | all methods: `lr`, `temperature`, `eval_batch_size`, priors `rho_*`, `theta_*`, `beta_*` (`null` = the generating value); method-specific keys below |
| `trainer.` | `configs/trainer/gpu.yaml` | `max_epochs`, `min_epochs`, `check_val_every_n_epoch`, `accelerator` |

Top-level keys: `seed` (model seed), `name` (log folder), `test=False` (skip the final
test stage), `print_config=False`.

```bash
# a different dataset: 50 individuals, 5 features, denser contact graph
python train.py experiment=epidemic_dyn_gfn datamodule.N=50 datamodule.K=5 datamodule.p_contact=0.5
```

```bash
# a different data seed and model seed
python train.py experiment=epidemic_dyn_dibs datamodule.seed=3 seed=3
```

Method-specific keys (full lists with comments are in the model configs):

| method | keys |
|---|---|
| DynGFN-hypernet | `env_batch_size`, `loss_fn` (`detailed_balance` / `trajectory_balance`), `alpha`, `alpha_decay`, `gfn_freq`, `energy_freq`, `energy_lr`, `hidden_dim`, `hyper_hidden_dims`, `reward_posterior_eval` |
| DynGFN-JSP | `backbone` (`mlp` / `gnn`), `theta_head` (`full` / `diag`), `exploration` (`on_policy` / `replay`), `env_batch_size`, `alpha`, `alpha_decay`, `replay_*`, `steps_per_batch`, `num_theta_samples`, `logit_scale`, `normalization`, `diff_weight`, `lr_decay`, `grad_clip` |
| Dyn-DiBS | `n_ens` (particles), `k_hidden`, `alpha`, `svgd_gamma`, `acyclic_beta`, `energy_lr` |
| Dyn-BCD | `n_ens` (samples per step), `k_hidden`, `alpha`, `kl_reg`, `sinkhorn_tau`, `sinkhorn_iters`, `energy_lr` |

```bash
# DynGFN-JSP with the GNN backbone, the diagonal head and the replay buffer
python train.py experiment=epidemic_dyn_gfn_jsp model.backbone=gnn model.theta_head=diag model.exploration=replay
```

```bash
# Dyn-DiBS with 256 particles and a stronger acyclicity penalty
python train.py experiment=epidemic_dyn_dibs model.n_ens=256 model.acyclic_beta=5.0
```

Several values in one command (`-m`) start one run per combination:

```bash
python train.py -m experiment=epidemic_dyn_gfn seed=0,1,2 model.lr=1e-3,3e-3
```

The experiment configs use a full batch (`datamodule.batch_size=100000`), so one epoch
is one data batch; `gfn_freq` / `energy_freq` / `steps_per_batch` set how many
optimiser steps it contains. Only `test_policy="all"` is implemented; other values
raise `NotImplementedError`.

### 0.3 Using a trained model

Every method exposes the same call (section 16):

```python
states, theta, bias = model.sample_posterior(1000)
# states [n, 3, K+1, K+1] (edge set, child, parent), theta same layout, bias [n, K+1]
```

and `src.eval.epidemic_eval.evaluate_posterior` scores such samples against a ground
truth (section 20.2).

### 0.4 The benchmark

One run is one `(method, cell, seed)`, where a cell is a data configuration; a grid is
a multirun over those three keys (section 20).

```bash
# one run with the quick settings (CPU, about 20 seconds)
python benchmark.py method=dyn_gfn_jsp cell=base seed=0
```

```bash
# quick grid: 4 methods x 4 cells x 2 seeds, K = 1, CPU, about 5 minutes
python benchmark.py -m grid=quick
```

```bash
# full grid: 4 methods x 11 cells x 5 seeds on SLURM, one GPU per job
python benchmark.py -m grid=full launcher=mila_cluster
```

```bash
# tables and plots of a finished grid (the folder is printed by the grid command)
python benchmark_report.py logs/benchmark/multiruns/epidemic_benchmark_quick/<date>
```

Benchmark keys (`configs/benchmark.yaml`; grids in `configs/grid/`):

| key | meaning |
|---|---|
| `method` | `dyn_gfn_hypernet`, `dyn_gfn_jsp`, `dyn_dibs`, `dyn_bcd` |
| `cell` | a name defined under `cells` in the grid file (`base`, `N_12`, ...) |
| `seed` | dataset and model seed |
| `data.N`, `data.K`, `data.T`, `data.n_epidemics`, `data.p_contact`, `data.edge_prob`, `data.heldout_fraction` | the base data configuration (`edge_prob` sets the three edge probabilities) |
| `checkpoints.fractions` | checkpoints `t = round(f · T)`, e.g. `[0.25,0.5,0.75,1.0]` |
| `refit` | `scratch` (default) or `warm`, with `budget.warm_steps` |
| `budget.n_steps`, `budget.n_samples` | optimiser steps per fit (same for all methods) and posterior samples |
| `accelerator` | `cpu` or `gpu` |
| `methods.<method>.<key>` | override a model hyperparameter of one method, e.g. `methods.dyn_gfn_jsp.theta_head=diag` |
| `seed=0,1,2`, `method=a,b`, `cell=a,b` with `-m` | comma lists replace what the grid file sweeps for that key |

```bash
# quick grid with more steps, three seeds and the DiBS / BCD methods only
python benchmark.py -m grid=quick budget.n_steps=500 seed=0,1,2 method=dyn_dibs,dyn_bcd
```

To add a data configuration, add a line under `cells` in a grid file (for example
`N_100: {N: 100}`) and its name to `hydra.sweeper.params.cell` in that file.

### 0.5 Tests

```bash
python -m pytest tests/unit/test_epidemic.py tests/unit/test_epidemic_gfn.py tests/unit/test_epidemic_jsp.py tests/unit/test_epidemic_baselines.py tests/unit/test_epidemic_benchmark.py -q
```

About two minutes on a CPU.

## Files

| file | content |
|---|---|
| `src/datamodules/epidemic/prm.py` | `TwoTPRM`, edge masks, `InitialDistribution`, epidemic model `M`, ground-truth sampling |
| `src/datamodules/epidemic/simulator.py` | `simulate`, `observe_infection` |
| `src/datamodules/epidemic/interventions.py` | `TestPolicy` interface (nothing implemented) |
| `src/datamodules/epidemic/datamodule.py` | `EpidemicDataModule`, `EpidemicDataset` |
| `configs/datamodule/epidemic.yaml` | Hydra config |
| `tests/unit/test_epidemic.py` | tests |

Inference:

| file | content |
|---|---|
| `src/models/components/epidemic_likelihood.py` | **shared model** for all methods: `EpidemicStructure`, `TransitionData`, `transition_log_prob`, `EpidemicLikelihood` (likelihood + priors), hypernetwork, `EpidemicEnergy`, `edge_set_metrics` |
| `src/models/components/epidemic.py` | `EpidemicGraphEnvs`, the GFN environment |
| `src/models/components/epidemic_exact.py` | exact posteriors for tiny `K` |
| `src/models/epidemic_base.py`, `src/models/epidemic_gfn_module.py` | `EpidemicInferenceMixin` (priors, energy, shared evaluation), `EpidemicDynGFNModule` |
| `src/models/components/epidemic_graph_samplers.py` | `DibsGraphParticles`, `BcdGraphPosterior`: masked latent graph posteriors |
| `src/models/epidemic_baselines_module.py` | `EpidemicDynDiBSModule`, `EpidemicDynBCDModule` |
| `src/models/components/jsp/` | DynGFN-JSP components: `policy.py` (stop-action policy, MLP / GNN backbones), `theta_head.py` (Gaussian heads), `loss.py` (sub-trajectory balance), `replay.py` |
| `src/models/epidemic_jsp_gfn_module.py` | `EpidemicDynGFNJSPModule` |
| `configs/{model,experiment}/epidemic_dyn_{gfn,gfn_jsp,dibs,bcd}.yaml` | Hydra configs (`epidemic_dyn_gfn` is the hypernet version) |
| `tests/unit/test_epidemic_gfn.py`, `test_epidemic_jsp.py`, `test_epidemic_baselines.py` | tests |
| `src/eval/epidemic_eval.py` | the single evaluation module (all metrics from posterior samples + ground truth) |
| `src/eval/epidemic_benchmark.py`, `benchmark.py` | benchmark runner (one `(method, cell, seed)` run) and its Hydra entry point |
| `configs/benchmark.yaml`, `configs/grid/{quick,full}.yaml` | benchmark defaults and grids |
| `benchmark_report.py` | summary tables and plots |
| `tests/unit/test_epidemic_benchmark.py` | tests |

The only pre-existing file under `src/models/` that was modified is `node_module.py`
(a scheduler compatibility override, section 17).

## 1. Notation

- Individuals `V = {1..N}` (0-based `0..N-1` in code).
- Contact graph `G_C = (V, E_C)`: undirected Erdős–Rényi `G(N, p_contact)` (networkx),
  no self-loops. **Observed, static, not inferred.**
- Attributes `U = FL ∪ {Inf}`: `FL` = `K` anonymous binary features `f_1..f_K`, plus the
  infection attribute `Inf`.
- `X_t ∈ {0,1}^{N×K}` features, `Y_t ∈ {0,1}^N` infection (`1 = I`, `0 = S`).
- Epidemic model `M`: known, from config. Only `SI` (infection is absorbing).
- `T` = number of slices per epidemic, `t = 0..T-1`, hence `T-1` transitions.
- Observed data `D_t = {(X_0,Y_0), a_0, (X_1,Y_1), …, a_{t-1}, (X_t,Y_t)}`.
- Features are always observed exactly. Infection is observed through tests; with the
  default `test_policy="all"` everybody is tested at every step, noise-free, so `Y` is
  fully observed (see section 9).

### Relational schema

- Class `Person`: objects `V`, attributes `U`.
- Class `Contact[j,i]` for every ordered pair `j ≠ i`, slots `Src`, `Tgt`, attribute
  `Exists_ji = Exists_ij = 1{(j,i) ∈ E_C}`. `Exists` is observed, static, has no
  parents and is not part of the structure. In code it is the matrix
  `contact[i, j] = Exists_ji`.

## 2. Structure `G`

One stationary template shared by all individuals and time steps, with three edge sets
over `A, B ∈ U`:

| index | name | template edge | unrolled |
|---|---|---|---|
| `INTRA = 0` | intra-slice | `Person.A → Person.B` | `A_{i,t+1} → B_{i,t+1}` |
| `SELF = 1` | inter-slice self | `Person.previous.A → Person.B` | `A_{i,t} → B_{i,t+1}` |
| `CONTACT = 2` | inter-slice contact | `Contact.Src.previous.A → Contact.Tgt.B` | `A_{j,t} → B_{i,t+1}` for every `j` with `Exists_ji = 1` |

### Tensor and index conventions

- Attribute index: `0..K-1` = `f_1..f_K`, index `K` = `Inf` (last). Names:
  `prm.attribute_names = ("f_1", …, "f_K", "Inf")`.
- `G`: int64 `(3, K+1, K+1)`, indexed **`[edge set, child, parent]`**:
  `G[e, B, A] = 1` iff `A → B` is in edge set `e`. Same row = effect convention as the
  `GC` matrices of the other datamodules.
- `theta`: float64 `(3, K+1, K+1)`, same layout; 0 where there is no parameter.
- `beta`: float64 `(K+1,)`, one bias per attribute.
- Parameters are shared across individuals and time: `θ = (β, θ^intra, θ^self, θ^contact)`.

### Fixed and forbidden edges

| edge | entry | status | function |
|---|---|---|---|
| contact `Inf → Inf` (transmission gate) | `G[CONTACT, K, K]` | **fixed**: always 1, not removable, **no parameter** (`theta = 0`) | `fixed_edge_mask(K)` |
| intra-slice self-loops `A → A` | `G[INTRA, A, A]` | forbidden | `forbidden_edge_mask(K)` |
| inter-slice self `Inf → Inf` | `G[SELF, K, K]` | forbidden (persistence is fixed by `M`) | `forbidden_edge_mask(K)` |
| contact `Inf → feature` | `G[CONTACT, :K, K]` | forbidden (a contact's infection never drives a feature of `i`) | `forbidden_edge_mask(K)` |

Additionally the intra-slice edge set must be acyclic. Every other entry is **free**
(`free_edge_mask(K) = ~(fixed | forbidden)`); these are the edges to infer:
`K(K+1)` intra, `(K+1)² − 1` self, `K² + K` contact (feature → feature and
feature → `Inf`). `prm.param_mask()` = present edges that carry a `theta` (`G` minus the
gate). The `TwoTPRM` constructor rejects a `G` that violates any of these rules.

## 3. CPDs

Own linear predictor (susceptibility side):

`η^B_{i,t+1} = β_B + Σ_A G[INTRA,B,A] θ[INTRA,B,A] A_{i,t+1} + Σ_A G[SELF,B,A] θ[SELF,B,A] A_{i,t}`

**Feature** `B ∈ FL` (contacts are aggregated by a **sum**):

`P(B_{i,t+1}=1 | ·) = σ( η^B_{i,t+1} + Σ_{A∈FL} G[CONTACT,B,A] θ[CONTACT,B,A] Σ_{j≠i} Exists_ji A_{j,t} )`

**Infection** (noisy-OR over infected contacts), `I_{i,t} = {j : Exists_ji = 1, y_{j,t} = I}`:

`p_{ji,t} = σ( η^Inf_{i,t+1} + Σ_{A∈FL} G[CONTACT,K,A] θ[CONTACT,K,A] A_{j,t} )`

`P(y_{i,t+1} = I | ·) = 1{y_{i,t}=I} + 1{y_{i,t}=S} · (1 − Π_{j∈I_{i,t}} (1 − p_{ji,t}))`

- Intra/self parameters of `Inf` model the susceptibility of `i`; contact parameters
  into `Inf` model the infectivity of `j`.
- Without an infected contact a susceptible individual cannot become infected.
- With only the gate present, `p_{ji,t} = σ(β_Inf)` and
  `P(infect) = 1 − (1 − σ(β_Inf))^{|I_{i,t}|}` (the Model 1 exposure mechanism).
- Slice `t+1` is sampled in a topological order of the intra-slice DAG
  (`prm.topological_order()`). The model factorises as
  `P0(X_0,Y_0) · Π_t P(X_{t+1},Y_{t+1} | X_t,Y_t)`.

`M` is the class `EpidemicModel` (`SI` implemented): it maps `y_{i,t}` and the log
escape probability `log Π(1 − p_ji)` to `log P(y_{i,t+1} = I)`. `get_epidemic_model`
raises `NotImplementedError` for `"SIS"` / `"SIR"`; adding them means adding a subclass.

## 4. `TwoTPRM` API

Fields: `G`, `theta`, `beta`, `model` (`"SI"`), `p0` (`InitialDistribution`). The
contact graph is **not** stored in the model; it is an argument. `contact` is `[N, N]`
or broadcastable to the leading dimensions (`[..., N, N]`). Inputs may be numpy or
torch of any dtype; computations are float64 torch.

| method | returns |
|---|---|
| `transition_probs(X_t, Y_t, X_next, Y_next, contact)` | `P(· = 1 | parents)`, `[..., N, K+1]`; intra-slice parents read from `X_next`/`Y_next` |
| `transition_log_prob(X_t, Y_t, X_next, Y_next, contact)` | per-variable log-probability, `[..., N, K+1]` (`-inf` for impossible events) |
| `log_likelihood(X, Y, contact)` | fully observed `log P(X_{0:T-1}, Y_{0:T-1} | G, θ, G_C, M)` including `P0`; `X [..., T, N, K]`, `Y [..., T, N]` → `[...]` |
| `sample_transition(X_t, Y_t, contact, generator)` | `(X_next, Y_next)` |
| `feature_logits(b, S_t, S_next, contact)`, `log_escape(S_t, S_next, contact)` | building blocks on the concatenated state `S = [X, Y]`, `[..., N, K+1]` |
| `topological_order()`, `param_mask()`, `attribute_names` | bookkeeping |
| `to_pgmpy_template()` | pgmpy `DynamicBayesianNetwork` (section 8) |
| `state_dict()` / `from_state_dict()` | plain dict |

## 5. Ground-truth sampling (`sample_two_tprm`)

1. Random order over `U`; intra edge `A → B` allowed only if `A` precedes `B`.
2. Every free edge of edge set `e` is present with probability `p_intra`, `p_self`,
   `p_contact_edge`. The gate is always added.
3. `θ* ~ N(theta_<set>_mean, theta_<set>_std)` per present edge, no sign constraints.
4. `β*_B ~ N(beta_feature_mean, beta_feature_std)` for features,
   `β*_Inf ~ N(beta_inf_mean, beta_inf_std)`.

`P0` (`InitialDistribution`): exactly `n_init_infected` individuals are infected,
chosen uniformly at random per epidemic; every feature is iid
`Bernoulli(p_init_features)`. The template's intra-slice edges do not act at `t = 0`.
`log P0 = N·K Bernoulli terms − log C(N, n_init_infected)` (`-inf` for a wrong count).

Contact graphs: `sample_contact_graph(N, p_contact, seed)`.

## 6. Simulation (`simulate`)

`simulate(prm, contact, T, n_epidemics, seed, test_policy=None)` returns int8
`X [n_epidemics, T, N, K]`, `Y [n_epidemics, T, N]` and bool
`actions [n_epidemics, T-1, N]` (who is tested: all True for `AllTestPolicy`, all False
for `None`). `contact` is `[N, N]` (shared) or
`[n_epidemics, N, N]`. All epidemics are advanced together; one step costs `K+1`
vectorised passes and `O(n_epidemics · N²)` memory for the noisy-OR.

Seeding: `SeedSequence(seed)` spawns streams for (ground truth, contact graphs,
simulation); the simulation stream spawns (initial state, transitions).

## 7. Data format (`EpidemicDataModule`)

One item is one transition of one epidemic; item index `= epidemic · (T−1) + t`.
A batch is the 5-tuple `(x, y, dx, dy, GC)`:

| field | shape | dtype | content |
|---|---|---|---|
| `x` | `[B, N, K]` | float32 | `X_t` |
| `y` | `[B, N]` | float32 | `Y_t` (observed infection) |
| `dx` | `[B, N, K]` | float32 | `X_{t+1} − X_t ∈ {−1, 0, 1}` |
| `dy` | `[B, N]` | float32 | `Y_{t+1} − Y_t ∈ {0, 1}` under SI |
| `GC` | `[B, N, N]` | int64 | contact graph `G_C` of the item's epidemic |

Deviations from the existing datamodules (`(x, dx, GC)` with `x [B, p]`,
`GC [B, p, p]`):

- The state is split into features and infection, so there are `x`/`y` and `dx`/`dy`.
- `x`, `dx` keep the individual axis (`[B, N, K]`) instead of a flat vector.
- **`GC` is the observed contact graph, not the ground-truth causal graph.** The
  ground truth is the template `dm.G` `[3, K+1, K+1]`, identical for all items.
- Actions are not in the batch; they are in `dm.actions`.

Datamodule attributes:

| attribute | shape | content |
|---|---|---|
| `prm` | | ground-truth `TwoTPRM` |
| `G`, `theta`, `beta` | `[3, K+1, K+1]`, same, `[K+1]` | ground truth as tensors |
| `X` | `[n_epidemics, T, N, K]` int8 | features |
| `Y`, `Y_obs`, `Y_mask` | `[n_epidemics, T, N]` | true infection, observed infection, observed mask (currently `Y_obs = Y`, mask all True) |
| `actions` | `[n_epidemics, T-1, N]` bool | `a_t`: who is tested (all True for `test_policy="all"`) |
| `contact` | `[N, N]` or `[n_epidemics, N, N]` | `G_C` (shape depends on `share_contact_graph`) |
| `data_x`, `data_y`, `velocity_x`, `velocity_y` | `[n_epidemics·(T−1), …]` | the flattened batch fields |

`dm.history(epidemic, t)` returns `D_t` plus the graph: `X [t+1, N, K]`,
`Y [t+1, N]`, `Y_mask [t+1, N]`, `a [t, N]`, `G_C [N, N]`.

Split: `train_val_test_split` are fractions of whole epidemics (`null` = all data in
every split). Data is cached at
`<data_dir>/EpidemicDataModule/<M>-N..-K..-T..-n..-seed..-<hash of generating hparams>.pt`
with keys `prm`, `contact`, `X`, `Y`, `actions`, `hparams`.

## 8. Hyperparameters and libraries

`N`, `K`, `T`, `n_epidemics`, `share_contact_graph`, `p_contact`, `p_intra`, `p_self`,
`p_contact_edge`, `theta_{intra,self,contact}_{mean,std}`,
`beta_{feature,inf}_{mean,std}`, `n_init_infected`, `p_init_features`, `M`,
`infection_observation`, `test_policy`, `B`, `seed`, plus `train_val_test_split`,
`batch_size`, `num_workers`, `pin_memory`, `data_dir`. Defaults are in the yaml.

- **networkx**: contact graph, acyclicity check and topological order of the template.
- **pgmpy** (`==0.1.26`, the last release that imports on Python 3.9):
  `to_pgmpy_template()` builds the Person-level 2TBN over the `K+1` attributes from the
  intra and self edge sets, with `TabularCPD`s for an individual **without contacts**
  (features: `σ(η)`; infection: copied through the persistence edge
  `(Inf,0) → (Inf,1)`, which is fixed by `M` and is not an edge of `G`). Tests run
  `check_model()` and compare every CPD column with `transition_probs` on an empty
  contact graph. The relational contact edge set cannot be expressed in a per-person
  2TBN and is left out. Not used for sampling.
- Unrolling and simulation are vectorised torch (float64); sampling of `G*`, `θ*`,
  `P0` and `G_C` uses numpy.

## 9. Not implemented (interfaces only)

- **Interventions** (`interventions.py`). An action `a_t` is taken after `(X_t, Y_t)`
  and before slice `t+1`. The only kind defined is testing: `a_t` is a 0/1 mask `[N]`
  with at most `B` ones. `TestPolicy(B)` is abstract: subclasses implement
  `select(history, t, rng)`, and `policy(history, t, rng)` validates the result with
  `validate_test_action(action, N, B)` (shape, 0/1, budget). Implemented:
  `test_policy="all"` (`AllTestPolicy`, the default: everybody tested at every step,
  ignores `B`, noise-free) and `None | "none"` (nobody tested). `RandomTestPolicy.select`
  and `apply_action` raise `NotImplementedError`, so any other `test_policy` makes the
  datamodule raise. Testing does not change the dynamics.
- **Infection observation model**: `observe_infection(Y, observation)` returns
  `(Y_obs, mask)`; only `"full"` exists. Noisy or partial observation plugs in there,
  and the batches already read `Y_obs`. `log_likelihood` covers the fully observed
  case only. Note that the datamodule still exposes the true `Y` for every individual
  whatever the policy; inference refuses anything but `"all"` (section 12).
- **`M ∈ {SIS, SIR}`**: `NotImplementedError`.

## 10. Decisions

Answered by the project owner:

| question | decision |
|---|---|
| `P0`, infection | exactly `n_init_infected` infected, uniformly at random |
| `P0`, features | iid `Bernoulli(p_init_features)`; intra-slice edges ignored at `t = 0` |
| `θ*`, `β*` | unconstrained Gaussians, `(mean, std)` per edge set; separate `β` for features and `Inf` |
| `G_C` across epidemics | configurable: `share_contact_graph` |
| contact `Inf_j → feature_i` | forbidden |
| Model 1 exposure | `1 − (1 − p)^n`, `p = σ(β_Inf)`, `n` = infected contacts |
| `test_policy`, `B` | `"all"` implemented and default (noise-free tests); other policies raise; budget validation helper |
| `T` | number of slices (`T−1` transitions) |
| batch format | per transition, `(x, y, dx, dy, GC)` |
| index convention | `[edge set, child, parent]`, order (intra, self, contact), `Inf` last |
| old inference tests / configs | deleted; `src/models/` left untouched |

Chosen during implementation (not asked; change if wrong):

- `GC` in the batch is the contact graph `G_C`; the ground-truth template is `dm.G`.
- `(G*, θ*, β*)` are shared by all epidemics also when `share_contact_graph=False`.
- Defaults: `β_Inf ~ N(−2, 0.5)` (about 12% transmission per infected contact and
  step), `β_feature ~ N(0, 1)`, `θ ~ N(0, 1)`, `N = 20`, `K = 3`, `T = 20`,
  `n_epidemics = 100`.
- An extra config key `infection_observation` (only `"full"`) marks the observation hook.
- `a_t` is stored as a `[n_epidemics, T-1, N]` mask.

## 11. DynGFN: target and factorisation

`EpidemicDynGFNModule` samples `(G, θ)` from `P(G, θ | D, G_C, M)` with reward

`R(G, θ) = P(D | G, θ, G_C, M) · P(θ | G) · P(G)`, `log R = −E(G, θ)`.

Run: `python train.py experiment=epidemic_dyn_gfn` (GPU). Quick check:
`trainer.max_epochs=20 trainer.min_epochs=1 trainer.check_val_every_n_epoch=10`.

- `G`: one **joint** GFlowNet (`MLPFlow`) over the stacked `[3, K+1, K+1]` template.
  Per-node GFNs are not used because the intra-slice acyclicity couples the parent
  sets of different attributes.
- `θ = h(G)`: the existing `PerNodeHyperMLP`, one per child attribute. Input: the
  child's parent indicators over the three edge sets (`3(K+1)` values). Output: its
  edge weights (masked by `G`; none for the gate) and its bias. So
  `Q(G, θ) = Q(G) · δ(θ − h(G))`. Kept from DynGFN; to be replaced later.
- Read from the datamodule config (`dm_conf`): `K`, `M`, `test_policy`, and the prior
  defaults. Nothing depends on `N` or on `G_C`: the same model scores batches with any
  number of individuals.

**Consequence of the deterministic θ.** The hypernetwork is trained to minimise the
energy, so `h(G)` approaches the MAP `θ` and the GFN's marginal over `G` targets the
**profile posterior** `∝ P(G) · max_θ P(D, θ | G)`, not the θ-integrated
`P(G | D)`. The two differ by an Occam factor per structure (section 15).

## 12. Shared likelihood module (`components/epidemic_likelihood.py`)

Used by every inference method; they differ only in how they produce `(G, θ)`.

**State**: float `[n, 3, K+1, K+1]`, same convention as section 2. `theta` has the same
shape, the bias is `[n, K+1]`.

**`EpidemicStructure(K, model)`**: `fixed`, `forbidden`, `allowed` masks
`[3, K+1, K+1]` (from the datamodule's functions), `n_actions = 3(K+1)²`,
`state_from_prm`, `is_valid(states)`, `enumerate_states()` (all valid structures; 96
for `K = 1`).

**`TransitionData(batch)`**: everything that does not depend on `(G, θ)`. The next
slice is rebuilt from the differences, `X_{t+1} = x + dx`, `Y_{t+1} = y + dy`; time is
the batch dimension. `G_C` is used as an **edge list**: `neighbours [B, N, K+1]`
(contact sums) and the index pairs `(i, j)` with `Exists_ji = 1` and `y_{j,t} = I`.
`GC` may be `[N, N]` (shared) or `[B, N, N]`.

**`transition_log_prob(W, bias, data, epidemic_model)`** → `(log_prob, prob)`, both
`[n, B, N, K+1]`: the CPDs of section 3 for `n` structures at once. Features are
logistic with the contact sum; infection is the noisy-OR with
`p_ji = σ(η_i + infectivity_j)` accumulated over the infected-contact edge list
(`index_add`), then passed through `M` (SI). It equals
`TwoTPRM.transition_log_prob` (tested to `1e-10`).

**`EpidemicLikelihood`** (explicit `(G, θ)`):

`E(G, θ) = −log P(D | G, θ, G_C, M) / temperature² − log P(θ | G) − log P(G)`

| term | definition |
|---|---|
| `log P(D | ·)` | **sum** over batch transitions, individuals and attributes, times `n_transitions / B`. `n_transitions` is the number of training transitions (set in `setup()`): exact for a full batch, unbiased for a minibatch. `P0` is constant in `(G, θ)` and left out. `temperature = 1` is the true reward |
| `log P(G)` | independent `Bernoulli(rho_e)` per free edge of edge set `e`; the acyclicity normaliser is a constant and omitted |
| `log P(θ | G)` | `N(theta_e_mean, theta_e_std²)` per parameterised edge of `G`; `N(beta_feature_mean, beta_feature_std²)` per feature bias; `N(beta_inf_mean, beta_inf_std²)` for `β_Inf`; normalisers included |

Every prior hyperparameter left at `null` takes the datamodule's generating value
(`rho_intra ← p_intra`, `rho_self ← p_self`, `rho_contact ← p_contact_edge`, the `theta_*`
and `beta_*` keys by name), so by default the model is well specified.

Methods: `log_likelihood_from`, `child_log_likelihood_from` (`[n, K+1]`, the likelihood
factorises over child attributes), `log_prior_graph`, `log_prior_theta_from`,
`energy_from`, `cpds`, `velocity_mse_from`.

**`EpidemicEnergy`** = `EpidemicLikelihood` at `θ = h(G)` with the interface of the old
`VelocityEnergy`: `forward(G, batch)` → energy `[n]`; `likelihood(G, batch)` → tempered
NLL; `forward(G, batch, return_mse=True)` → the **Δx diagnostic**: the mean squared
error between the predicted change `P(next = 1 | ·) − s_t` and the observed
`dx` / `dy`, i.e. the old velocity MSE. It is logged as `mse` and is not part of the
reward. `chunk_size` bounds how many structures are scored at once.

**Latent infection**: only the fully observed case is implemented.
`require_fully_observed(test_policy)` raises `NotImplementedError` unless
`test_policy == "all"`; it is called by `EpidemicLikelihood` and by the module. A
marginalisation over latent `Y` plugs in there. It will need whole trajectories
(`dm.X`, `dm.Y_obs`, `dm.Y_mask`), not shuffled single transitions.

## 13. GFN environment (`EpidemicGraphEnvs`)

- State `[n_graphs, 3, K+1, K+1]`. Action
  `a = (e·(K+1) + child)·(K+1) + parent` adds `parent → child` to edge set `e`; action
  `3(K+1)²` stops.
- Initial state: exactly the fixed edges (the gate). It is never an action and never
  in the backward mask.
- Forward mask: free edges not yet present; forbidden edges (intra self-loops, self
  `Inf → Inf`, contact `Inf → feature`) are never available.
- Intra-slice acyclicity: reflexive transitive closure `path[x, y]` per environment,
  updated incrementally as in DAG-GFlowNet. `parent → child` is masked iff
  `path[child, parent]`; after adding it, `path |= path[:, parent] ⊗ path[child, :]`.
  Inter-slice sets are otherwise unconstrained.

## 14. Training

Manual optimisation, per batch: `gfn_freq` GFN steps, then `energy_freq` hypernetwork
steps minimising the mean energy of the structures the GFN just sampled.

- `loss_fn="detailed_balance"` (default) is **overridden** in the epidemic module:
  every state is terminal (as in DAG-GFlowNet), and the loss is the mean Huber loss of
  `log [R(s') P_B(s|s') P_F(stop|s)] − log [R(s) P_F(s'|s) P_F(stop|s')]` over all
  transitions of all trajectories. The inherited version multiplies the running loss by
  `softmax(log R)` at every step, which nearly ignores early transitions.
  `"trajectory_balance"` is the inherited one.
- Exploration: a uniformly random *valid* action with probability
  `alpha · alpha_decay^epoch`.
- The experiment config uses a batch size larger than the training set, so each epoch
  is one full batch and the reward is exact; hence `gfn_freq = energy_freq = 10` and a
  slow `alpha_decay = 0.99`.

## 15. Exact posterior check (`components/epidemic_exact.py`)

For tiny `K` all structures are enumerated (`K = 1`: 3 acyclic intra sets × 2³ self ×
2² contact = 96). With full observation the likelihood and `P(θ | G)` factorise over
child attributes, so one integral per (child, parent set) suffices:

`P(G | D) ∝ P(G) · Π_B Z_B(pa_B(G))`, `Z_B = ∫ P(D_B | pa, θ_B) P(θ_B | pa) dθ_B`

(24 integrals of at most 5 dimensions for `K = 1`).

- Integration: **adaptive Gauss–Hermite quadrature**. `find_mode` (damped Newton)
  gives the mode and the Hessian; a tensor grid of `n_nodes^d` points is centred at the
  mode and scaled by the Laplace covariance. `log_integral_importance` (importance
  sampling from the Laplace proposal) is the independent cross-check.
- `exact_posterior(likelihood, batch, all_states=None, n_nodes=9, method)` returns
  `states`, `log_prior`, `log_evidence`, `log_profile`, and the normalised `marginal`
  (θ integrated) and `profile` (θ maximised) posteriors. `method="laplace"` skips the
  grid and works for any `K` (the grid is infeasible beyond `K = 1`: up to 8 dimensions
  for `K = 2`).
- `empirical_distribution(samples, all_states)`, `reward_distribution(energy, all_states,
  batch)` (`R(G, h(G))` normalised, the GFN's exact target under the current
  hypernetwork) and `total_variation`.

Result on the test instance (`K=1`, `N=6`, `T=6`, 12 epidemics; measured after 120
epochs, the unit test trains 20 and only asserts TV < 0.1):
TV(GFN, reward) ≈ 0.02, TV(reward, profile) < 0.001, TV(GFN, marginal) ≈ 0.19, and
TV(profile, marginal) ≈ 0.12. The remaining gap to `P(G | D)` is the Occam factor that
a deterministic `θ = h(G)` cannot represent.

## 16. Evaluation and posterior interface

`edge_set_metrics(structure, truth, states)` applies the existing hooks to template
structures, per edge set (`intra`, `self`, `contact`) and overall (`all`, the
block-diagonal `[3(K+1), 3(K+1)]` matrix). **Fixed and forbidden entries are zeroed in
truth and samples**, so the gate never counts. Logged as `{val,test}/<metric>_<set>`:

- `compare_graphs`: `tpr`, `fdr`, `shd`, `tshd`, `auc`, `ap`, `f1`, `specificity`
  (mean over samples; skipped for an edge set whose truth has no edge).
- `bayes_shd`, `bayes_tshd`, `expected_shd`, `bayes_diversity`, `avg_sparsity`.
- `bayes_cover`: always 1 here, because the ground truth encodes no equivalence class;
  kept for parity with the other experiments.

Also logged: `loss` (mean energy of the samples; minibatch-scaled to the training-set
size), `nll`, `mse` (Δx diagnostic), `train/avg_shd`, and with
`reward_posterior_eval=True` (tiny `K`) `tv_reward`.

The evaluation is `EpidemicInferenceMixin.log_posterior_eval`, used unchanged by all
four methods, so the logged keys are identical. It scores `θ = h(G)` by default and
explicit `(theta, bias)` samples when they are passed (DynGFN-JSP).

**Common posterior interface** of the four methods:
`sample_posterior(n) → (states, theta, bias)`: `states [n, 3, K+1, K+1]` 0/1 valid
structures, `theta` in the same layout (0 off the parameterised edges, so the gate has
none), `bias [n, K+1]` (`β`). `theta` is `h(G)` for DynGFN-hypernet, Dyn-DiBS and
Dyn-BCD and a sample of `P_F(θ | G)` for DynGFN-JSP.

## 17. Inference decisions

Answered by the project owner:

| question | decision |
|---|---|
| θ integration for the exact check | adaptive Gauss–Hermite, cross-checked by importance sampling |
| what the GFN is compared with | both: the profile posterior (its target) and the θ-integrated one (reported) |
| `P(G)` | Bernoulli per free edge, one `rho` per edge set |
| `P(θ | G)` | Gaussians per edge set, separate for feature biases and `β_Inf`; defaults = generating distributions |
| GFN variant | joint |
| likelihood scale | exact sum scaled to `D`, `temperature = 1`; Δx MSE kept as a diagnostic |
| partially observed infection | interface only (`NotImplementedError`) |
| tests | `test_policy="all"` added, noise-free |
| Dyn-DiBS / Dyn-BCD | ported in section 18 |

Chosen during implementation (not asked; change if wrong):

- Detailed balance is overridden with the plain all-states-terminal version, and
  `alpha_decay` was added (section 14).
- `P0` is left out of the reward (constant in `(G, θ)`).
- Evaluation losses on val/test batches use the same `n_train / B` scaling.
- The experiment uses `T = 10` and `beta_inf_mean = -3` so that the epidemic does not
  saturate.

Known limitations:

- The GFN targets the profile posterior, not `P(G | D)` (section 11).
- With minibatches the reward is a noisy estimate; use a full batch for exact rewards.
- In this environment (torch 2.8, Lightning 1.8.3) the pre-existing non-epidemic
  experiments are partly broken independently of the epidemic code:
  `linear_hypsol_dyn_gfn` trains and validates but fails in the final test stage when
  reloading the best checkpoint (`weights_only`), and so do `linear_hypsol_dyn_dibs`
  and `linear_hypsol_dyn_bcd` (run them with `test=False`; the BCD default
  `n_ens = 2000` also needs more than 8 GB of GPU memory); `test_energy_gfn_module.py`
  and one `test_evalutor.py` test fail.
- `src/models/node_module.py` got an `lr_scheduler_step` override (Lightning's default
  logic): Lightning 1.8 rejects the `ExponentialLR` of torch >= 2.0 without it, which
  stopped the pre-existing DiBS / BCD experiments before the first step. It is the only
  pre-existing file under `src/models/` that was changed.

## 18. Dyn-DiBS and Dyn-BCD

`EpidemicDynDiBSModule` and `EpidemicDynBCDModule` (`epidemic_baselines_module.py`)
approximate the same posterior as DynGFN. Run:
`python train.py experiment=epidemic_dyn_dibs` / `experiment=epidemic_dyn_bcd` (GPU; same
data settings as `epidemic_dyn_gfn`). Quick check:
`trainer.max_epochs=40 trainer.min_epochs=1 trainer.check_val_every_n_epoch=20`.

**Shared with DynGFN** (through `EpidemicInferenceMixin`, nothing is duplicated): the
`[3, K+1, K+1]` state, `EpidemicStructure` masks, `EpidemicEnergy` (likelihood,
`P(G)`, `P(θ | G)`, `temperature = 1`, `n_transitions` scaling, prior defaults from the
datamodule), the fully observed check (`test_policy="all"`), the hypernetwork
`θ = h(G)` over `(β, θ^intra, θ^self, θ^contact)`, the evaluation and
`sample_posterior`. Only the way `G` is produced differs. There is no per-individual
path and nothing depends on `N` or `G_C`.

**Graph posteriors** (`epidemic_graph_samplers.py`). One latent matrix `Z_e = w vᵀ`
(rank `k_hidden`) per edge set; edge probability `σ(α_t Z) · allowed` with
`α_t = alpha · sqrt(step)`.

- Hard masking: forbidden entries have probability exactly 0 (intra self-loops, self
  `Inf → Inf`, contact `Inf → feature`); the fixed gate is added as a constant 1 and has
  no latent and no `θ`.
- **Dyn-DiBS** (`DibsGraphParticles`): `n_ens` particles of `(w, v)` (`GraphLayerSVGD`),
  updated by SVGD with an RBF kernel on `Z` (`svgd_gamma = -1`: median heuristic). The
  acyclicity penalty `tr((I + P/A)^A) − A` is applied to the **intra-slice** edge
  probabilities only, with weight `acyclic_beta · sqrt(step)`. Samples: a uniformly
  chosen particle, then Bernoulli edges; a cyclic intra-slice set is **repaired** by
  deleting the lowest-probability edge of each cycle. The repaired share is logged as
  `{val,test}/cyclic_fraction`.
- **Dyn-BCD** (`BcdGraphPosterior`): Gaussian variational `(w, v)` per edge set
  (`GraphLayerVI`) and, for the **intra-slice** set only, an ordering `P L Pᵀ`
  (Gumbel-Sinkhorn + Hungarian, straight-through) that multiplies its edge
  probabilities, so every sample is acyclic by construction. Loss: mean energy +
  `kl_reg` · KL of the latent embeddings.
- The self and contact edge sets are unconstrained in both.

**Training step** (manual optimisation, one Adam with two learning rates `lr`,
`energy_lr`). `graph_energy(probs, batch)` samples one hard graph per particle / MC
sample and scores it with the shared energy at `θ = h(G)`:

- hypernetwork: gradient of the mean energy of the sampled graphs (as in DynGFN);
- graph parameters: the exact gradient of a product of Bernoullis,
  `∂E[f(G)]/∂p_e = E[f(G | e=1) − f(G | e=0)]`, estimated by flipping every free edge
  of every sampled graph once (`n_ens ×` #free-edges extra energy evaluations per step,
  no gradient through the likelihood).

A straight-through estimator is **not** used: with `θ = h(G)` the weight of an absent
edge is masked to 0, so its straight-through gradient is identically 0 and edges
could never be added.

**Exact posterior check** (same instance as section 15, `K = 1`, 96 structures, 150
steps, 5000 samples; `test_exact_posterior_check`):

| TV to | Dyn-DiBS | Dyn-BCD | DynGFN (section 15) | uniform |
|---|---|---|---|---|
| reward `R(G, h(G))` | 0.22 | 0.25 | 0.02 | |
| profile posterior | 0.22 | 0.26 | 0.02 | 0.55 |
| θ-integrated posterior | 0.35 | 0.40 | 0.19 | |

Both baselines put their mode on the profile-posterior mode but are far less accurate
than DynGFN; the test only asserts that they beat the uniform distribution. Like DynGFN
they target the profile posterior, because `θ = h(G)` is deterministic.

### 18.1 Differences from the original Dyn-DiBS / Dyn-BCD of this repository

"Original" = `HyperLitModule` (`velocity_module.py`) with `BayesianDrift`
(`components/bayesian_drift.py`), as run by `*_hypsol_dyn_dibs` / `*_hypsol_dyn_bcd`.
The original files are unchanged and are not used by the epidemic modules, except for
`GraphLayerSVGD`, `GraphLayerVI` and the `RBF` kernel, which are reused.

**Unchanged**: `θ = h(G)` is a deterministic hypernetwork shared by all particles /
samples (there is no particle or variational `θ` in either version); edge
probabilities are `σ(α_t · w vᵀ)` with `α_t = alpha · sqrt(step)`; DiBS is SVGD on the
latent embeddings with an RBF kernel on `Z`; BCD is variational Gaussian embeddings
with the KL term of `GraphLayerVI`; manual optimisation with Adam.

| | original | epidemic |
|---|---|---|
| model class | `HyperLitModule` + `BayesianDrift` | `EpidemicDynDiBSModule` / `EpidemicDynBCDModule` + `EpidemicInferenceMixin` |
| graph | one `[d, d]` matrix over the `d` variables | `[3, K+1, K+1]` template (intra, self, contact), one latent `Z` per edge set |
| masks | none: every entry is free, self-loops included | hard masks: fixed gate = 1 without latent or `θ`; forbidden entries have probability 0 |
| acyclicity | none in either method (dynamic graphs may be cyclic) | intra-slice edge set only: DiBS penalty `acyclic_beta · sqrt(step)`, BCD ordering `P L Pᵀ` (Gumbel-Sinkhorn + Hungarian); both are new code |
| graph seen in training | **soft** probabilities `σ(α_t Z)`, used as input mask of `x` and as hypernetwork input | **hard** Bernoulli samples of the probabilities |
| gradient to the graph parameters | backpropagation through the soft graph (mask and hypernetwork) | flip differences `energy(G | e=1) − energy(G | e=0)` per free edge; no gradient through the likelihood or the hypernetwork |
| hypernetwork | `HyperMLP`: the whole flattened graph → weights and biases of all nodes (options `invariant`, `per_graph`) | `PerNodeHyperMLP` per child: its `3(K+1)` parent indicators → its weights and bias; the same network as DynGFN. Only `per_node_mlp` |
| `θ` masking | none: the output multiplies the `G`-masked input | weights multiplied by `G` and `allowed`: exactly 0 without an edge |
| `linsol` variant (`hyper: "linear"`, analytic least squares for `θ`) | available | not ported: the logistic / noisy-OR CPDs have no closed-form solution |
| deep-ensemble variant (`deepens`) | available | not ported |
| likelihood | Gaussian: mean squared error of the predicted velocity, mean over batch, divided by `temperature²` (0.01 in the configs) | exact Bernoulli / noisy-OR log-likelihood, summed and scaled to the training-set size, `temperature = 1` |
| graph prior | `l1_reg` on the edge probabilities (and optional `l2_reg`, `svgd_reg`) | `P(G)`: Bernoulli(`rho`) per free edge of each edge set; no `l1_reg`, `l2_reg`, `svgd_reg` |
| `θ` prior | none | `P(θ | G)`: Gaussians per edge set and for the biases |
| latent regulariser | `kl_reg` · KL (BCD configs 0.1, DiBS 0) | `kl_reg` · KL for BCD (default 0.01), none for DiBS |
| DiBS particle score | loss of the particle's soft graph | expected energy of the particle's Bernoulli graphs (one sample per step) plus the acyclicity penalty |
| SVGD update | all parameters returned by `net.graphs.parameters()`; hypernetwork gets the plain gradient of the mean loss | `w`, `v` only; hypernetwork gradient divided by `n_ens` (mean over particles) |
| SVGD bandwidth | `svgd_gamma` fixed in the configs (e.g. 10000) | default `-1`: median heuristic |
| annealing step `t` | a Python attribute incremented inside the graph layer's forward (BCD: on every call, evaluation included; DiBS: on calls without `eval_n_graphs`) | incremented once per training step (`graphs.advance()`), stored in a buffer |
| embedding init | `w_init_std = 1e-3` (DiBS), zero means (BCD) | `w_init_std = 0.3` for both (zero means give a zero gradient through `w vᵀ`) |
| embedding rank / ensemble | `k_hidden = 20`, `n_ens = 1024` (DiBS) / `2000` (BCD) | `k_hidden = 8`, `n_ens = 64` (128 in the experiment configs) |
| optimiser | one Adam, `lr = 1e-4`, an `ExponentialLR` (`gamma = 0.999`) is configured, optional `weight_decay` | one Adam with two rates (`lr = 5e-3` graphs, `energy_lr = 1e-3` hypernetwork), no scheduler |
| batch | `(x, velocity, GC)`, `GC` = ground-truth graph; minibatches of 100 | `(x, y, dx, dy, GC)`, `GC` = contact graph; full batch in the experiment configs |
| posterior samples | thresholded probabilities `σ(α_t Z) > 0.5` (DiBS: of the particles; BCD: of freshly sampled embeddings) | Bernoulli samples of the probabilities; DiBS repairs intra-slice cycles; `sample_posterior(n) → (states, theta, bias)` |
| metrics | `compare_graphs` on the full graph, `bayes_shd` / `bayes_cover` only for uncertain ground truths, `kl_div` to the admissible graphs at test time, velocity MSE | `edge_set_metrics` per edge set and overall on free edges, `loss`, `nll`, `mse`, optional `tv_reward`, DiBS `cyclic_fraction`; identical to DynGFN |
| ground truth | `batch[2]` | `datamodule.G` (read in `setup`) |

Decisions (project owner): keep the hypernetwork for `θ` as in the original; hard graph
samples in the likelihood (kept after reviewing the table above); repair cyclic DiBS
samples; latent regularisers as in the repository (BCD `kl_reg = 0.01`, none for DiBS).

Chosen during implementation (not asked; change if wrong):

- The flip-difference gradient above instead of straight-through.
- The DiBS particle score is the expected energy under the particle's Bernoulli graphs
  (not `log E[exp(−energy)]`).
- The experiment configs use a full batch, so one epoch is one optimiser step
  (`max_epochs = 1000`).
- `theta_mean` / `theta_std` buffers of `EpidemicLikelihood` are now real copies, so
  its `state_dict` can be loaded into another instance.


## 19. DynGFN-JSP

`EpidemicDynGFNJSPModule` (`epidemic_jsp_gfn_module.py`) is a PyTorch port of JSP-GFN
(Deleu et al. 2023, "Joint Bayesian Inference of Graphical Structure and Parameters
with a Single Generative Flow Network"; reference code
`tristandeleu/jax-jsp-gfn`), with no JAX dependency. One GFlowNet builds the template
edge by edge (`G_0 → G_1 → … → G_f`, `G_0` = the fixed gate only) and, on the stop
action, samples `θ ~ P_F(θ | G_f)` from the same network. Terminal states are pairs
`(G, θ)` and the sampler targets the joint `P(G, θ | D, G_C, M)`.

Run: `python train.py experiment=epidemic_dyn_gfn_jsp` (GPU).
`experiment=epidemic_dyn_gfn` still runs DynGFN-hypernet; both use the same data
settings. Quick check: `trainer.max_epochs=20 trainer.min_epochs=1
trainer.check_val_every_n_epoch=10`.

### 19.1 What is shared with DynGFN-hypernet

Nothing is duplicated; the hypernet module is untouched.

- Reward: `log R(G, θ) = −EpidemicLikelihood.energy_from(G, θ, β, batch)`, i.e.
  `log P(D | G, θ, G_C, M) + log P(θ | G) + log P(G)` from the shared module
  (`make_energy(hyper=False)`: same priors, `temperature`, `n_transitions` scaling and
  fully-observed check, without the hypernetwork). JSP's Gaussian likelihoods are not
  used.
- State `[n, 3, K+1, K+1]` and action index of `EpidemicGraphEnvs`. Rollouts use that
  environment; masks of stored states come from `EpidemicGraphEnvs.from_states`, a new
  constructor that rebuilds the transitive closure (fixed / forbidden edges,
  intra-slice acyclicity).
- Evaluation: `log_posterior_eval` with the sampled `(theta, bias)`; same logged keys.
- `sample_posterior(n) → (states, theta, bias)`.

Refactor needed for this: `log_posterior_eval` got optional `theta`, `bias` arguments
and `EpidemicGraphEnvs` the `from_states` constructor. A seeded 6-epoch
DynGFN-hypernet run on CPU gives **identical** values for all 64 logged metrics and
the posterior samples before and after, and its tests pass unchanged.

### 19.2 Components (`components/jsp/`)

**Policy** (`policy.py`). `log_policy(logits, stop, masks)` as in JSP:
`P(stop | G) = σ(stop)`, the valid edge actions share `1 − P(stop)` by a masked
softmax, and without a valid edge the stop probability is 1. `uniform_log_policy` is
the uniform policy over valid actions and stop. `JSPNetwork` returns
`(log_pi [n, 3(K+1)² + 1], P_F(θ | G))`. Backbones (`backbone`):

- `"mlp"` (default): an MLP on the flattened state gives the edge logits and global
  features; the features of child `c` are an MLP of its own parent indicators over the
  three edge sets and of its identity.
- `"gnn"`: the JSP network: node and edge embeddings, one graph-network block (edge,
  node, global updates with sum aggregation), 4-head self-attention over the `K+1`
  nodes, layer norm, `logits = receivers · senders`.

**θ head** (`theta_head.py`). Parameters are grouped by child:
`φ_c = (θ[intra, c, ·], θ[self, c, ·], θ[contact, c, ·], β_c)`, size `3(K+1) + 1`.
A parameter exists for every present parameterised edge (`G · allowed`) and for every
bias; the gate, forbidden entries and absent edges have none: they are exactly 0 in
the samples and take no part in the density. `theta_head`:

- `"full"` (default): one full-covariance Gaussian per child (block-diagonal over
  children), parameterised by the upper-triangular factor `U` of the precision `UᵀU`;
  samples `φ = loc + U⁻¹ε`.
- `"diag"`: independent Gaussians, `scale = softplus(·)`.

`split_parameters` / `join_parameters` convert between `φ [.., K+1, D]` and
`(theta [.., 3, K+1, K+1], bias [.., K+1])`.

**Loss** (`loss.py`, `EpidemicDynGFNJSPModule.loss`). For a transition `G → G'` with
`S = num_theta_samples` samples `θ ~ P_F(· | G)`, `θ' ~ P_F(· | G')`:

`error = log R(G', θ') − log R(G, θ) + log P_B(G | G') + log P_F(stop | G) + log P_F(θ | G) − log P_F(G' | G) − log P_F(stop | G') − log P_F(θ' | G')`

over all `S × S` pairs; `loss = Huber(error / normalization) + diff_weight · (diffs(G) + diffs(G'))`.

- The terminal transition `G → (G, θ)` is mixed: probability `P_F(stop | G)` times the
  **density** `P_F(θ | G)`. In the error the samples are detached inside the density,
  so it trains the Gaussian head through the distribution parameters only; the reward
  difference is detached (both as in JSP).
- `diffs = ‖∇_θ [log R(G, θ) − log P_F(θ | G)]‖² / (S · #parameters · n_obs)`: the
  balance of the length-2 sub-trajectory `G → (G, θ) → s_f` in differential form. It
  is differentiated through the reparameterised sample (second order).
- `P_B` is uniform over the removable (free) edges of `G'`.

**Exploration** (`exploration`):

- `"on_policy"` (default): every step rolls out `env_batch_size` trajectories and
  trains on all their edge transitions; a uniformly random valid action is taken with
  probability `alpha · alpha_decay^epoch`, as in DynGFN-hypernet.
- `"replay"`: JSP's scheme. `env_batch_size` persistent environments take one action
  per step; edge transitions go to a `ReplayBuffer` (`replay_capacity`), prefilled by
  `prefill` uniform steps; `replay_batch_size` transitions are sampled per step. The
  probability of acting uniformly decays linearly from 1 to `min_exploration` over
  `exploration_steps` steps.

`steps_per_batch` optimiser steps are taken per data batch; the gradient of a step is
accumulated over chunks of `transition_chunk_size` transitions (memory only).

### 19.3 Differences from DynGFN-hypernet

| | DynGFN-hypernet | DynGFN-JSP |
|---|---|---|
| `θ` given `G` | deterministic `h(G)` (hypernetwork, trained to minimise the energy) | sampled from a Gaussian `P_F(θ | G)` produced by the GFN itself |
| terminal states | graphs `G`, reward `R(G, h(G))` | pairs `(G, θ)`, reward `R(G, θ)` |
| target of the graph marginal | profile posterior `∝ P(G) max_θ P(D, θ | G)` | `P(G | D)`, `θ` integrated (exact if `P(θ | G, D)` is Gaussian) |
| networks | `MLPFlow` + one `PerNodeHyperMLP` per child, two optimisers | one `JSPNetwork` (policy, stop, θ head), one optimiser |
| stop action | one more logit in the softmax | separate `σ(stop)` |
| loss | detailed balance over all states (or trajectory balance) | sub-trajectory balance with the density term + differential penalty |
| energy object | `EpidemicEnergy` (likelihood at `h(G)`) | `EpidemicLikelihood` (explicit `θ`) |
| exploration | on-policy, `alpha · alpha_decay^epoch` | the same, or JSP's replay buffer |
| `tv_reward` evaluation | available (`reward_posterior_eval`) | not available (the reward depends on `θ`) |

### 19.4 Deviations from the JAX code

Each is marked with a `JAX:` comment in the code.

- Reward and model: the shared epidemic likelihood and priors replace JSP's
  linear-Gaussian / MLP models; there are three edge sets and biases, so the parameter
  vector of a child is `3(K+1) + 1` long.
- **`n_obs` units** (new): the Gaussian heads output the precision factor in units of
  `sqrt(n_obs)` (the scale in units of `1/sqrt(n_obs)`) and `diffs` is divided by
  `n_obs`, where `n_obs` = #training transitions × `N` is the number of observations of
  every child. The posterior precision and the squared score both grow linearly with
  the data size; without this the head starts orders of magnitude too wide and training
  diverges on larger data. `n_obs` is stored in the `state_dict` (`data_size`).
- `normalization` (error divisor) and `logit_scale` (logit multiplier) are separate
  options; JSP uses the dataset size for both. Defaults: `normalization = 1`,
  `logit_scale = null` (= `normalization`).
- `"mlp"` backbone (not in JSP). In the `"gnn"` backbone: dense tensors instead of
  `jraph` edge lists, one edge embedding and one senders / receivers pair per edge
  set, `torch.nn.MultiheadAttention`.
- Full head: masked diagonal entries of `U` are 1 (JSP: the prior scale, 1 by
  default), and its last layer starts at zero like the diagonal head.
- `log_policy`: rows without a valid edge are replaced before the softmax, so their
  gradient is finite.
- Replay buffer: only `(G, action, G')` are stored; masks are recomputed.
- No target network (`update_target_every = 0` is JSP's default). Data batches come
  from the Lightning dataloader instead of being subsampled inside the loss.
- Extras not in JSP: `lr_decay`, `grad_clip`, `density_gradient` (cut the gradient of
  the density term), `transition_chunk_size`, on-policy exploration.

### 19.5 Checks

Tiny exact-posterior instance (section 15; `K = 1`, 96 structures, 400 optimiser
steps, defaults except `lr = 3e-3`; `test_jsp_marginal_matches_exact_posterior`):

| TV to | DynGFN-JSP | DynGFN-hypernet | profile posterior | uniform |
|---|---|---|---|---|
| `P(G | D)` (θ integrated) | 0.10 | 0.19 | 0.18 | 0.64 |
| profile posterior | 0.22 | 0.02 | 0 | |

JSP is closer to `P(G | D)` than the profile posterior is, which DynGFN-hypernet cannot
be. With 1000 steps the distance is 0.07-0.08 on three seeds. The diagonal head is
clearly worse (0.34): weights and bias of a child are correlated.

`θ` (`test_posterior_mean_of_theta_is_near_the_truth`, `K = 1`, `N = 8`, 40
epidemics): the mean of `P_F(θ | G*)` is within 0.25 of the generating values
(`θ* = (1.59, −0.68, −1.07)`, `β* = (0.86, −0.14)`; means `(1.68, −0.71, −1.16)`,
`(0.72, 0.06)`) and within two posterior standard deviations of the exact mode.

Why the residual does not vanish: the exact per-child posterior is not Gaussian. The
Fisher divergence between it and its Laplace approximation is 2-4 per parameter on
this instance, which is the floor of the (unscaled) `diffs` penalty.

Other tests: policy and stop action, masks equal to the environment's, head masks and
densities against `torch.distributions`, the loss formula, gradient flow through the
density term and through the differential penalty, replay buffer, all options
(`gnn`, `diag`, `replay`, `"dataset"` normalisation), same reward and interface as
DynGFN-hypernet, Hydra configs.

Full-size experiment (`N = 20`, `K = 3`, `T = 10`, 100 epidemics, `n_obs = 18000`;
GPU, 20 epochs = 200 optimiser steps, one run each, so far from converged and with
run-to-run variation):

| setting | test AUC (all) | expected SHD (all) | test NLL | time |
|---|---|---|---|---|
| `normalization = 1`, `logit_scale = 1` | 0.51 | 10.2 | 22368 | 50 s |
| `normalization = 100` | 0.68 | 7.3 | 21775 | 78 s |
| `normalization = "dataset"` (JSP) | 0.86 | 25.0 | 22107 | 438 s |
| `logit_scale = "sqrt_dataset"` (config default) | 0.80 | 23.3 | 21552 | 237 s |
| `logit_scale = "dataset"` | 0.90 | 20.4 | 21650 | 391 s |
| DynGFN-hypernet (two runs) | 0.82, 0.86 | 16.8, 17.4 | 21482, 21536 | 59 s |

Without logit scaling the policy does not learn at this data size (samples stay
near-empty). On the tiny instance the ranking is different: `logit_scale = 1` and
`"sqrt_dataset"` give TV 0.10-0.12, `"dataset"` 0.25 and
`normalization = "dataset"` 0.38 (dividing the error by `n_obs` down-weights it
against the penalty). `configs/model/epidemic_dyn_gfn_jsp.yaml` therefore sets
`logit_scale: "sqrt_dataset"`, `normalization: 1`; the Python default
(`logit_scale = None`) keeps JSP's coupling.

Cost: a JSP step is several times slower than a hypernet step (two network passes,
the likelihood and its second-order gradient for every collected transition), and it
grows with the length of the trajectories.

Decisions (project owner): both heads, both exploration schemes and both backbones are
implemented and configurable; defaults `theta_head = "full"`,
`exploration = "on_policy"`, `backbone = "mlp"`.

## 20. Benchmark

Commands and outputs are in the README ("Epidemic benchmark"). This section defines
what is computed.

### 20.1 Protocol

- **Run** = one `(method, cell, seed)`. A *cell* is a data configuration: the
  datamodule defaults, then `data` in `configs/benchmark.yaml`, then the overrides of
  the cell (`cells` in the grid file). `edge_prob` sets `p_intra = p_self =
  p_contact_edge`.
- **Identical data.** The dataset (ground truth `(G*, θ*, β*)`, contact graph,
  epidemics, train / held-out split) is generated from the cell and `seed` only; the
  method never enters. The model is seeded with the same `seed`.
- **Held-out epidemics.** `data.heldout_fraction` (0.2) of the epidemics are never
  part of `D_t`; they are used whole for the predictive metrics.
- **Checkpoints.** `t = round(f · T)` observed slices for `f` in
  `checkpoints.fractions` (default 0.25, 0.5, 0.75, 1), clipped to `[2, T]`. `D_t` is
  the first `t − 1` transitions of every training epidemic (`CheckpointData`), served
  as one full batch.
- **Refit** (`refit`): `"scratch"` (default) fits a new model on every `D_t` with the
  same seed and budget; `"warm"` continues the model of the previous checkpoint for
  `budget.warm_steps` more steps.
- **Matched compute: optimiser steps.** Every fit takes `budget.n_steps` optimiser
  steps. One step is one full-batch training step with one update per network
  (DynGFN-hypernet: `gfn_freq = energy_freq = 1`, i.e. one GFN and one hypernetwork
  update; DynGFN-JSP: `steps_per_batch = 1`; Dyn-DiBS / Dyn-BCD: one update). The
  uniform exploration of the two GFN methods decays from `alpha` to
  `alpha · exploration.final_fraction` over a fit. A step does **not** cost the same
  for every method, so three compute measures are logged as metrics next to it:
  `wall_clock_train_s`, `likelihood_evaluations` (number of `(G, θ)` pairs scored
  against the data, counted in `EpidemicLikelihood.cpds`) and `optimizer_steps`; also
  `wall_clock_sample_s` and `n_samples` (`budget.n_samples` posterior samples). With
  `refit="warm"` the compute measures are cumulative.
- **Grid.** Hydra multirun over `method`, `cell`, `seed` (`hydra.sweeper.params` in
  the grid file). Full grid: one hyperparameter at a time around `N = 20`, `K = 3`,
  `T = 10`, `p_contact = 0.3`, `edge_prob = 0.3`: `N ∈ {10, 50}`, `K ∈ {1, 5}`,
  `T ∈ {5, 20}`, `p_contact ∈ {0.1, 0.5}`, `edge_prob ∈ {0.2, 0.5}`; 11 cells × 4
  methods × 5 seeds = 220 runs. `test_policy` and `B` are columns and config keys with
  the single implemented value (`"all"`, 0); anything else raises
  `NotImplementedError`.

Measured cost. Quick grid (`K = 1`, 32 runs, 3 checkpoints, 150 steps): 5 minutes on
a laptop CPU. Full grid: not run here. One base-cell fit on an RTX 4070 takes about
0.5 s per step for Dyn-DiBS and about 3 s per step for DynGFN-JSP at `t = T`, so with
`budget.n_steps = 2000` a DynGFN-JSP run (4 checkpoints) takes several hours; lower
`budget.n_steps` or raise the launcher's `timeout_min` accordingly.

### 20.2 Metrics (`evaluate_posterior`)

All from posterior samples `(states, theta, bias)` and the truth; fixed and forbidden
edges are excluded everywhere. Suffix `_intra`, `_self`, `_contact`, `_all` = edge set.

| metric | definition |
|---|---|
| `shd_*`, `tshd_*`, `tpr_*`, `fdr_*`, `auc_*`, `ap_*`, `f1_*`, `specificity_*` | existing `compare_graphs`, mean over samples (`shd` = expected SHD); skipped for an edge set whose truth has no edge |
| `bayes_shd_*`, `bayes_tshd_*`, `bayes_cover_*`, `bayes_diversity_*`, `avg_sparsity_*` | existing Bayesian hooks (section 16) |
| `edge_auroc_*`, `edge_auprc_*` | free edges ranked by their posterior marginal `P(edge)` against `G*` |
| `edge_ece_*`, `edge_brier_*` | calibration of the edge marginals (10 bins) and their Brier score |
| `graph_entropy`, `n_unique_graphs` | entropy (bits) and support of the empirical distribution over sampled graphs |
| `true_graph_prob`, `map_graph_prob`, `map_graph_shd`, `min_shd` | mass on `G*`; mass and SHD of the most frequent graph; best SHD among samples |
| `tv_exact_marginal`, `tv_exact_profile` | tiny instances (at most `eval.exact_max_free` = 12 free edges, i.e. `K = 1`): total variation between the sampled graphs and the exact `P(G | D_t)` / the profile posterior (section 15). `tv_uniform_marginal`, `tv_profile_marginal` are reference values that depend on the data only. The exact posterior is cached per dataset |
| `theta_rmse_*`, `theta_mae_*` | error of the posterior mean on the **true** edges (groups `intra`, `self`, `contact`, `bias`, `all`); the mean is over the samples that contain the edge |
| `theta_std_*`, `theta_cover90_*` | mean posterior std; share of true values inside the central 90% interval |
| `theta_edge_prob_*` | mean posterior probability of the true edges (a true edge no sample contains has no estimate and only lowers this) |
| `heldout_ll_x`, `heldout_ll_y`, `heldout_ll` | held-out one-step log-probability under the posterior predictive `mean_s P(next | prev, G_s, θ_s)`: per feature value, per infection (test) outcome of a susceptible individual, and both |
| `forecast_brier`, `forecast_auroc` | one-step infection probability of susceptible held-out individuals against the outcome |
| `forecast_curve_rmse`, `forecast_final_error` | multi-step: `eval.n_forecast_samples` posterior samples simulated forward from the first slice of every held-out epidemic; error of the mean infected fraction |
| `valid_fraction` | share of samples that are valid structures |
| compute | `optimizer_steps`, `likelihood_evaluations`, `wall_clock_train_s`, `wall_clock_sample_s`, `n_samples` |

Artifacts per checkpoint (`artifacts/t<t>/`): `theta_table.csv` (one row per
parameter: true value, edge probability, posterior mean / std / 5% / 95% quantiles,
error), `graphs.txt` (ground truth against the `eval.top_k` most probable sampled
graphs, with missing and extra edges), `edge_marginals.npy`, `truth.npy`.

### 20.3 Output

`results.csv` columns: `method, cell, seed, N, K, T, n_epidemics, p_contact, p_intra,
p_self, p_contact_edge, test_policy, B, refit, t, n_transitions, metric, value`.
`benchmark_report.py <dir>` writes the summary (mean ± std over
seeds), the plots against `t` and against each swept hyperparameter, the graph
comparison and the parameter comparison (README).

Decisions (project owner): one-at-a-time grid with 5 seeds; checkpoints at fractions
of `T`; both refit modes, default from scratch; compute matched by optimiser steps;
all four proposed extra metrics; `test_policy` / `B` kept as axes with the single
implemented value.

Chosen during implementation (not asked; change if wrong):

- One optimiser step = one update of every network of the method (above).
- `θ` error is conditional on the edge being sampled.
- `heldout_ll_y` and the one-step forecast use susceptible individuals only (infected
  ones stay infected under SI).
- `edge_set_metrics` now evaluates `compare_graphs` once per distinct sampled graph
  (weighted mean); the values are unchanged and the evaluation is much faster.
- `EpidemicLikelihood` counts its evaluations (`n_evaluations`).
- The quick grid uses `K = 1` so that the exact posterior is part of it.

