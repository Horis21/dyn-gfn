"""Lightning datamodule for the epidemic 2TPRM simulator."""

import hashlib
import json
import os
import time
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, Subset

from src import utils

from .interventions import make_test_policy
from .prm import TwoTPRM, sample_contact_graph, sample_two_tprm
from .simulator import observe_infection, simulate

log = utils.get_logger(__name__)

LOADER_KEYS = ("data_dir", "train_val_test_split", "batch_size", "num_workers")
LOADER_KEYS += ("pin_memory",)


class EpidemicDataset(Dataset):
    """One item = one transition ``t -> t+1`` of one epidemic: ``(x, y, dx, dy, GC)``.

    Item ``idx`` is transition ``idx % (T-1)`` of epidemic ``idx // (T-1)``. ``contact``
    is ``[N, N]`` (shared) or ``[n_epidemics, N, N]``.
    """

    def __init__(self, x, y, dx, dy, contact, steps_per_epidemic):
        self.x, self.y, self.dx, self.dy = x, y, dx, dy
        self.contact, self.steps = contact, steps_per_epidemic

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        gc = (
            self.contact if self.contact.dim() == 2 else self.contact[idx // self.steps]
        )
        return self.x[idx], self.y[idx], self.dx[idx], self.dy[idx], gc


class EpidemicDataModule(LightningDataModule):
    """Simulated epidemics from a random ground-truth :class:`TwoTPRM`.

    A batch is ``(x, y, dx, dy, GC)``:
        x   ``[B, N, K]`` float32  features ``X_t``
        y   ``[B, N]``    float32  infection ``Y_t`` (1 = infected)
        dx  ``[B, N, K]`` float32  ``X_{t+1} - X_t`` in {-1, 0, 1}
        dy  ``[B, N]``    float32  ``Y_{t+1} - Y_t`` in {0, 1} under SI
        GC  ``[B, N, N]`` int64    the observed contact graph ``G_C`` of the epidemic

    Attributes: ``prm`` (ground truth), ``G`` / ``theta`` ``[3, K+1, K+1]``, ``beta``
    ``[K+1]``, ``X`` ``[n_epidemics, T, N, K]``, ``Y`` / ``Y_obs`` / ``Y_mask``
    ``[n_epidemics, T, N]``, ``actions`` ``[n_epidemics, T-1, N]``, ``contact``
    ``[N, N]`` or ``[n_epidemics, N, N]``. :meth:`history` returns ``D_t``.
    """

    def __init__(
        self,
        data_dir: str = "data/",
        N: int = 20,
        K: int = 3,
        T: int = 20,
        n_epidemics: int = 100,
        share_contact_graph: bool = True,
        p_contact: float = 0.2,
        connected_contact_graph: bool = True,
        p_intra: float = 0.3,
        p_self: float = 0.3,
        p_contact_edge: float = 0.3,
        theta_intra_mean: float = 0.0,
        theta_intra_std: float = 3.0,
        theta_self_mean: float = 0.0,
        theta_self_std: float = 3.0,
        theta_contact_mean: float = 0.0,
        theta_contact_std: float = 3.0,
        beta_feature_mean: float = 0.0,
        beta_feature_std: float = 1.0,
        beta_inf_mean: float = -2.0,
        beta_inf_std: float = 0.5,
        cpd: str = "nonlinear",
        max_order: Optional[int] = 2,
        theta_interaction_mean: float = 0.0,
        theta_interaction_std: float = 1.0,
        theta_min: float = 1.0,
        feature_persistence: float = 4.0,
        n_init_infected: int = 1,
        p_init_features: float = 0.5,
        M: str = "SI",
        infection_observation: str = "full",
        test_policy: Optional[str] = "all",
        B: int = 0,
        seed: int = 0,
        train_val_test_split: Optional[
            Union[Tuple[float, float, float], Sequence[float]]
        ] = (0.8, 0.1, 0.1),
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        **kwargs,
    ):
        """
        Args:
            T: number of slices per epidemic (``T - 1`` transitions).
            cpd: ``"nonlinear"`` (logistic CPD with interaction terms, default) or
                ``"linear"``. See :class:`TwoTPRM`.
            max_order: maximal interaction order ``d`` of the non-linear CPD
                (2 = pairwise; ``None`` = all orders).
            theta_min: minimum ``|theta|`` of every present edge (default 1; 0 = off).
            feature_persistence: weight of a self edge ``f_k -> f_k`` added to every
                feature (default 4; 0 = off). See :func:`sample_two_tprm`.
            share_contact_graph: one ``G_C`` for all epidemics, else one per epidemic.
            connected_contact_graph: join the components of every sampled ``G_C`` so
                that the graph is connected (see :func:`sample_contact_graph`).
            test_policy, B: testing policy and its per-step budget. ``"all"`` tests
                everybody at every step (ignores ``B``); ``None`` / ``"none"`` tests
                nobody; anything else raises ``NotImplementedError``. Infection is
                currently observed for everybody regardless (``infection_observation``).
            train_val_test_split: fractions of *epidemics* per split, or ``None`` to
                use every epidemic for train, val and test.
            seed: single seed for G*, theta*, G_C, the epidemics and the split.
        """
        super().__init__()
        if train_val_test_split is not None:
            train_val_test_split = [float(f) for f in train_val_test_split]
        self.save_hyperparameters(logger=True)
        hp = self.hparams
        policy = make_test_policy(test_policy, B)

        gen_keys = sorted(set(hp.keys()) - set(LOADER_KEYS) - set(kwargs.keys()))
        gen_hparams = {k: hp[k] for k in gen_keys}
        digest = hashlib.md5(
            json.dumps(gen_hparams, sort_keys=True).encode()
        ).hexdigest()
        name = f"{M}-N{N}-K{K}-T{T}-n{n_epidemics}-seed{seed}-{digest[:10]}.pt"
        data_path = os.path.join(self.folder, name)

        if os.path.exists(data_path):
            log.info(f"Loading data from {data_path}")
            d = torch.load(data_path, weights_only=False)
            self.prm = TwoTPRM.from_state_dict(d["prm"])
            contact, X, Y, actions = d["contact"], d["X"], d["Y"], d["actions"]
        else:
            start = time.time()
            prm_seed, contact_seed, sim_seed = np.random.SeedSequence(seed).spawn(3)
            self.prm = sample_two_tprm(
                K=K,
                p_intra=p_intra,
                p_self=p_self,
                p_contact_edge=p_contact_edge,
                theta_intra=(theta_intra_mean, theta_intra_std),
                theta_self=(theta_self_mean, theta_self_std),
                theta_contact=(theta_contact_mean, theta_contact_std),
                beta_feature=(beta_feature_mean, beta_feature_std),
                beta_inf=(beta_inf_mean, beta_inf_std),
                cpd=cpd,
                max_order=max_order,
                theta_interaction=(theta_interaction_mean, theta_interaction_std),
                theta_min=theta_min,
                feature_persistence=feature_persistence,
                model=M,
                n_init_infected=n_init_infected,
                p_init_features=p_init_features,
                seed=prm_seed,
            )
            n_graphs = 1 if share_contact_graph else n_epidemics
            graph_seeds = contact_seed.generate_state(n_graphs)
            contact = np.stack(
                [sample_contact_graph(N, p_contact, int(s), connected_contact_graph) for s in graph_seeds]
            )
            contact = contact[0] if share_contact_graph else contact
            sim = simulate(self.prm, contact, T, n_epidemics, sim_seed, policy)
            X, Y, actions = sim["X"], sim["Y"], sim["actions"]
            log.info(
                f"Simulated {n_epidemics} epidemics (N={N}, K={K}, T={T}) "
                f"in {time.time() - start:0.1f} seconds"
            )
            os.makedirs(self.folder, exist_ok=True)
            torch.save(
                {
                    "prm": self.prm.state_dict(),
                    "contact": contact,
                    "X": X,
                    "Y": Y,
                    "actions": actions,
                    "hparams": gen_hparams,
                },
                data_path,
            )

        Y_obs, Y_mask = observe_infection(Y, infection_observation)
        self.X, self.Y = torch.from_numpy(X), torch.from_numpy(Y)
        self.Y_obs, self.Y_mask = torch.from_numpy(Y_obs), torch.from_numpy(Y_mask)
        self.actions = torch.from_numpy(actions)
        self.contact = torch.from_numpy(contact)
        self.G = torch.from_numpy(self.prm.G)
        self.theta = torch.from_numpy(self.prm.theta)
        self.beta = torch.from_numpy(self.prm.beta)

        # sample index = epidemic * (T - 1) + t
        x, y = self.X.to(torch.float32), self.Y_obs.to(torch.float32)
        self.data_x = x[:, :-1].reshape(-1, N, K)
        self.data_y = y[:, :-1].reshape(-1, N)
        self.velocity_x = (x[:, 1:] - x[:, :-1]).reshape(-1, N, K)
        self.velocity_y = (y[:, 1:] - y[:, :-1]).reshape(-1, N)
        self.split_dataset()

    # TODO: make sure to use y_mask and actions only if they are relevant for the gfn
    def history(self, epidemic: int, t: Optional[int] = None) -> dict:
        """``D_t = {(X_0,Y_0), a_0, ..., a_{t-1}, (X_t,Y_t)}`` of one epidemic plus its
        ``G_C``: ``X [t+1, N, K]``, ``Y [t+1, N]``, ``Y_mask [t+1, N]``,
        ``a [t, N]``, ``G_C [N, N]``. ``t`` defaults to the last slice ``T - 1``."""
        t = self.hparams.T - 1 if t is None else t
        if not 0 <= t < self.hparams.T:
            raise ValueError(f"t must be in [0, {self.hparams.T - 1}]")
        return {
            "X": self.X[epidemic, : t + 1],
            "Y": self.Y_obs[epidemic, : t + 1],
            "Y_mask": self.Y_mask[epidemic, : t + 1],
            "a": self.actions[epidemic, :t],
            "G_C": self.contact if self.contact.dim() == 2 else self.contact[epidemic],
        }

    def split_dataset(self):
        hp = self.hparams
        dataset = EpidemicDataset(
            self.data_x,
            self.data_y,
            self.velocity_x,
            self.velocity_y,
            self.contact,
            hp.T - 1,
        )
        if hp.train_val_test_split is None:
            self.data_train, self.data_val, self.data_test = dataset, dataset, dataset
            return
        fractions = np.asarray(hp.train_val_test_split, dtype=np.float64)
        if len(fractions) != 3 or fractions.min() < 0 or fractions.sum() > 1 + 1e-8:
            raise ValueError("train_val_test_split must be 3 fractions summing to <= 1")
        n = hp.n_epidemics
        n_val, n_test = int(round(fractions[1] * n)), int(round(fractions[2] * n))
        n_train = min(int(round(fractions[0] * n)), n - n_val - n_test)
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(hp.seed))
        steps = torch.arange(hp.T - 1)
        subsets, start = [], 0
        for size in (n_train, n_val, n_test):
            epidemics = perm[start : start + size].sort().values
            idx = (epidemics[:, None] * (hp.T - 1) + steps[None, :]).reshape(-1)
            subsets.append(Subset(dataset, idx.tolist()))
            start += size
        self.data_train, self.data_val, self.data_test = subsets

    @property
    def folder(self) -> str:
        return os.path.join(self.hparams.data_dir, self.__class__.__name__)

    def _dataloader(self, dataset, shuffle):
        return DataLoader(
            dataset=dataset,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
        )

    def train_dataloader(self):
        return self._dataloader(self.data_train, shuffle=True)

    def val_dataloader(self):
        return self._dataloader(self.data_val, shuffle=False)

    def test_dataloader(self):
        return self._dataloader(self.data_test, shuffle=False)
