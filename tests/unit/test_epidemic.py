import networkx as nx
import numpy as np
import pytest
import torch
from hydra import compose, initialize
from hydra.utils import instantiate

from src.datamodules.epidemic import (
    CONTACT,
    INTRA,
    SELF,
    EpidemicDataModule,
    InitialDistribution,
    RandomTestPolicy,
    TestPolicy,
    TwoTPRM,
    apply_action,
    fixed_edge_mask,
    forbidden_edge_mask,
    free_edge_mask,
    get_epidemic_model,
    make_test_policy,
    observe_infection,
    sample_contact_graph,
    sample_two_tprm,
    simulate,
    validate_test_action,
)

DENSE = dict(p_intra=0.7, p_self=0.7, p_contact_edge=0.7)


def gate_only_prm(K, beta_inf, n_init_infected=1):
    """Structure with nothing but the transmission gate."""
    beta = np.zeros(K + 1)
    beta[K] = beta_inf
    return TwoTPRM(
        G=fixed_edge_mask(K),
        theta=np.zeros((3, K + 1, K + 1)),
        beta=beta,
        p0=InitialDistribution(n_init_infected, 0.5),
    )


def random_states(rng, shape, N, K):
    X = rng.integers(0, 2, size=shape + (N, K))
    Y = rng.integers(0, 2, size=shape + (N,))
    return X, Y


@pytest.mark.parametrize("seed", range(10))
def test_intra_slice_is_acyclic(seed):
    K = 6
    prm = sample_two_tprm(K, seed=seed, **DENSE)
    intra = prm.G[INTRA]
    assert intra.sum() > 0 and np.diag(intra).sum() == 0
    graph = nx.from_numpy_array(intra.T, create_using=nx.DiGraph)
    assert nx.is_directed_acyclic_graph(graph)
    # the sampling order respects every intra edge parent -> child
    position = {b: n for n, b in enumerate(prm.topological_order())}
    assert all(position[a] < position[b] for b, a in zip(*intra.nonzero()))

    cyclic = prm.G.copy()
    child, parent = (int(v[0]) for v in intra.nonzero())
    cyclic[INTRA, parent, child] = 1
    with pytest.raises(ValueError, match="acyclic"):
        TwoTPRM(G=cyclic, theta=np.zeros_like(prm.theta), beta=prm.beta)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("p", [0.0, 1.0])
def test_fixed_and_forbidden_edges(seed, p):
    K = 4
    prm = sample_two_tprm(K, p_intra=p, p_self=p, p_contact_edge=p, seed=seed)
    fixed, forbidden, free = (
        fixed_edge_mask(K),
        forbidden_edge_mask(K),
        free_edge_mask(K),
    )
    assert fixed.sum() == 1 and fixed[CONTACT, K, K]
    assert not (fixed & forbidden).any() and (free == ~(fixed | forbidden)).all()
    assert prm.G[CONTACT, K, K] == 1  # transmission gate, even with p = 0
    assert prm.theta[CONTACT, K, K] == 0  # ... and it has no parameter
    assert prm.G[SELF, K, K] == 0  # persistence is not an edge of G
    assert prm.G[CONTACT, :K, K].sum() == 0  # Inf_j never drives a feature of i
    assert prm.G[forbidden].sum() == 0
    assert ((prm.theta != 0) == prm.param_mask()).all()
    if p == 1.0:  # every free inter-slice edge is present
        assert (prm.G[SELF] == free[SELF]).all()
        assert (prm.G[CONTACT] == (free | fixed)[CONTACT]).all()
    else:
        assert prm.G.sum() == 1

    zeros = np.zeros((3, K + 1, K + 1))
    for edge in [(SELF, K, K), (CONTACT, 0, K), (INTRA, 1, 1)]:
        bad = fixed.astype(int)
        bad[edge] = 1
        with pytest.raises(ValueError, match="forbidden"):
            TwoTPRM(G=bad, theta=zeros, beta=np.zeros(K + 1))
    with pytest.raises(ValueError, match="gate"):
        TwoTPRM(G=zeros, theta=zeros, beta=np.zeros(K + 1))


@pytest.mark.parametrize("seed", range(5))
def test_no_dependency_between_non_contacts(seed):
    N, K = 8, 3
    prm = sample_two_tprm(K, p_intra=0.7, p_self=0.7, p_contact_edge=1.0, seed=seed)
    C = sample_contact_graph(N, 0.3, seed)
    assert (C == C.T).all() and np.diag(C).sum() == 0 and 0 < C.sum() < N * (N - 1)
    rng = np.random.default_rng(seed)
    X_t, Y_t = random_states(rng, (300,), N, K)
    X_next, Y_next = random_states(rng, (300,), N, K)
    Y_t[:, 0] = 0  # keep some susceptibles everywhere
    base = prm.transition_probs(X_t, Y_t, X_next, Y_next, C)
    affected = np.zeros((N, N), dtype=bool)  # [i, j]: slice t of j changes P for i
    for j in range(N):
        X_flip, Y_flip = X_t.copy(), Y_t.copy()
        X_flip[:, j], Y_flip[:, j] = 1 - X_t[:, j], 1 - Y_t[:, j]
        probs = prm.transition_probs(X_flip, Y_flip, X_next, Y_next, C)
        affected[:, j] = ((probs - base).abs() > 1e-12).any(0).any(-1).numpy()
    non_contact = (C == 0) & ~np.eye(N, dtype=bool)
    assert not affected[non_contact].any()
    assert affected[C == 1].all()  # contacts do matter (at least through the gate)


@pytest.mark.parametrize("share", [True, False])
def test_si_monotonicity_and_initial_state(share):
    N, K, T, n = 12, 3, 15, 60
    prm = sample_two_tprm(K, n_init_infected=2, beta_inf=(0.0, 0.1), seed=3, **DENSE)
    C = sample_contact_graph(N, 0.3, 0)
    if not share:
        C = np.stack([sample_contact_graph(N, 0.3, s) for s in range(n)])
    sim = simulate(prm, C, T=T, n_epidemics=n, seed=0)
    X, Y = sim["X"], sim["Y"]
    assert X.shape == (n, T, N, K) and Y.shape == (n, T, N)
    assert set(np.unique(X)) <= {0, 1} and set(np.unique(Y)) <= {0, 1}
    assert (Y[:, 0].sum(-1) == 2).all()  # exactly n_init_infected at t=0
    assert (np.diff(Y.astype(int), axis=1) >= 0).all()  # infection is absorbing
    assert Y[:, -1].sum() > Y[:, 0].sum()  # and it does spread
    # a newly infected individual had an infected contact one step earlier
    exposed = np.einsum("...ij,...tj->...ti", C, Y[:, :-1]) > 0
    newly = np.diff(Y.astype(int), axis=1) == 1
    assert (exposed | ~newly).all()

    ll = prm.log_likelihood(X, Y, C)
    assert ll.shape == (n,) and torch.isfinite(ll).all()
    recovered = Y.copy()
    recovered[:, -1] = 0  # a recovery is impossible under SI
    assert torch.isinf(prm.log_likelihood(X, recovered, C)).all()
    wrong_start = Y.copy()
    wrong_start[:, :] = 1  # N != n_init_infected infected at t=0
    assert torch.isinf(prm.log_likelihood(X, wrong_start, C)).all()


def test_only_si_is_implemented():
    assert get_epidemic_model("SI").states == ("S", "I")
    for name in ("SIS", "SIR"):
        with pytest.raises(NotImplementedError):
            get_epidemic_model(name)
        with pytest.raises(NotImplementedError):
            sample_two_tprm(2, model=name)
    with pytest.raises(ValueError):
        get_epidemic_model("SEIR")
    with pytest.raises(NotImplementedError):
        observe_infection(np.zeros((1, 2, 3)), "tested_only")


@pytest.mark.parametrize("seed", [1, 2])
def test_empirical_transition_frequencies_match_cpds(seed):
    N, K, n = 4, 2, 300_000
    prm = sample_two_tprm(
        K,
        p_intra=1.0,
        p_self=1.0,
        p_contact_edge=1.0,
        beta_inf=(-0.5, 0.2),
        n_init_infected=2,
        seed=seed,
    )
    assert prm.G[INTRA].sum() == 3 and prm.G[CONTACT, K, :K].sum() == K
    C = nx.to_numpy_array(nx.path_graph(N), dtype=np.int64)
    sim = simulate(prm, C, T=2, n_epidemics=n, seed=seed)
    X, Y = sim["X"], sim["Y"]
    probs = prm.transition_probs(X[:, 0], Y[:, 0], X[:, 1], Y[:, 1], C).numpy()
    nxt = np.concatenate([X[:, 1], Y[:, 1, :, None]], axis=-1)
    checked = np.zeros(K + 1, dtype=int)
    for i in range(N):
        for b in range(K + 1):
            # every distinct parent configuration yields one CPD entry
            values, inverse, counts = np.unique(
                probs[:, i, b].round(12), return_inverse=True, return_counts=True
            )
            freq = np.bincount(inverse, weights=nxt[:, i, b]) / counts
            for p, f, c in zip(values, freq, counts):
                if c < 2000:
                    continue
                assert abs(f - p) < 5 * np.sqrt(p * (1 - p) / c) + 1e-9, (i, b, p, f)
                checked[b] += 0 < p < 1
    assert (checked[:K] >= N).all()  # logistic feature CPDs
    assert checked[K] >= N  # noisy-OR entries strictly inside (0, 1)

    # noisy-OR by hand for the inner individual 1 (contacts 0 and 2)
    W, eta_terms = prm.theta, prm.beta[K]
    S_t = np.concatenate([X[:, 0], Y[:, 0, :, None]], axis=-1).astype(float)
    eta = eta_terms + nxt[:, 1] @ W[INTRA, K] + S_t[:, 1] @ W[SELF, K]
    escape = np.ones(n)
    for j in (0, 2):
        p_j1 = 1 / (1 + np.exp(-(eta + S_t[:, j, :K] @ W[CONTACT, K, :K])))
        escape *= np.where(S_t[:, j, K] == 1, 1 - p_j1, 1.0)
    by_hand = np.where(S_t[:, 1, K] == 1, 1.0, 1 - escape)
    assert np.allclose(probs[:, 1, K], by_hand, atol=1e-10)

    # the log-likelihood helper is P0 times the Bernoulli CPDs
    m = 1000
    with np.errstate(divide="ignore"):
        ref = np.where(nxt[:m] == 1, np.log(probs[:m]), np.log1p(-probs[:m]))
    ref = ref.sum((-1, -2)) + N * K * np.log(0.5) - np.log(6)  # C(4, 2) = 6
    ll = prm.log_likelihood(X[:m], Y[:m], C).numpy()
    assert np.allclose(ll, ref, atol=1e-8)


@pytest.mark.parametrize("beta_inf", [-2.0, 0.3])
def test_gate_only_reduces_to_model_1_exposure(beta_inf):
    """With only the transmission gate: P(infect) = 1 - (1 - p)^{#infected contacts}."""
    N, K = 9, 2
    prm = gate_only_prm(K, beta_inf)
    p = 1 / (1 + np.exp(-beta_inf))
    C = sample_contact_graph(N, 0.5, 1)
    rng = np.random.default_rng(0)
    X_t, Y_t = random_states(rng, (500,), N, K)
    X_next, Y_next = random_states(rng, (500,), N, K)
    probs = prm.transition_probs(X_t, Y_t, X_next, Y_next, C).numpy()
    n_infected_contacts = Y_t @ C
    assert n_infected_contacts.max() >= 3 and n_infected_contacts.min() == 0
    expected = np.where(Y_t == 1, 1.0, 1 - (1 - p) ** n_infected_contacts)
    assert np.allclose(probs[..., K], expected, atol=1e-12)
    assert np.allclose(probs[..., :K], 0.5)  # features: sigmoid(beta = 0), no parents

    # and the simulator follows it
    path = nx.to_numpy_array(nx.path_graph(3), dtype=np.int64)
    n = 200_000
    sim = simulate(gate_only_prm(K, beta_inf, 2), path, T=2, n_epidemics=n, seed=0)
    Y0, Y1 = sim["Y"][:, 0], sim["Y"][:, 1]
    for start, target, k in [((1, 1, 0), 2, 1), ((1, 0, 1), 1, 2), ((0, 1, 1), 0, 1)]:
        rows = (Y0 == start).all(1)
        q = 1 - (1 - p) ** k
        freq, c = Y1[rows, target].mean(), rows.sum()
        assert abs(freq - q) < 5 * np.sqrt(q * (1 - q) / c)


def test_test_policy_respects_budget(tmpdir):
    N, B = 6, 2
    assert make_test_policy(None, B) is None and make_test_policy("none", B) is None
    with pytest.raises(ValueError):
        make_test_policy("unknown", B)
    with pytest.raises(ValueError):
        RandomTestPolicy(-1)

    assert validate_test_action([1, 0, 1, 0, 0, 0], N, B).sum() == 2
    for bad in ([1, 1, 1, 0, 0, 0], [1, 0, 0], [2, 0, 0, 0, 0, 0]):
        with pytest.raises(ValueError):
            validate_test_action(bad, N, B)

    class FirstM(TestPolicy):
        def __init__(self, B, m):
            super().__init__(B)
            self.m = m

        def select(self, history, t, rng):
            return np.arange(N) < self.m

    history = {"G_C": np.zeros((N, N))}
    assert FirstM(B, 2)(history, 0, None).sum() == 2
    with pytest.raises(ValueError, match="budget"):
        FirstM(B, 3)(history, 0, None)

    # concrete policies and the effect of an action are not implemented yet
    policy = make_test_policy("random", B)
    assert isinstance(policy, RandomTestPolicy) and policy.B == B
    with pytest.raises(NotImplementedError):
        policy(history, 0, np.random.default_rng(0))
    with pytest.raises(NotImplementedError):
        apply_action(None, None, None, None, None)
    kwargs = dict(data_dir=tmpdir, N=N, K=2, T=4, n_epidemics=3, B=B)
    with pytest.raises(NotImplementedError):
        EpidemicDataModule(test_policy="random", **kwargs)
    dm = EpidemicDataModule(test_policy=None, **kwargs)
    assert dm.actions.shape == (3, 3, N) and (dm.actions.sum(-1) <= B).all()
    # "all": everybody is tested at every step, whatever the budget
    everybody = EpidemicDataModule(test_policy="all", **kwargs)
    assert everybody.actions.all() and everybody.Y_mask.all()
    assert torch.equal(everybody.X, dm.X) and torch.equal(everybody.Y, dm.Y)


@pytest.mark.parametrize("share", [True, False])
def test_determinism_under_seed(share, tmpdir):
    kwargs = dict(
        N=6,
        K=3,
        T=6,
        n_epidemics=20,
        share_contact_graph=share,
        p_contact=0.4,
        batch_size=8,
        **DENSE,
    )
    a = EpidemicDataModule(data_dir=tmpdir / "a", seed=7, **kwargs)
    b = EpidemicDataModule(data_dir=tmpdir / "b", seed=7, **kwargs)  # re-simulated
    c = EpidemicDataModule(data_dir=tmpdir / "a", seed=7, **kwargs)  # loaded from disk
    d = EpidemicDataModule(data_dir=tmpdir / "a", seed=8, **kwargs)
    for other in (b, c):
        for key in ("G", "theta", "beta", "contact", "X", "Y", "data_x", "velocity_y"):
            assert torch.equal(getattr(a, key), getattr(other, key)), key
        assert a.data_val.indices == other.data_val.indices
    assert not torch.equal(a.X, d.X) and not torch.equal(a.beta, d.beta)
    assert a.contact.shape == ((6, 6) if share else (20, 6, 6))
    if not share:
        assert not torch.equal(a.contact[0], a.contact[1])


@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize("split", [(0.6, 0.2, 0.2), None])
def test_datamodule_batch_format(share, split, tmpdir):
    N, K, T, n, batch_size = 5, 3, 6, 20, 4
    dm = EpidemicDataModule(
        data_dir=tmpdir,
        N=N,
        K=K,
        T=T,
        n_epidemics=n,
        share_contact_graph=share,
        p_contact=0.5,
        train_val_test_split=split,
        batch_size=batch_size,
        seed=0,
    )
    sizes = [len(dm.data_train), len(dm.data_val), len(dm.data_test)]
    expected = [n] * 3 if split is None else [12, 4, 4]
    assert sizes == [e * (T - 1) for e in expected]

    x, y, dx, dy, gc = next(iter(dm.train_dataloader()))
    assert x.shape == dx.shape == (batch_size, N, K)
    assert y.shape == dy.shape == (batch_size, N)
    assert gc.shape == (batch_size, N, N) and gc.dtype == torch.int64
    assert all(v.dtype == torch.float32 for v in (x, y, dx, dy))
    assert set(dx.unique().tolist()) <= {-1.0, 0.0, 1.0}
    assert set(dy.unique().tolist()) <= {0.0, 1.0}

    X, Y = dm.X.float(), dm.Y.float()
    assert dm.X.shape == (n, T, N, K) and dm.Y.shape == (n, T, N)
    assert torch.equal(dm.Y_obs, dm.Y) and dm.Y_mask.all()
    assert torch.equal(dm.data_x.reshape(n, T - 1, N, K), X[:, :-1])
    assert torch.equal(dm.velocity_x.reshape(n, T - 1, N, K), X[:, 1:] - X[:, :-1])
    assert torch.equal(dm.data_y.reshape(n, T - 1, N), Y[:, :-1])
    assert torch.equal(dm.velocity_y.reshape(n, T - 1, N), Y[:, 1:] - Y[:, :-1])
    assert dm.G.shape == dm.theta.shape == (3, K + 1, K + 1) and dm.beta.shape == (
        K + 1,
    )

    # every item carries the contact graph of its own epidemic
    val = dm.data_val
    dataset = val.dataset if split is not None else val
    for idx in (0, T - 1, 3 * (T - 1) + 2):
        e, t = divmod(idx, T - 1)
        item = dataset[idx]
        assert torch.equal(item[0], X[e, t]) and torch.equal(item[1], Y[e, t])
        assert torch.equal(item[4], dm.contact if share else dm.contact[e])

    # D_t
    hist = dm.history(epidemic=2, t=3)
    assert hist["X"].shape == (4, N, K) and hist["Y"].shape == (4, N)
    assert hist["a"].shape == (3, N) and hist["G_C"].shape == (N, N)
    assert torch.equal(hist["X"], dm.X[2, :4])
    assert dm.history(2)["X"].shape[0] == T
    ll = dm.prm.log_likelihood(dm.X, dm.Y, dm.contact)
    assert ll.shape == (n,) and torch.isfinite(ll).all()


def test_hydra_config(tmpdir):
    with initialize(version_base="1.2", config_path="../../configs/datamodule"):
        cfg = compose("epidemic", overrides=[f"data_dir={tmpdir}", "n_epidemics=10"])
    dm = instantiate(cfg)
    assert isinstance(dm, EpidemicDataModule)
    assert len(next(iter(dm.val_dataloader()))) == 5
    with initialize(version_base="1.2", config_path="../../configs/datamodule"):
        cfg = compose("epidemic", overrides=[f"data_dir={tmpdir}", "M=SIR"])
    with pytest.raises(Exception, match="not implemented"):
        instantiate(cfg)


@pytest.mark.parametrize("seed", range(3))
def test_pgmpy_template_matches_prm(seed):
    pytest.importorskip("pgmpy")
    K = 3
    prm = sample_two_tprm(K, seed=seed, **DENSE)
    dbn = prm.to_pgmpy_template(p_init_infection=0.25)
    dbn.initialize_initial_state()
    assert dbn.check_model()

    names = prm.attribute_names
    edges = {(u.node, u.time_slice, v.node, v.time_slice) for u, v in dbn.edges()}
    expected = {(names[a], 0, names[b], 1) for b, a in zip(*prm.G[SELF].nonzero())}
    expected |= {
        (names[a], s, names[b], s)
        for b, a in zip(*prm.G[INTRA].nonzero())
        for s in (0, 1)
    }
    expected |= {("Inf", 0, "Inf", 1)}  # persistence fixed by M, not an edge of G
    assert edges == expected

    # every TabularCPD column equals the CPD of an individual without contacts
    rng = np.random.default_rng(0)
    no_contacts = np.zeros((1, 1), dtype=np.int64)
    index = {name: k for k, name in enumerate(names)}
    for _ in range(100):
        s_t, s_next = rng.integers(0, 2, size=(2, 1, K + 1))
        probs = prm.transition_probs(
            s_t[:, :K], s_t[:, K], s_next[:, :K], s_next[:, K], no_contacts
        )[0]
        for b in range(K + 1):
            cpd = dbn.get_cpds((names[b], 1))
            state = {
                v: int((s_t if v[1] == 0 else s_next)[0, index[v[0]]])
                for v in cpd.variables[1:]
            }
            reduced = cpd.to_factor().reduce(list(state.items()), inplace=False)
            assert reduced.values[1] == pytest.approx(float(probs[b]), abs=1e-9)
