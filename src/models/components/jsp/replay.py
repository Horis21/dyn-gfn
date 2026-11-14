"""Replay buffer of graph transitions (port of
``dag_gflownet/utils/replay_buffer.py``)."""

import torch


class ReplayBuffer:
    """Ring buffer of transitions ``G -> G'`` that add one edge (stop transitions are
    not stored, as in the reference).

    JAX: only the two graphs and the action are stored. The reference also stores the
    masks, ``num_edges`` and (unused) scores; here masks and edge counts are recomputed
    from the graphs with the shared environment, and parameters are resampled at every
    loss evaluation in both versions.
    """

    def __init__(self, capacity: int, state_shape):
        self.capacity = int(capacity)
        self.states = torch.zeros(self.capacity, *state_shape, dtype=torch.bool)
        self.next_states = torch.zeros(self.capacity, *state_shape, dtype=torch.bool)
        self.actions = torch.zeros(self.capacity, dtype=torch.long)
        self._index, self._is_full = 0, False

    def __len__(self):
        return self.capacity if self._is_full else self._index

    def add(self, states, actions, next_states):
        n = states.shape[0]
        if n == 0:
            return
        idx = (self._index + torch.arange(n)) % self.capacity
        self.states[idx] = states.detach().cpu() > 0.5
        self.next_states[idx] = next_states.detach().cpu() > 0.5
        self.actions[idx] = actions.detach().cpu()
        self._is_full |= self._index + n >= self.capacity
        self._index = (self._index + n) % self.capacity

    def sample(self, batch_size: int, device):
        """``(states, actions, next_states)`` of ``min(batch_size, len)`` transitions
        drawn without replacement."""
        idx = torch.randperm(len(self))[:batch_size]
        return (
            self.states[idx].float().to(device),
            self.actions[idx].to(device),
            self.next_states[idx].float().to(device),
        )
