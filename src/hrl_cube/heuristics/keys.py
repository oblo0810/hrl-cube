"""Turning a state and a subgoal into a pattern-database key.

Everything a table does rests on one property: ``check_if_solved`` looks at
nothing but the pieces named by the mask, so the map

    state -> the state entries belonging to the pieces in S

is a *homomorphic abstraction*. Applying a move to two states that share a key
always yields two states that again share a key, which makes distance-to-subgoal
a well-defined function of the key alone -- and so a table indexed by it holds
exact distances rather than a bound.

Two encodings of that same key live here, and they must stay in step:

``abstract_keys``  one ``bytes`` per state. Hashable, exact, and the natural
                   thing to put in a python dict while a table is being built.
``fingerprints``   one ``int64`` per state. Lossy in principle, but checkable in
                   practice -- a table enumerates its whole key space, so the
                   absence of collisions can be verified rather than assumed.
                   Lets a table live in sorted tensors and be looked up on the
                   GPU without ever materialising a python object.

Nothing here is environment-specific: the one piece that is, deciding which
entries a subgoal covers, is ``Environment.visible_elements``.
"""

from __future__ import annotations

import torch

from hrl_cube.environments.environment import Environment

# Stand-in value for an entry outside the subgoal. It must fall outside the
# environment's own range, because a real value there would make "hidden"
# indistinguishable from that value in the key -- ``masked_state`` checks this.
HIDDEN = 99


def env_fingerprint(env: Environment) -> dict:
    """Identity a saved table has to match to be safe to reuse.

    ``move_names`` is in here because a table is distances *in a metric*: the
    same puzzle with half-turns added would make every stored value wrong while
    every shape still lined up.
    """
    return {
        "env": type(env).__name__,
        "state_dim": env.state_dim,
        "mask_dim": env.mask_dim,
        "moves": list(env.move_names),
    }


def masked_state(
    env: Environment, states: torch.Tensor, piece_masks: torch.Tensor
) -> torch.Tensor:
    """Blank out every state entry that does not belong to the subgoal.

    Args:
        env: Supplies ``visible_elements``, the only environment-specific part
            of the key.
        states: ``[N, state_dim]`` integer tensor of states.
        piece_masks: ``[mask_dim]`` (one subgoal for the whole batch) or
            ``[N, mask_dim]`` bool/int tensor selecting the subgoal pieces.

    Returns:
        ``[N, state_dim]`` integer tensor: the state's own values where the
        entry belongs to a selected piece, ``HIDDEN`` everywhere else.
    """
    if states.dim() != 2:
        raise ValueError(f"states must be [N, state_dim], got {tuple(states.shape)}")
    if HIDDEN < env.num_classes:
        raise ValueError(
            f"HIDDEN={HIDDEN} collides with {type(env).__name__}'s value range "
            f"(0..{env.num_classes - 1}); hidden entries would be indistinguishable "
            "from real ones"
        )

    visible = env.visible_elements(states, piece_masks)
    return torch.where(visible, states, HIDDEN)


def abstract_keys(
    env: Environment, states: torch.Tensor, piece_masks: torch.Tensor
) -> list[bytes]:
    """Hashable keys for a batch of states, one ``bytes`` of length ``state_dim``.

    ``bytes`` rather than a tuple of ints because a table holds millions of
    these and a 24-int tuple costs roughly four times as much memory as the
    equivalent byte string.

    Reading keys forces a host synchronisation, so build tables and evaluate
    lookups in large batches rather than per state. Where that sync is the
    bottleneck -- a search loop, or a table too large for a dict -- use
    ``fingerprints`` instead and keep the work on device.

    Returns:
        A list of ``N`` keys. Two states share a key exactly when their subgoal
        pieces sit in the same places in the same orientations.
    """
    packed = masked_state(env, states, piece_masks).to(torch.uint8).cpu().numpy()
    return [row.tobytes() for row in packed]


def make_multiplier(
    state_dim: int, seed: int, device: torch.device | None = None
) -> torch.Tensor:
    """Random ``int64`` weights for ``fingerprints``, one per state entry.

    Sized from ``state_dim``, so it cannot be a shared constant across
    environments. Keep the returned tensor with whatever it keyed: a table is
    unreadable without the exact multiplier that built it, and storing the seed
    alone is not enough, since torch makes no promise that a given seed yields
    the same stream across versions.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weights = torch.randint(
        -(2**62), 2**62, (state_dim,), dtype=torch.int64, generator=generator
    )
    return weights.to(device) if device is not None else weights


def fingerprints(
    env: Environment,
    states: torch.Tensor,
    piece_masks: torch.Tensor,
    multiplier: torch.Tensor,
) -> torch.Tensor:
    """``int64`` keys for a batch of states -- a random linear hash of the key.

    One fused tensor op, so unlike ``abstract_keys`` this never creates a python
    object and never leaves the device. The arithmetic wraps modulo 2**64, which
    torch does identically on CPU and CUDA, so a table built on one can be
    queried on the other. Roughly 43% of the values come out negative; sort and
    search them consistently signed.

    A hash can collide, but a table enumerates its entire key space, so collision
    freedom is *checkable*: assert that the distinct fingerprint count equals the
    entry count, and reseed ``multiplier`` if it ever fails. That turns a random
    hash into a verified perfect hash for that table.

    Returns:
        ``[N]`` int64 tensor.
    """
    if multiplier.shape != (states.shape[-1],):
        raise ValueError(
            f"multiplier must have shape {(states.shape[-1],)}, "
            f"got {tuple(multiplier.shape)}"
        )

    keyed = masked_state(env, states, piece_masks).to(torch.int64)
    return (keyed * multiplier.to(keyed.device)).sum(dim=-1)
