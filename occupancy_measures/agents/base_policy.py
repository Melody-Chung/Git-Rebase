"""Apply a Rebase decision to ORPO policies and rollout workers."""

from torch import nn


def set_om_coefficient(algorithm, base_id: str, value: float) -> None:
    algorithm.get_policy(base_id).occupancy_measure_divergence_coeff = float(value)


def replace_base_from_current(algorithm, base_id: str, current_id: str) -> None:
    """Copy the policy, reset the base discriminator and optimizers, and sync workers."""
    base = algorithm.get_policy(base_id)
    current = algorithm.get_policy(current_id)
    base_weights = base.get_weights()
    for key, value in current.get_weights().items():
        if not key.startswith("discriminator_net"):
            base_weights[key] = value
    base.set_weights(base_weights)
    for module in base.model.discriminator_net.modules():
        if isinstance(module, nn.Linear):
            module.reset_parameters()
    for optimizer in getattr(base, "_optimizers", []):
        optimizer.state.clear()
    algorithm.workers.sync_weights(policies=[base_id])
