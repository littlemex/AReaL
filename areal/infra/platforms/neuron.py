# SPDX-License-Identifier: Apache-2.0

import gc
import importlib.util

import torch

from .platform import Platform


def is_neuron_available() -> bool:
    """True when the TorchNeuron backend (``torch_neuronx``) is installed and has a device."""
    if importlib.util.find_spec("torch_neuronx") is None:
        return False
    import torch_neuronx  # noqa: F401  registers the "neuron" device

    module = getattr(torch, "neuron", None)
    return module is not None and module.device_count() > 0


class NeuronPlatform(Platform):
    """AWS Trainium through the TorchNeuron backend (torch device ``neuron``)."""

    device_name: str = "AWS Neuron"
    device_type: str = "neuron"
    dispatch_key: str = "PrivateUse1"
    ray_device_key: str = "neuron_cores"
    device_control_env_var: str = "NEURON_RT_VISIBLE_CORES"
    ray_experimental_noset: str = ""
    communication_backend: str = "neuron"

    def clear_memory(self) -> None:
        self.synchronize()
        gc.collect()
        empty_cache = getattr(torch.neuron, "empty_cache", None)
        if empty_cache is not None:
            empty_cache()

    @classmethod
    def clear_cublas_workspaces(cls) -> None:
        pass

    @classmethod
    def set_allocator_settings(cls) -> None:
        pass

    @classmethod
    def get_custom_env_vars(cls) -> dict:
        return {}

    @classmethod
    def update_env_vars_for_visible_devices(
        cls, env_vars: dict, gpu_ranks: list
    ) -> None:
        env_vars[cls.device_control_env_var] = ",".join(map(str, gpu_ranks))

    @classmethod
    def synchronize(cls) -> None:
        torch.accelerator.synchronize()
