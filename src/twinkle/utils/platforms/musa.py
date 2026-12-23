# Copyright (c) ModelScope Contributors. All rights reserved.
from .gpu import GPU


class MUSA(GPU):
    """Moore Threads GPU using the CUDA compatibility layer and MUSA-aware Ray."""

    ray_resource_name = 'GPU'

    @staticmethod
    def visible_device_env() -> str:
        return 'MUSA_VISIBLE_DEVICES'

    @classmethod
    def set_extra_envs(cls, env_vars: dict[str, str]) -> None:
        # CUDA compatibility APIs must see the same devices in the same order as MUSA.
        env_vars['CUDA_VISIBLE_DEVICES'] = env_vars[cls.visible_device_env()]
