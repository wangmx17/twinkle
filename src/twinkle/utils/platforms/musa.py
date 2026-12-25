# Copyright (c) ModelScope Contributors. All rights reserved.
from .gpu import GPU


class MUSA(GPU):
    """Moore Threads GPU using the CUDA compatibility layer and MUSA-aware Ray."""

    ray_resource_name = 'GPU'

    @staticmethod
    def visible_device_env() -> str:
        return 'MUSA_VISIBLE_DEVICES'

    @staticmethod
    def validate_device_ids(devices: list[str], count: int | None = None) -> list[int]:
        """Keep the assignment order and reject invalid or aliased device ordinals."""
        tokens = [str(device).strip() for device in devices]
        if count is not None and len(tokens) != count:
            raise ValueError(f'Expected {count} MUSA device IDs, got {devices!r}')
        if not tokens or not all(t.isascii() and t.isdecimal() for t in tokens):
            raise ValueError(f'Expected non-negative MUSA device IDs, got {devices!r}')
        ids = [int(token) for token in tokens]
        if len(set(ids)) != len(ids):
            raise ValueError(f'Duplicate MUSA device IDs in {devices!r}')
        return ids

    @classmethod
    def resolve_device_ids(cls, mask: str | None, assigned: list[str], count: int) -> list[int]:
        """The native mask defines local order. Ray may report the same set in a different order."""
        if not mask:
            return cls.validate_device_ids(assigned, count)
        ids = cls.validate_device_ids(mask.split(','), count)
        if assigned and set(ids) != set(cls.validate_device_ids(assigned, count)):
            raise ValueError(f'MUSA_VISIBLE_DEVICES={mask!r} conflicts with Ray GPU IDs {assigned!r}')
        return ids

    @classmethod
    def set_extra_envs(cls, env_vars: dict[str, str]) -> None:
        # CUDA compatibility APIs must see the same devices in the same order as MUSA.
        env_vars['CUDA_VISIBLE_DEVICES'] = env_vars[cls.visible_device_env()]
