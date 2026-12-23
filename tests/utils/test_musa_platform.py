# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import pytest

from twinkle import DeviceGroup, Platform
from twinkle.infra._ray.resource_manager import ResourceManager
from twinkle.utils.platforms import GPU


def test_musa_detection(monkeypatch):
    monkeypatch.setattr('shutil.which', lambda name: '/usr/bin/mthreads-gmi' if name == 'mthreads-gmi' else None)
    Platform.get_platform.cache_clear()
    try:
        platform = Platform.get_platform()
        assert platform.__name__ == 'MUSA'
        assert platform is Platform.get_platform('musa')
        assert 'MUSA' in Platform.get_platform_names()
        assert platform.ray_device_type() == 'GPU'
        assert Platform.get_platform('GPU') is Platform.get_platform('CUDA') is GPU
    finally:
        Platform.get_platform.cache_clear()


@pytest.mark.parametrize('mask', ['3', '3,1'])
def test_musa_worker_overrides_inherited_cuda_mask(mask):
    env = {'MUSA_VISIBLE_DEVICES': mask, 'CUDA_VISIBLE_DEVICES': '0,1,2,3'}
    Platform.get_platform('MUSA').set_extra_envs(env)
    assert env['MUSA_VISIBLE_DEVICES'] == env['CUDA_VISIBLE_DEVICES'] == mask
    assert env['RAY_EXPERIMENTAL_NOSET_MUSA_VISIBLE_DEVICES'] == '1'
    cuda = {'CUDA_VISIBLE_DEVICES': '0'}
    GPU.set_extra_envs(cuda)
    assert cuda == {'CUDA_VISIBLE_DEVICES': '0'}


def test_musa_placement_reads_native_mask_for_gpu_resource(monkeypatch):
    import ray

    class Remote:

        def __init__(self, func):
            self.func = func

        def options(self, **kwargs):
            if self.func.__name__ == 'get_visible_devices':
                assert kwargs['num_gpus'] == 4
            return self

        def remote(self):
            return self.func() if self.func.__name__ == 'get_visible_devices' else 0

    def reserve(bundles):
        assert bundles[0]['GPU'] == 4
        return SimpleNamespace(ready=lambda: True)

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2,3')
    monkeypatch.setenv('MUSA_VISIBLE_DEVICES', '7,1,5,3')
    monkeypatch.setattr(ray, 'remote', Remote)
    monkeypatch.setattr(ray, 'get', lambda value: value)
    monkeypatch.setattr(ray, 'get_runtime_context', lambda: SimpleNamespace(gcs_address='test-gcs'))
    monkeypatch.setattr(ray, 'nodes', lambda: [{'NodeID': 'A', 'Alive': True, 'Resources': {'GPU': 4, 'CPU': 64}}])
    monkeypatch.setattr(ray.util, 'placement_group', reserve)
    monkeypatch.setattr(ResourceManager, '_publish_addresses', lambda self: None)
    manager = ResourceManager(nproc_per_node=None, ncpu_proc_per_node=2, groups=[
        DeviceGroup(name='trainer', ranks=2, device_type='MUSA'),
        DeviceGroup(name='sampler', ranks=2, device_type='MUSA', gpus_per_worker=2),
    ])
    assert [p['gpu_rank'] for p in manager.get_group('trainer')] == [[7], [1]]
    assert [p['gpu_rank'] for p in manager.get_group('sampler')] == [[5, 3]]
