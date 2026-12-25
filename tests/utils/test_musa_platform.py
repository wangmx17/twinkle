# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import pytest

from twinkle import DeviceGroup, Platform
from twinkle.infra._ray.resource_manager import ResourceManager
from twinkle.utils.platforms import GPU


def test_musa_public_export():
    from twinkle.utils import MUSA

    assert MUSA is Platform.get_platform('MUSA')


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


@pytest.mark.parametrize('mask', ['1', '3,1'])
def test_musa_worker_overrides_inherited_cuda_mask(mask):
    env = {'MUSA_VISIBLE_DEVICES': mask, 'CUDA_VISIBLE_DEVICES': '0,1,2,3'}
    Platform.get_platform('MUSA').set_extra_envs(env)
    assert env == {'MUSA_VISIBLE_DEVICES': mask, 'CUDA_VISIBLE_DEVICES': mask}
    cuda = {'CUDA_VISIBLE_DEVICES': '0'}
    GPU.set_extra_envs(cuda)
    assert cuda == {'CUDA_VISIBLE_DEVICES': '0'}


@pytest.fixture
def placement_probe(monkeypatch):
    import ray

    class Remote:

        def __init__(self, func):
            self.func = func

        def options(self, **kwargs):
            if self.func.__name__ == 'get_visible_devices':
                assert kwargs['num_gpus'] == 4
            return self

        def remote(self):
            if self.func.__name__ != 'get_visible_devices':
                return 0
            if self.fail_submission:
                raise RuntimeError('probe submission failed')
            return self.func()

    def reserve(bundles):
        assert bundles[0]['GPU'] == 4
        return pg

    pg = SimpleNamespace(ready=lambda: True)
    removed = []
    monkeypatch.setattr(ray, 'remote', Remote)
    monkeypatch.setattr(ray, 'get', lambda value: value)
    monkeypatch.setattr(ray, 'nodes', lambda: [{'NodeID': 'A', 'Alive': True, 'Resources': {'GPU': 4, 'CPU': 64}}])
    monkeypatch.setattr(ray.util, 'placement_group', reserve)
    monkeypatch.setattr(ray.util, 'remove_placement_group', removed.append)
    monkeypatch.setattr(ResourceManager, '_publish_addresses', lambda self: None)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2,3')

    def allocate(mask, assigned, *, fail_submission=False):
        Remote.fail_submission = fail_submission
        if mask is None:
            monkeypatch.delenv('MUSA_VISIBLE_DEVICES', raising=False)
        else:
            monkeypatch.setenv('MUSA_VISIBLE_DEVICES', mask)
        context = SimpleNamespace(gcs_address='test-gcs', get_accelerator_ids=lambda: {'GPU': assigned})
        monkeypatch.setattr(ray, 'get_runtime_context', lambda: context)
        return ResourceManager(nproc_per_node=None, ncpu_proc_per_node=2, groups=[
            DeviceGroup(name='trainer', ranks=2, device_type='MUSA'),
            DeviceGroup(name='sampler', ranks=2, device_type='MUSA', gpus_per_worker=2),
        ])

    return allocate, pg, removed


@pytest.mark.parametrize('mask,assigned', [
    ('7,1,5,3', ['1', '3', '5', '7']),
    ('7,1,5,3', []),
    ('', ['7', '1', '5', '3']),
    (None, ['7', '1', '5', '3']),
])
def test_musa_placement_preserves_ray_order(placement_probe, mask, assigned):
    allocate, _, removed = placement_probe
    manager = allocate(mask, assigned)
    assert [p['gpu_rank'] for p in manager.get_group('trainer')] == [[7], [1]]
    assert [p['gpu_rank'] for p in manager.get_group('sampler')] == [[5, 3]]
    assert not removed


@pytest.mark.parametrize('mask,assigned', [
    ('', []), (None, []), ('1,3', []), ('0,1,2,3,4', []), ('0,1,01,3', []),
    ('-1,2,3,4', []), ('1,2,,4', []), ('1,2,x,4', []), ('', ['1', '1', '2', '3']),
    ('0,1,2,3', ['3', '1', '7', '5']), ('0,1,2,3', ['0', '1', '2', '3', '3']),
])
def test_musa_rejects_invalid_placement_and_releases_reservation(placement_probe, mask, assigned):
    allocate, pg, removed = placement_probe
    with pytest.raises(ValueError, match='MUSA'):
        allocate(mask, assigned)
    assert removed == [pg]


def test_musa_releases_reservation_when_probe_submission_fails(placement_probe):
    allocate, pg, removed = placement_probe
    with pytest.raises(RuntimeError, match='probe submission failed'):
        allocate(None, [], fail_submission=True)
    assert removed == [pg]


@pytest.mark.parametrize('devices', [[], ['1', '01'], ['-1', '2'], ['3', 'x']])
def test_musa_rejects_invalid_external_ids_before_changing_group(monkeypatch, devices):
    import ray

    monkeypatch.setattr(ray, 'get_runtime_context', lambda: SimpleNamespace(gcs_address='test-gcs'))
    monkeypatch.setattr(ResourceManager, '_publish_addresses', lambda self: None)
    group = DeviceGroup(name='trainer', ranks=2, device_type='musa')
    with pytest.raises(ValueError, match='MUSA'):
        ResourceManager.from_allocation(group, object(), devices)
    assert group.ranks == 2
