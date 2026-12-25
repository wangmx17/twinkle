# Ray worker placement on Moore Threads MUSA

This single-node example checks which cards each Twinkle worker can see and use. Twinkle detects MUSA through `mthreads-gmi`. Set `device_type='MUSA'` in the `DeviceGroup`. Explicit `GPU` and `CUDA` names select the existing GPU platform.

## Prepare the environment

Start with the Twinkle runtime dependencies, `torch_musa`, `torchada` and a MUSA-aware build of Ray. Ray must schedule MUSA cards as `GPU` resources and support `MUSA_VISIBLE_DEVICES`. The tested build uses `MTGPUAcceleratorManager`.

The single-node check used four S5000 cards, Python 3.12, torch and torch_musa 2.9.0.post1, torchada 0.1.112, Ray 2.54.0+musa and NumPy 1.26.1. The last two versions are below the declared requirements of `ray>=2.55` and `numpy>=2.0.0,<2.3.0`. The example loads Twinkle from source and preserves the installed packages. These results apply only to the tested stack.

Run the following commands from the root of a checkout with MUSA support. The example starts a local Ray instance. Check that the selected cards are free first.

```bash
mthreads-gmi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ADDRESS=local
unset RAY_EXPERIMENTAL_NOSET_MUSA_VISIBLE_DEVICES
```

## Check worker placement

Save the following code as `check_musa.py`. The optional argument sets the number of cards per worker and defaults to 1. Each worker checks both visibility variables and creates a tensor on each visible card.

```python
import os
import sys

from twinkle import DeviceGroup, Platform, initialize, remote_class, remote_function, shutdown
from twinkle.utils import MUSA


@remote_class()
class Worker:

    @remote_function(dispatch='all', collect='none', sync=True)
    def check(self):
        import torchada  # Enable CUDA compatibility inside the worker.
        import torch

        mask = os.environ['MUSA_VISIBLE_DEVICES']
        assert mask == os.environ['CUDA_VISIBLE_DEVICES']
        count = torch.musa.device_count()
        assert count == len(mask.split(','))
        for i in range(count):
            x = torch.ones(1, device=Platform.get_local_device(i))
            assert x.device.type == 'musa' and x.item() == 1
        return mask


if __name__ == '__main__':
    assert Platform.get_platform() is MUSA
    ids = os.environ['MUSA_VISIBLE_DEVICES'].split(',')
    width = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    assert width > 0 and len(ids) % width == 0
    group = DeviceGroup(name='trainer', ranks=len(ids), device_type='MUSA', gpus_per_worker=width)
    try:
        initialize(mode='ray', groups=[group], lazy_collect=False)
        masks = Worker(remote_group='trainer').check()
        if isinstance(masks, str):
            masks = [masks]
        print('Worker masks', masks)
        assert all(len(mask.split(',')) == width for mask in masks)
        assert sorted(d for mask in masks for d in mask.split(',')) == sorted(ids)
    finally:
        shutdown()
```

Choose a command and adjust the IDs to match the available cards.

```bash
# One card
MUSA_VISIBLE_DEVICES=1 python check_musa.py
# Two workers with one card each
MUSA_VISIBLE_DEVICES=1,3 python check_musa.py
# One worker with two cards
MUSA_VISIBLE_DEVICES=1,3 python check_musa.py 2
```

Ray determines the assignment order. If the probe returns `3,1`, two workers receive `3` and `1` respectively. Each sees only `musa:0` locally. A single worker using both cards receives `3,1` and sees `musa:0` and `musa:1` locally.

## Troubleshooting

- The placement probe requests GPUs from Ray and reads `MUSA_VISIBLE_DEVICES`. If the mask is missing or empty, Twinkle uses the probe's `get_accelerator_ids()['GPU']`. Twinkle raises an error and releases its placement groups if both sources are empty, the count is wrong, IDs are duplicated or invalid, or the two nonempty sets disagree. Check the Ray build and the job's visible devices.
- Twinkle mirrors the assigned IDs into `CUDA_VISIBLE_DEVICES` and sets `RAY_EXPERIMENTAL_NOSET_MUSA_VISIBLE_DEVICES=1` on workers to prevent Ray from clearing the mask. Leave this flag unset on the driver so Ray can populate the probe's mask.
- On the tested stack, the default PyTorch process group used MCCL through torchada and completed a four-card all-reduce. The separate `twinkle.comm.create_communicator()` path still rejects `musa:0` because the NCCL implementation requires a CUDA device. This example checks single-node placement and device access only.
