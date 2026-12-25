# 在摩尔线程 MUSA 上使用 Ray 分卡

本指南用单机示例检查每个 Twinkle Worker 实际能看到和使用的卡。Twinkle 通过 `mthreads-gmi` 检测 MUSA。创建 `DeviceGroup` 时请指定 `device_type='MUSA'`，显式填写 `GPU` 或 `CUDA` 会选择原有的 GPU 平台。

## 准备环境

请使用已装好 Twinkle 运行依赖、`torch_musa`、`torchada` 和适配 MUSA 的 Ray 的环境。Ray 需要以 `GPU` 名义调度 MUSA 卡，并支持 `MUSA_VISIBLE_DEVICES`。测试所用的 Ray 由 `MTGPUAcceleratorManager` 管理这些资源。

单机验证使用了 4 张 S5000、Python 3.12、torch 和 torch_musa 2.9.0.post1、torchada 0.1.112、Ray 2.54.0+musa 和 NumPy 1.26.1。后两项低于项目声明的 `ray>=2.55` 和 `numpy>=2.0.0,<2.3.0`。这里直接加载源码，保留镜像已有的包。该结果仅适用于这套测试环境。

在包含 MUSA 支持的仓库根目录运行以下命令。示例会启动本地 Ray 实例，请先确认所选卡空闲。

```bash
mthreads-gmi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ADDRESS=local
unset RAY_EXPERIMENTAL_NOSET_MUSA_VISIBLE_DEVICES
```

## 检查 Worker 分卡

将下面的代码保存为 `check_musa.py`。可选参数指定每个 Worker 使用的卡数，默认值为 1。每个 Worker 都会核对两种可见设备变量，并在每张可见卡上创建张量。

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

按环境中的可用卡号选择一种运行方式。

```bash
# 单卡
MUSA_VISIBLE_DEVICES=1 python check_musa.py
# 两个 Worker，各用一张卡
MUSA_VISIBLE_DEVICES=1,3 python check_musa.py
# 一个 Worker 使用两张卡
MUSA_VISIBLE_DEVICES=1,3 python check_musa.py 2
```

卡号顺序由 Ray 分配结果决定。如果探针返回 `3,1`，两个 Worker 会分别拿到 `3` 和 `1`，进程内各自只看到 `musa:0`。单个 Worker 使用两张卡时，掩码为 `3,1`，进程内的设备为 `musa:0` 和 `musa:1`。

## 排查问题

- 探针向 Ray 申请 GPU 后读取 `MUSA_VISIBLE_DEVICES`。变量缺失或为空时，Twinkle 使用探针的 `get_accelerator_ids()['GPU']`。两者都缺失、卡数不对、卡号重复或非法、两份非空列表的卡号集合不一致时，Twinkle 会报错并释放本次创建的放置组。请检查 Ray 版本和作业的可见卡配置。
- Twinkle 将分配的卡号同步到 Worker 的 `CUDA_VISIBLE_DEVICES`，并在 Worker 上设置 `RAY_EXPERIMENTAL_NOSET_MUSA_VISIBLE_DEVICES=1`，防止 Ray 清空掩码。请勿在驱动进程全局开启该变量，否则会干扰探针分卡。
- 在上述环境中，默认 PyTorch 进程组通过 torchada 使用 MCCL，四卡求和验证通过。独立的 `twinkle.comm.create_communicator()` 仍会因 NCCL 实现要求 CUDA 设备而拒绝 `musa:0`。本示例仅验证单机分卡和设备访问。
