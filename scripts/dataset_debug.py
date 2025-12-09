# scripts/debug_dataflow_gpu.py
# 单卡/单进程，最小数据流调试：只构建 dataset/dataloader，各取 1 个 batch。

import os
import sys
import debugpy
from datetime import timedelta

# ===== 0) mmcv 扩展“软绕过”补丁：避免在导入阶段就因为 _ext 崩溃 =====
def _install_mmcv_soft_patch():
    import types, mmcv  # noqa: F401

    def _raise_stub(name):
        def _stub(*args, **kwargs):
            raise RuntimeError(
                f"Hit CUDA op '{name}' from mmcv._ext during a dataflow-only debug run.\n"
                f"Either install a matching mmcv-full (e.g. torch==2.4.1+cu118), "
                f"or avoid this code path when only debugging dataloading."
            )
        return _stub

    mmcv_ext_mod = types.ModuleType("mmcv._ext")
    sys.modules["mmcv._ext"] = mmcv_ext_mod

    from mmcv.utils import ext_loader as _ext_loader
    def _fake_load_ext(name, funcs):
        ext = types.SimpleNamespace()
        for f in funcs:
            setattr(ext, f, _raise_stub(f"mmcv._ext.{name}.{f}"))
        return ext
    _ext_loader.load_ext = _fake_load_ext

_install_mmcv_soft_patch()

# ===== 1) 路径 / 分布式 =====
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import torch.distributed as dist
from mmengine.config import Config

# Hydra 兼容不同版本
try:
    from hydra import compose
except Exception:
    from hydra.experimental import compose  # type: ignore

try:
    from hydra import initialize_config_dir
except Exception:
    from hydra.experimental import initialize as initialize_config_dir  # type: ignore

from omegaconf import OmegaConf
from mmcv.parallel import DataContainer  # 仅用于 DataContainer collate

from magicdrivedit.registry import DATASETS, build_module
from magicdrivedit.datasets.dataloader import prepare_dataloader
from magicdrivedit.acceleration.parallel_states import (
    get_data_parallel_group, set_data_parallel_group
)

# ---- 硬编码你的 CFG 路径 ----
CFG_PATH = "/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/songbur/MDDIT/MagicDrive-V2/configs/magicdrive/train/ggearth.py"

def _init_dist_gpu_single():
    assert torch.cuda.is_available(), "No CUDA device found. Please use a GPU machine."
    if dist.is_available() and not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29511")
        dist.init_process_group(
            backend="nccl", rank=0, world_size=1, timeout=timedelta(minutes=10)
        )
        torch.cuda.set_device(0)
    # ⭐ 关键：把 WORLD 注册成 data-parallel 组，供 prepare_dataloader 使用
    set_data_parallel_group(dist.group.WORLD)

def _set_omegaconf_key_value(cfg, key, value):
    p, m = key.rsplit(".", 1)
    node = cfg
    for pk in p.split("."):
        node = getattr(node, pk)
    node[m] = value

def _merge_dataset_cfg(cfg, data_cfg_name, data_cfg_overrides, num_frames=None):
    """与训练脚本一致的合并逻辑，仅构建 dataset 的 train/val dict。"""
    overrides = [f'+dataset={data_cfg_name}']
    if num_frames is not None:
        overrides.append(f'+model.video_length={num_frames}')
    rest = []
    for (k, v) in data_cfg_overrides:
        if k.startswith("+"):
            overrides.append(f'{k}={v}')
        else:
            rest.append((k, v))

    with initialize_config_dir(version_base=None, config_dir=os.path.join(REPO_ROOT, "configs")):
        dataset_cfg = compose(config_name=None, overrides=overrides)

    for (k, v) in rest:
        _set_omegaconf_key_value(dataset_cfg, k, v)

    train = Config(OmegaConf.to_container(dataset_cfg.dataset.data.train, resolve=True))
    val   = Config(OmegaConf.to_container(dataset_cfg.dataset.data.val,   resolve=True))

    # 复用主 cfg 的 img_collate_param_train
    train.img_collate_param = cfg.img_collate_param_train
    train.img_collate_param.template = dataset_cfg.dataset.template
    val.img_collate_param = cfg.img_collate_param_train
    val.img_collate_param.template = dataset_cfg.dataset.template
    val.img_collate_param.is_train = False

    return train.to_dict(), val.to_dict()

def main():
    _init_dist_gpu_single()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    debugpy.listen(("0.0.0.0", 8675))
    print("[debugpy] listening on, waiting for VS Code to attach...")
    debugpy.wait_for_client()        
    print("attached")

    cfg = Config.fromfile(CFG_PATH)

    # —— 构建 dataset 配置（与训练脚本一致，但最小化）——
    if cfg.num_frames is None:
        datasets, val_datasets = [], []
        for idx, (res, data_cfg_name) in enumerate(cfg.data_cfg_names):
            overrides = cfg.get("dataset_cfg_overrides", [[]] * len(cfg.data_cfg_names))[idx]
            d, v = _merge_dataset_cfg(cfg, data_cfg_name, overrides)
            datasets.append((res, d))
            val_datasets.append((res, v))
        dataset_cfg     = {"type": "NuScenesMultiResDataset", "cfg": datasets}
        val_dataset_cfg = {"type": "NuScenesMultiResDataset", "cfg": val_datasets}
    else:
        dataset_cfg, val_dataset_cfg = _merge_dataset_cfg(
            cfg, cfg.data_cfg_name, cfg.get("dataset_cfg_overrides", []), cfg.num_frames
        )

    # —— 构建 dataset / dataloader —— #
    dataset     = build_module(dataset_cfg, DATASETS)
    val_dataset = build_module(val_dataset_cfg, DATASETS)

    # DataContainer 简单兼容：返回原 batch
    def _collate_dc(batch, *, collate_fn_map=None):
        return batch
    torch.utils.data._utils.collate.default_collate_fn_map.update({DataContainer: _collate_dc})

    common = dict(
        num_workers=0,
        pin_memory=True,            # GPU 上开 pin_memory=True
        prefetch_factor=None,
        process_group=get_data_parallel_group(),
        seed=cfg.get("seed", 1024),
    )

    train_loader, train_sampler = prepare_dataloader(
        dataset=dataset,
        batch_size=cfg.get("batch_size", 1),
        shuffle=True,
        drop_last=True,
        bucket_config=cfg.get("bucket_config", None),
        num_bucket_build_workers=1,
        **common,
    )

    val_loader, val_sampler = prepare_dataloader(
        dataset=val_dataset,
        batch_size=cfg.val.get("batch_size", 1),
        shuffle=False,
        drop_last=False,
        bucket_config=cfg.get("bucket_config", None),
        num_bucket_build_workers=1,
        **common,
    )

    train_sampler.set_epoch(0)
    val_sampler.set_epoch(0)

    # —— 各取一个 batch，打印关键形状，方便断点 —— #
    for batch in train_loader:
        print(len(train_loader),'!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! len loader')
        if isinstance(batch, dict) and "pixel_values" in batch:
            print(f"[train] pixel_values: {tuple(batch['pixel_values'].shape)}")
        else:
            print("[train] got batch keys:", list(batch.keys()) if isinstance(batch, dict) else type(batch))
        break

    for batch in val_loader:
        if isinstance(batch, dict) and "pixel_values" in batch:
            print(f"[val] pixel_values: {tuple(batch['pixel_values'].shape)}")
        else:
            print("[val] got batch keys:", list(batch.keys()) if isinstance(batch, dict) else type(batch))
        break

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print("OK: took one train/val batch.")

if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
