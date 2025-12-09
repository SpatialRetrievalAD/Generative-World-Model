# prewarm_cache_minimal.py  —— 缓存 PNG
import os
from tqdm import tqdm
from torch.utils.data import DataLoader
from fsspec.implementations.dirfs import DirFileSystem
from fsspec.implementations.local import LocalFileSystem

from dwm.datasets.nuscenes import MotionDataset

NUSC_ROOT  = "xxx/dataset/nuscenes"
CACHE_ROOT = "xxx/dataset/nus_cache"
os.makedirs(CACHE_ROOT, exist_ok=True)

fs = DirFileSystem(path=NUSC_ROOT, fs=LocalFileSystem())

def make_train_ds():
    return MotionDataset(
        fs=fs,
        dataset_name="interp_12Hz_trainval",
        split="train",
        sequence_length=19,
        fps_stride_tuples=[(10, 1)],
        sensor_channels=[
            "LIDAR_TOP",
            "CAM_FRONT_LEFT","CAM_FRONT","CAM_FRONT_RIGHT",
            "CAM_BACK_RIGHT","CAM_BACK","CAM_BACK_LEFT",
        ],
        keyframe_only=True,
        enable_camera_transforms=False,
        enable_ego_transforms=False,
        enable_sample_data=False,
        cache_root=CACHE_ROOT,
        _3dbox_image_settings={},   # 开 3dbox 渲染 → 命中/生成 PNG
        hdmap_image_settings={},    # 开 HD map 渲染 → 命中/生成 PNG
        image_segmentation_settings=None,
        foreground_region_image_settings=None,
        _3dbox_bev_settings=None,
        hdmap_bev_settings=None,
        image_description_settings=None,
        stub_key_data_dict=None,
    )

def make_val_ds():
    return MotionDataset(
        fs=fs,
        dataset_name="interp_12Hz_trainval",
        split="val",
        sequence_length=35,
        fps_stride_tuples=[(10, 20)],
        sensor_channels=[
            "LIDAR_TOP",
            "CAM_FRONT_LEFT","CAM_FRONT","CAM_FRONT_RIGHT",
            "CAM_BACK_RIGHT","CAM_BACK","CAM_BACK_LEFT",
        ],
        keyframe_only=True,
        enable_synchronization_check=False, 
        enable_camera_transforms=False,
        enable_ego_transforms=False,
        enable_sample_data=False,
        cache_root=CACHE_ROOT,
        _3dbox_image_settings={},
        hdmap_image_settings={},
        image_segmentation_settings=None,
        foreground_region_image_settings=None,
        _3dbox_bev_settings=None,
        hdmap_bev_settings=None,
        image_description_settings=None,
        stub_key_data_dict=None,
    )


def collate_cache_only(_batch):
    return None

def warm(ds, num_workers=32, desc="prewarm", batch_size=8):
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        prefetch_factor=3,
        persistent_workers=True,
        pin_memory=False,
        collate_fn=collate_cache_only,
    )
    for _ in tqdm(loader, total=len(loader), desc=desc, dynamic_ncols=True):
        pass

if __name__ == "__main__":
    train_ds = make_train_ds()
    val_ds   = make_val_ds()

    print(f"Train items: {len(train_ds)}")
    print(f"Val items:   {len(val_ds)}")

    print("Prewarm train cache...")
    warm(train_ds, num_workers=42, desc="train cache", batch_size=4)

    print("Prewarm val cache...")
    warm(val_ds,   num_workers=32, desc="val cache",   batch_size=2)

    print("Done. Cached PNGs at:", CACHE_ROOT)
