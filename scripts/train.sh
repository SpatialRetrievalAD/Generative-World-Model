export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # for GPU

cd /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/songbur/MDDIT/MagicDrive-V2

source /inspire/hdd/global_user/chenxinyan-240108120066/miniconda3/bin/activate mddit

torchrun --nproc-per-node=8 --standalone \
    scripts/train_magicdrive.py /inspire/hdd/project/wuliqifa/chenxinyan-240108120066/songbur/MDDIT/MagicDrive-V2/configs/magicdrive/train/ggearth.py --cfg-options num_workers=4 prefetch_factor=2