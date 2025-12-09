export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # for GPU

cd xxx/MDDIT/MagicDrive-V2

source xxx/miniconda3/bin/activate mddit

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

torchrun --standalone --nproc_per_node 8 scripts/test_magicdrive.py \
    xxx/MDDIT/MagicDrive-V2/configs/magicdrive/test/original_test.py \
    --cfg-options model.from_pretrained='xxx/MDDIT/MagicDrive-V2/outputs/MagicDriveSTDiT3-XL-2_ggearth_20251129-1950/epoch3-global_step1560' tag='open2'
