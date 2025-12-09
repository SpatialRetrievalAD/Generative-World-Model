cd xxx/ggearth/OpenDWM

source xxx/miniconda3/bin/activate ggearth

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

export PYTHONPATH=xxx/OpenDWM/src:\
xxx/OpenDWM/externals/waymo-open-dataset/src:\
xxx/OpenDWM/externals/TATS/tats/fvd \


torchrun --nproc_per_node=8 src/dwm/evaluate.py \
  -c xxx/OpenDWM/configs/ggearth/geo_test.json \
  -o output/geo_test

