cd xxx/OpenDWM

source xxx/miniconda3/bin/activate ggearth

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

export PYTHONPATH=xxx/OpenDWM/src:\
xxx/OpenDWM/externals/waymo-open-dataset/src:\
xxx/OpenDWM/externals/TATS/tats/fvd \

export OMP_NUM_THREADS=1 
export TOKENIZERS_PARALLELISM=false

torchrun --nproc_per_node=8 src/dwm/train.py \
  -c xxx/OpenDWM/configs/ggearth/geo_train.json \
  -o output/geo
