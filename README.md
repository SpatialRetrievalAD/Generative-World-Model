
<div align="center">

# Spatial Retrieval Augmented Autonomous Driving
## Task: Generative World Model 

[![arXiv](https://img.shields.io/badge/arXiv-Paper-<COLOR>.svg)](https://arxiv.org/abs/2512.06865/)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://spatialretrievalad.github.io/)


</div>

## 📖 Introduction

This repository contains the implementation of the **Generative World Model** task from our paper: **"Spatial Retrieval Augmented Autonomous Driving"**.

We introduce a novel **Spatial Retrieval Paradigm** that retrieves offline geographic images (Satellite/Streetview) based on GPS coordinates to enhance autonomous driving tasks. For Detection, we design a plug-and-play **Spatial Retrieval Adapter** and a **Reliability Estimation Gate** to robustly fuse this external knowledge into model representations, followed retrieval injection mode of [Bench2Drive-R](https://arxiv.org/abs/2412.09647).

We provides the implementation based on **MagicDriveDiT** , finetuned on official checkpoint.

## 🚀 News
- **[2025-12-09]** Code and checkpoints for **Generative World Model** (Unimlvg & MagicdriveDiT) are released!

## 📊 Main Results

### MagicDriveDiT

| Method            | Modality | FVD | FID |   Config   | Download  |
| :---------------- | :------: | :------: | :------: |:--------: | :-------: |
| MagicDriveDiT           |    C     |      84.43      |      18.38     | - | - |
| **MagicDriveDiT + Geo** | C + Geo  |    **81.52**     |     **18.10**    | [config](configs/magicdrive/train/ggearth.py)   | [model](https://pan.baidu.com/s/19kbf-UWCqDUeos2m-fqPqg?pwd=sdfg) |

> *C: Camera, Geo: Geographic Images.*


## 🧩 Code Overview

- The adapter is added at lines **592–615** in `magicdrivedit/models/magicdrive/magicdrive_stdit3.py`, added on control blocks.
- No other features are modified.
- All experimental configurations are located in `configs/magicdrive/train/ggearth.py` and `configs/magicdrive/test/original_test.py`.

## 📦 Installation

### Please follow the official installation instructions to configure the environment:

- See **MagicDriveDiT**: [Installation](https://github.com/flymin/MagicDrive-V2)


## 📂 Data Preparation

### Step 1: Prepare Base Dataset (Following MagicDriveDiT Workflow)

Please refer to the official dataset configuration instructions to modify the dataset settings.

### Step 2: Generate Geographic Data (nuScenes-Geography-Data)


Configure geographic data tools following the readme in: [SpatialRetrievalAD-Dataset-Devkit](https://github.com/SpatialRetrievalAD/SpatialRetrievalAD-Dataset-Devkit) project, prepare both the nuScenes-Geography dataset and its devkit

After install geographic data tools, configure paths and img settings such as resolution (align with nuscenes input size) in `geoext_gen.py` and run it for streetsat data cache.

Optionally, Download from [Geo_pkl](https://pan.baidu.com/s/19kbf-UWCqDUeos2m-fqPqg?pwd=sdfg) for geo pkl.

Finally, define the paths of pkls and datasets in the config files, and prepare the required official checkpoints.

## 🚄 Training & Evaluation

Train with 8 GPUs 
```
scripts/geo_train.sh
```


Eval with 8 GPUs
```
scripts/8cardtest.sh
```


## 🖊️ Citation
```
@misc{spad,
      title={Spatial Retrieval Augmented Autonomous Driving}, 
      author={Xiaosong Jia and Chenhe Zhang and Yule Jiang and Songbur Wong and Zhiyuan Zhang and Chen Chen and Shaofeng Zhang and Xuanhe Zhou and Xue Yang and Junchi Yan and Yu-Gang Jiang},
      year={2025},
      eprint={2512.06865},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2512.06865}, 
}
```

## 🙏 Acknowledgements

Thanks for the opensource efforts of [MagicDriveDiT](https://github.com/flymin/MagicDrive-V2). 
