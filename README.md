# Generalizing Reuse Patterns for Efficient DNN on Microcontrollers

Jiesong Liu, Bin Ren, and Xipeng Shen. *Generalizing Reuse Patterns for Efficient DNN on Microcontrollers.* In Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS '25), March 30–April 3, 2025, Rotterdam, Netherlands.
Paper: https://doi.org/10.1145/3676641.3716257

## Overview

Computation reuse speeds up a convolution by clustering similar sub-vectors ("neuron vectors") of its im2col matrix with locality-sensitive hashing (LSH) and computing only with the cluster centroids. This repository implements **generalized reuse patterns**: a reuse pattern is defined by the reuse order (row and column reordering of the im2col matrix), the reuse direction (vertical or horizontal) and the reuse granularity (1-D vectors or 2-D blocks).

- **PC side** (`pc/`, PyTorch): `Conv2d_TREC`, a drop-in convolution layer that applies a reuse pattern; it is used to train and evaluate networks and to compute the redundancy ratio and the statistics of the analytic model.
- **MCU side** (`mcu/`, C/C++): reuse kernels for CMSIS-NN, an mbed application, and the network implementations used to measure latency on STM32F469NI (F4) and STM32F767ZI (F7).

## Repository structure

```
pc/
  conv_layer.py                 Conv2d_TREC (reuse patterns, LSH clustering, statistics)
  utils.py                      network construction and helpers
  setup.py, trec_op/            optional CUDA extension (conv_type -1 / 42)
  examples/
    minimal_layout_demo.py      runs every layout on random data (CPU)
    train_model.py, eval_model.py, models/, scripts/   CIFAR-10 training and evaluation
  imagenet64/                   ResNet and MCUNet on ImageNet 64x64
  int8/                         INT8 quantization
mcu/
  cmsis5_overlay/               reuse kernels (copied into CMSIS_5)
  patches/cmsis5-60b4f2e.patch  changes to CMSIS_5
  scripts/setup_cmsis5.sh       applies the patch and copies the kernels
  app/                          mbed application
  models/                       cifarnet/ zfnet/ squeezenet_complex_bypass/ resnet18/
tc2024/                         ResNet-34 and MCUNet code of the TC 2024 paper (see below)
```

## PC side

### Installation

```bash
pip install -r pc/requirements.txt      # PyTorch >= 1.12, torchvision, numpy
```

The experiments in the paper used PyTorch 2.2.0 on an NVIDIA RTX 4090. The default path of `Conv2d_TREC` is pure PyTorch. The optional CUDA kernels (`conv_type = -1` or `42` in `conv_layer.py`) are built with `cd pc && python setup.py install`.

Quick check on a CPU:

```bash
python pc/examples/minimal_layout_demo.py
```

```
 layout | output shape     |   max|err| |    rel.err |      r_t |    mean m2w2 | round-trip vs F.conv2d
     -1 | (4, 64, 10, 10)  |   4.53e-06 |  7.677e-07 |      nan |          nan | OK
      0 | (4, 64, 10, 10)  |      1.094 |     0.4821 |   0.4278 |        153.6 | OK
      1 | (4, 64, 10, 10)  |      1.589 |     0.6929 |   0.9007 |    2.425e+04 | OK
      2 | (4, 64, 10, 10)  |      1.267 |     0.5181 |   0.4702 |        210.5 | OK
     20 | (4, 64, 10, 10)  |      1.318 |     0.4649 |   0.4082 |        125.4 | OK
     22 | (4, 64, 10, 10)  |      1.156 |     0.4593 |   0.3962 |        127.7 | OK
      3 | (4, 64, 10, 10)  |      2.859 |      1.006 |   0.4582 |        82.92 | MISMATCH (max|err| = 3.02)
     32 | (4, 64, 10, 10)  |      3.502 |      1.001 |   0.2633 |        47.64 | MISMATCH (max|err| = 3.65)
      4 | (4, 64, 10, 10)  |       1.18 |     0.4544 |   0.3566 |        58.44 | OK
     42 | (4, 64, 10, 10)  |     0.9085 |     0.3884 |   0.2798 |        50.53 | OK
      8 | (4, 64, 10, 10)  |      1.525 |      0.537 |   0.4920 |          176 | OK
     84 | (4, 64, 10, 10)  |      1.085 |     0.4706 |   0.4145 |          153 | OK
    816 | (4, 64, 10, 10)  |      1.098 |     0.4821 |   0.4307 |        147.9 | OK
```

For each layout the demo reports the error against `F.conv2d` with the same weights, the redundancy ratio r_t = 1 − #centroids / #vectors, the analytic-model statistic (Σ m_i²)·‖W_k‖²_F, and whether the layout's reorder and restore steps are inverse to each other when clustering is replaced by the identity. Inputs are random, so the reuse error is large.

### `Conv2d_TREC`

```python
from conv_layer import Conv2d_TREC
conv = Conv2d_TREC(in_channels, out_channels, kernel_size, param_L, param_H, layer, layout,
                   tiling_factor=2, padding=0, stride=1)
```

- `param_L`: sub-vector length L; `param_H`: number of LSH hash bits H (at most 2^H clusters per sub-matrix); `layer`: layer index; `layout`: reuse pattern (table below).
- `conv_type` in `forward()`: `10` (default) runs reuse in PyTorch, `0` a plain convolution, `-1` / `42` the CUDA kernels.
- `use_trec` in `__init__`: `2` (default) fixed random hash vectors, `0` / `1` trainable hash vectors.
- In eval mode the layer accumulates the number of centroids and vectors in the module variables `sum_nonzero_counts` and `total_vectors` (r_t = 1 − sum_nonzero_counts / total_vectors) and the per-sub-matrix statistic (Σ m_i²)·‖W_k‖²_F in `m_square_product_w_square`.

### Layout IDs

X is the im2col matrix: one row per output position, C·K² columns in (C, K_h, K_w) order. The paper labels are the reuse orders C1/C2 of Fig. 11 and the reuse directions M1/M2 of Fig. 12 and Table 1.

| `layout` | Reorder applied to X before it is sliced into width-L sub-matrices | Paper label |
|---|---|---|
| -1 | none, no clustering | — |
| 0 | (C, K_h, K_w) column order, i.e. channel by channel | C1 (channel last), M1 |
| 2 | columns permuted to (K_h, K_w, C) | C2 (channel first), M1 |
| 8 / 84 / 816 | columns permuted to (C/N, K_h, K_w, N) with N = 8 / 4 / 16 | M1 |
| 20 / 22 | rows permuted (H and W of the output positions swapped); columns as 0 / 2 | M1 |
| 3 / 4 | pairs of rows interleaved, so that a sub-vector covers a 2 × L/2 block; columns as 0 / 2 (4 uses `tiling_factor`) | M1 |
| 32 / 42 | layout 20 combined with the tiling of 3 / 4 | M1 |
| -3 | pairs of rows interleaved element by element and split back into rows of length C·K² | M1 |
| -4 | as -3, followed by the (K_h, K_w, C) column permutation | M1 |
| 1 | X is not transposed: sub-vectors are length-L segments of the columns of X | M2 (horizontal reuse) |

### Training and evaluation (CIFAR-10)

```bash
cd pc/examples/scripts
LAYOUT=0,2 bash train_cifarnet_layout.sh
MODEL_PATH=../EXP/Cifarnet-<timestamp>/weights.pt LAYOUT=0,2 bash eval_cifarnet_layout.sh
```

`train_model.py` and `eval_model.py` take per-layer comma-separated lists: `--trec` (1 = use `Conv2d_TREC`), `--L`, `--H` and `--layout`. SqueezeNet with complex bypass also takes `--bp_trec`, `--bp_L`, `--bp_H` and `--bp_layout` for its bypass layers. Models: `CifarNet`, `ZfNet` (224×224 inputs), `SqueezeNet`, `Squeeze_complex_bypass`. CIFAR-10 is downloaded by torchvision; the scripts use the hyper-parameters of Sec. 5.1 of the paper (SGD, learning rate 0.001 divided by 10 every 15 epochs, batch size 10, weight decay 1e-4, momentum 0.95, 40 epochs). `eval_model.py` prints the test accuracy, r_t and the analytic-model statistics.

### ImageNet 64×64 and INT8

`pc/imagenet64/` trains on the downsampled ImageNet 64×64 of Chrabaszcz et al. (2017), stored as pickled batches (`train_data_batch_1` … `train_data_batch_10`, `val_data`) in `pc/imagenet64/data/SmallImageNet_64x64/`:

```bash
cd pc/imagenet64
python train_resnet.py          # ResNet (resnet34.py: ResNet-18/34 with per-layer dr / param_L / param_H)
python train_mcunet.py          # MCUNet from the mcunet model zoo (pip install of mit-han-lab/mcunet)
```

These scripts use the `conv_layer.py` in the same folder, a variant with trainable hash vectors and `layout = 0` by default.

`pc/int8/eval_model.py` applies PyTorch static INT8 quantization (fbgemm) to a CifarNet model saved with `torch.save(model, 'cifar.pt')` and reports its CIFAR-10 accuracy; `pc/int8/eval_fixed_point.py` takes the options of `pc/examples/eval_model.py` and evaluates a pickled model (`cifar10_m4.pkl`) on CIFAR-10.

## MCU side

Boards: DISCO_F469NI (STM32F469NI, Cortex-M4, "F4") and NUCLEO_F767ZI (STM32F767ZI, Cortex-M7, "F7"). Toolchain: mbed-cli 1.10.5, Mbed OS 6.14.0 (`mcu/app/mbed-os.lib`), GNU Arm Embedded Toolchain 10.3-2021.10.

1. **Prepare CMSIS_5** (commit 60b4f2e): apply the patch (kernel prototypes and per-call timing) and copy the reuse kernels.
   ```bash
   git clone https://github.com/ARM-software/CMSIS_5.git && git -C CMSIS_5 checkout 60b4f2e
   bash mcu/scripts/setup_cmsis5.sh CMSIS_5
   ```
2. **Create the mbed program**: `mbed new app --mbedlib`, copy `mcu/app/*` into it, then `mbed deploy`. `camera_with_nn.cpp` runs a network on a fixed input image and shows the prediction and run time on the board's LCD; per-layer timings are printed on the serial port.
3. **Configure a network** in `mcu/models/<net>/`:
   - `parameter.h`: layer shapes, LSH parameters (`LSH_L`, `LSH_H`, `LSH_2_to_H`, `MAX_NUM_OF_CENTROIDS`), reuse pattern (`LAYOUT_TYPE` ∈ {0, 1, 2, 3, 4, 20, 22}, same IDs as on the PC; `TILE_FACTOR`), and output switches (`PRINT`; `PROFILE` in `arm_convolve_HWC_q7_RGB_cluster.c` prints the time of each step of a reuse layer).
   - `nn.cpp`: the call of each layer. A layer uses reuse when it calls `arm_convolve_HWC_q7_RGB_cluster` (or `arm_convolve_HWC_q7_RGB_reuse`) with `LSH_wt, LSH_L, LSH_H` instead of a CMSIS-NN convolution such as `arm_convolve_HWC_q7_basic`.
   - `weights.h`: the quantized weights as C initializer macros (`CONV1_WT`, `CONV1_BIAS`, …, `MEAN_DATA`), in the format produced by `code_gen.py` of ARM ML-examples (`cmsisnn-cifar10`): 8-bit fixed point with power-of-two scaling and batch-norm folded into the convolutions.
4. **Build and flash**:
   ```bash
   mbed compile -t GCC_ARM -m DISCO_F469NI --source . --source <repo>/mcu/models/<net> \
     --source <CMSIS_5>/CMSIS/NN/Include --source <CMSIS_5>/CMSIS/NN/Source \
     --source <CMSIS_5>/CMSIS/Core/Include --source <CMSIS_5>/CMSIS/DSP/Include \
     --source <CMSIS_5>/CMSIS/DSP/Source --source <CMSIS_5>/CMSIS/DSP/PrivateInclude -j8 --flash --sterm
   ```
   For the F7 board (`-m NUCLEO_F767ZI`, no display), drop `BSP_DISCO_F469NI.lib` and `LCD_DISCO_F469NI.lib` and print the results of `camera_with_nn.cpp` with `printf` instead of the LCD.

## Reproducing the results

| Paper | Steps |
|---|---|
| Fig. 9, Fig. 10, Table 1: end-to-end and single-layer accuracy and latency (CifarNet, ZfNet, SqueezeNet) | Train and evaluate with per-layer `--trec/--L/--H/--layout` (`pc/examples/`); build the same configuration in `mcu/models/{cifarnet,zfnet,squeezenet_complex_bypass}` and run it on F4 and F7. |
| Fig. 11, Fig. 12, Fig. 13: reuse order, direction and patterns on CifarNet conv1 / conv2 | Same flow with `--trec 1,0` (conv1) or `--trec 0,1` (conv2) and the layouts of the table above (C1: 0, C2: 2, M2: 1); `LAYOUT_TYPE` in `mcu/models/cifarnet/parameter.h`. |
| Table 2: exploration time | Statistics from `eval_model.py`, training with `train_model.py`, latency on the board. |
| Table 3: latency breakdown | `#define PROFILE` in `arm_convolve_HWC_q7_RGB_cluster.c`. |
| Fig. 14: analytic model | r_t and (Σ m_i²)·‖W_k‖²_F printed by `eval_model.py` for each candidate pattern of CifarNet conv2. |
| Fig. 15: ResNet-18 on ImageNet 64×64 | `pc/imagenet64/train_resnet.py` with `resnet(BasicBlock, image_size=64, arch="resnet18")` and per-layer `dr`, `param_L`, `param_H` passed to `ResNet`; `mcu/models/resnet18`. |
| Fig. 16: INT8 quantization | `pc/int8/`. |

## Notes

- Layouts 20, 22, 32 and 42 assume a 10×10 output map (CifarNet conv2).
- The input resolution of an MCU network is set by `DATA_OUT_DIM` and `CONV1_IN_DIM` in its `parameter.h`.

## Code for the TC 2024 paper

Jiesong Liu, Feng Zhang, Jiawei Guan, Hsin-Hsuan Sung, Xiaoguang Guo, Saiqin Long, Xiaoyong Du, and Xipeng Shen. *Enabling Efficient Deep Learning on MCU With Transient Redundancy Elimination.* IEEE Transactions on Computers, 73(12):2649–2663, 2024. https://doi.org/10.1109/TC.2024.3449102 (artifact of the conference version: https://doi.org/10.5281/zenodo.7702231)

- **ResNet-34 on ImageNet 64×64** (Table III, Fig. 14): train with `pc/imagenet64/train_resnet.py`; MCU implementation in `tc2024/mcu_models/resnet34/`.
- **Comparison with MCUNet** (Sec. VIII.F): MCU implementations of MCUNet in `tc2024/mcu_models/MCUNet/` and `tc2024/mcu_models/mcunet-in04/`; training with `pc/imagenet64/train_mcunet.py`. The patches in `tc2024/mcunet_patches/` apply to mit-han-lab/mcunet (commit 9c164f8): `mcunet-layers-reuse.patch` lets selected MCUNet layers use `Conv2d_TREC`, and `mcunet-eval_torch.patch` evaluates pretrained MCUNet models at 64×64.
  ```bash
  git clone https://github.com/mit-han-lab/mcunet.git && cd mcunet && git checkout 9c164f8
  patch -p1 < <repo>/tc2024/mcunet_patches/mcunet-layers-reuse.patch
  patch -p1 < <repo>/tc2024/mcunet_patches/mcunet-eval_torch.patch
  pip install -e .
  ```

The MCU directories are built like the networks in `mcu/models/`.

## Citation

```bibtex
@inproceedings{liu2025generalizing,
  author    = {Liu, Jiesong and Ren, Bin and Shen, Xipeng},
  title     = {Generalizing Reuse Patterns for Efficient {DNN} on Microcontrollers},
  booktitle = {Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2},
  series    = {ASPLOS '25},
  year      = {2025},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  doi       = {10.1145/3676641.3716257},
  location  = {Rotterdam, Netherlands}
}

@article{liu2024trec,
  author  = {Liu, Jiesong and Zhang, Feng and Guan, Jiawei and Sung, Hsin-Hsuan and Guo, Xiaoguang and Long, Saiqin and Du, Xiaoyong and Shen, Xipeng},
  title   = {Enabling Efficient Deep Learning on {MCU} With Transient Redundancy Elimination},
  journal = {IEEE Transactions on Computers},
  volume  = {73},
  number  = {12},
  pages   = {2649--2663},
  year    = {2024},
  doi     = {10.1109/TC.2024.3449102}
}
```

## License

Apache License 2.0 (see [LICENSE](LICENSE)). See [NOTICE](NOTICE) for copyright and third-party notices.

## Acknowledgements

The MCU code builds on [CMSIS-NN](https://github.com/ARM-software/CMSIS_5) and the CIFAR-10 example of [ML-examples](https://github.com/ARM-software/ML-examples) by Arm, and the MCUNet experiments use [mcunet](https://github.com/mit-han-lab/mcunet) by MIT HAN Lab. The CIFAR-10 drivers follow the TREC artifact (https://doi.org/10.5281/zenodo.7702231).
