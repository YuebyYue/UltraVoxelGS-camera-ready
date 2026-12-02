<h1 align="center">UltraVoxelGS: Voxel-First Feed-Forward Gaussian Splatting<br>for 3D Ultrasound Reconstruction</h1>

<p align="center">
  <a href="https://openreview.net/forum?id=Jo1hZK6YQ8"><img src="https://img.shields.io/badge/Paper-OpenReview-8cbe3c?style=flat-square" alt="Paper on OpenReview"></a>
  <a href="https://arxiv.org/abs/2611.11951"><img src="https://img.shields.io/badge/arXiv-2611.11951-b31b1b?style=flat-square" alt="arXiv preprint"></a>
  <a href="https://yuebyyue.github.io/UltraVoxelGS/"><img src="https://img.shields.io/badge/Project-Page-8cbe3c?style=flat-square" alt="Project page"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Citation-BibTeX-3277b3?style=flat-square" alt="BibTeX citation"></a>
</p>

<p align="center">
  Department of Computer Science, Hong Kong Baptist University<br>
  Hong Kong SAR, China
</p>

<p align="center">
  <strong>Yue Wang &nbsp;&middot;&nbsp; Haoxin Chen &nbsp;&middot;&nbsp; Xiaoqing Guo</strong>
</p>

## Overview

We present UltraVoxelGS, a 3D ultrasound reconstruction method that achieves both fast reconstruction and physically faithful rendering for the first time, bringing live spatial feedback during 2D ultrasound scanning within reach. This is made possible by a feed-forward design that predicts a complete Gaussian scene representation from posed ultrasound images directly, entirely bypassing the per-scene optimization bottleneck that has confined prior methods to offline use. Realising such feed-forward prediction in this setting is non-trivial: unlike natural images, ultrasound slices share at most one-dimensional intersections and exhibit view-dependent appearance due to acoustic propagation and attenuation, violating the dense overlap and photometric consistency assumed by existing feed-forward Gaussian methods. Hence, to achieve fast reconstruction, we introduce a feed-forward voxel-to-Gaussian pass that decouples representation size from input count by lifting all posed slices into a fixed-size voxel support and predicting Gaussian parameters directly. For faithful rendering, we propose ultrasound-aware appearance rendering strategy factorize reflection from cumulative attenuation during training and exploit appearance continuity among spatially adjacent slices for efficient Render-time Appearance Adaptation. On both real-world and simulated datasets, UltraVoxelGS achieves best PSNR/SSIM compared with per-scene optimization baselines while reducing inference from 10-20 minutes to approximately 10 seconds—over 35× faster—and scales to sequences exceeding 1,000 frames.

## Quick Start

### Installation

Requires Linux, Python 3.10, and an NVIDIA GPU with a CUDA toolkit. The commands below use PyTorch 2.4.0 / CUDA 12.1.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-build.txt -r requirements.txt
python scripts/build_rasterizer.py
```

Set `CUDA_HOME` if the toolkit is not detected.

### Prepare your data

All datasets share the following format:

```text
/data/
├── normalization_max.json       # if provided
└── case_id/
    ├── images/
    ├── sparse/0/images_p.txt
    └── source_indices.json
```

Use physical slice poses in meters, stored as COLMAP world-to-camera transforms (local x: lateral, y: negative normal, z: depth). List the zero-based source frame indices in pose-file order in `source_indices.json`, excluding held-out targets.

Generate the voxel data:

```bash
DATASET=B
python prepare_data.py --dataset "$DATASET" --source /data/case_id \
  --source-indices /data/case_id/source_indices.json \
  --output /prepared/case_id --gpu 0
```

Use a new output directory with the same case name; keep supplied `normalization*.json` files in the input parent directory. Data and checkpoints are not bundled.

### Run reconstruction

With a checkpoint trained for the selected preset and geometry, run:

```bash
python run.py --dataset "$DATASET" --data-root /prepared/case_id \
  --checkpoint /weights/model.ckpt --raa-steps 50 --visible-only \
  --output /runs/reconstruction --gpu 0
```

Outputs include rendered images, targets, and PSNR / SSIM / LPIPS scores. Use `--raa-steps 0` for direct reconstruction without adaptation.
Use a new or empty output directory for each run.

## Training

```bash
python run.py --dataset "$DATASET" --data-root /prepared/case_id \
  --checkpoint /weights/model.ckpt --train-steps 10000 \
  --train-mode mvc-v2 --output /runs/train --gpu 0 \
  ++dataset.ultrasound.data_list_file=/data/train.txt \
  ++checkpointing.save_top_k=1 ++checkpointing.every_n_train_steps=1000
```

## Evaluation

Compute per-view and average PSNR, SSIM, and LPIPS from the exported images:

```bash
python evaluate.py --predictions /runs/reconstruction/images \
  --protocol saved-target --output /runs/reconstruction/metrics.json
```

## Detailed Usage

<details>
<summary>Reconstruction options</summary>

RAA renders at the target pose and optimizes against a source anchor image.

| Option | Usage |
| --- | --- |
| Regularized RAA | `--rho-reg` and `--beta-reg` penalize changes in appearance and attenuation. |
| Acceleration | `--visible-only` optimizes visible Gaussians; `--slab-prefilter` filters blocks before rendering. |
| Cartesian prediction | `--mode cartesian` predicts occupied blocks once rather than averaging view-aligned predictions. |
| Streaming | `--mode streaming --window-size 10` updates the scene as sources arrive. |
| Scene caching | Save with `--save-cache /runs/scene.pt`; replay with `--cache /runs/scene.pt` in view-aligned mode. |

Streaming requires the same preprocessed inputs as offline reconstruction. Cartesian prediction can produce results similar to view-aligned averaging while offering potential speed gains; choose either mode as needed.

</details>

<details>
<summary>Training options</summary>

Training modes are `single` (independent prediction), `mvc` (merge voxels before prediction), and `mvc-v2` (predict then merge Gaussians). Omit the training list to use only the directory specified by `--data-root`.

The full training configuration is in [`ultrasound_single.yaml`](config/experiment/ultrasound_single.yaml). With the Hydra entry point, enable held-out-frame supervision through `dataset.ultrasound.consistency_target_sampling=gap_aware_hole`.

</details>

<details>
<summary>Geometry and evaluation conventions</summary>

`run.py` reads the physical FoV and voxel size from the prepared metadata, falling back to dataset defaults. With the Hydra entry point, set `model.decoder.kernel_fov=[width,depth,depth]` and `model.decoder.kernel_voxel_size` in meters to match voxel fusion.

`saved-target` evaluates exported target PNGs. For Dataset A's canonical evaluation, use `--protocol canonical-a --raw-case /data/case_id`. Exported-image scores may differ slightly from live tensor scores due to preprocessing and quantization.

</details>

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{wang2026ultravoxelgs,
  title={UltraVoxel{GS}: Voxel-First Feed-Forward Gaussian Splatting for 3D Ultrasound Reconstruction},
  author={Wang, Yue and Chen, Haoxin and Guo, Xiaoqing},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=Jo1hZK6YQ8}
}
```

## License

See [LICENSE](LICENSE) and the licenses included with the bundled dependencies.
