# InterWeave: Bring Human–Object Interactions into 3D Scenes via Hierarchical Motion and Contact Generation

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="InterWeave teaser">
</p>

<p align="center">
  <a href="https://gaoyukang33.github.io/InterWeave.web/">
    <img src="https://img.shields.io/badge/Project-Page-97ca00?style=for-the-badge&labelColor=555555&logo=googlechrome&logoColor=white" alt="Project Page">
  </a>
  <a href="https://huggingface.co/datasets/gaoyukang33/InterWeave">
    <img src="https://img.shields.io/badge/Dataset-Hugging%20Face-ffcc4d?style=for-the-badge&labelColor=555555&logo=huggingface&logoColor=white" alt="Dataset">
  </a>
  <a href="https://github.com/gaoyukang33/InterWeave">
    <img src="https://img.shields.io/badge/GitHub-Code-181717?style=for-the-badge&labelColor=555555&logo=github&logoColor=white" alt="Code">
  </a>
</p>

## Repository Structure

```text
InterWeave/
|-- install.sh
|-- environment.example
|-- requirements.txt
|-- dataset_construction/
|   `-- scripts/                 # scene augmentation and annotations
`-- model_training/
    |-- requirements.txt
    `-- code/
        |-- config/              # Stage-I configurations
        |-- datasets/            # dataset and rollout loaders
        |-- diffusion/           # diffusion processes
        |-- models/              # Stage-I and Stage-II networks
        |-- tools/               # rollout and feature preparation
        |-- scripts/             # distributed launchers
        |-- train_stage1.py
        |-- train_stage2.py
        `-- infer_stage2.py
```

## Installation

Install the dependencies and activate the environment:

```bash
bash install.sh
conda activate interweave
```

## Configuration

`environment.example` lists the environment variables used by dataset construction, training, and inference. Copy it, fill in your local paths, and source it before running the scripts:

```bash
cp environment.example environment.local
# edit environment.local
source environment.local
```

## Dataset Preparation

We provide two options for preparing the data. Users can download the processed
dataset directly or apply the augmentation pipeline to custom data that follows
the required input format below.

### 1. Download the Processed Dataset

Download [InterWeave](https://huggingface.co/datasets/gaoyukang33/InterWeave)
and extract it to a local directory.
The dataset is organized as follows:

```text
InterWeave/
|-- manifest.jsonl
|-- schema.json
|-- summary.json
|-- statistics.json
|-- sequences/omomo_occ/*.npz
|-- hand_pose/omomo/*.npy
|-- scenes/*.npy
|-- objects/*.npz
|-- text/
`-- tools/
```

Set the dataset root and verify the extracted files:

```bash
export INTERWEAVE_DATASET_ROOT=/path/to/InterWeave
python "${INTERWEAVE_DATASET_ROOT}/tools/verify_dataset.py" \
  "${INTERWEAVE_DATASET_ROOT}"
```

### 2. Process from Scratch

The augmentation pipeline can also be applied to custom human--object motion
and scene data. Convert the inputs to metric, right-handed Y-up coordinates at
30 FPS and organize them as follows:

```text
custom_data/
|-- motions/
|   `-- <sequence_id>/
|       |-- human.npz
|       |-- object.npz
|       `-- text.txt
|-- objects/
|   `-- <object_name>/
|       `-- <object_name>.obj
|-- scenes/
|   `-- <scene_id>.npy
`-- body_models/
    `-- smplx/
        |-- SMPLX_NEUTRAL.npz
        |-- SMPLX_MALE.npz
        `-- SMPLX_FEMALE.npz
```

Each `human.npz` must contain:

| Key | Shape | Description |
| --- | --- | --- |
| `poses` | `[T,156]` | SMPL-X root, body, and two-hand axis-angle poses |
| `trans` | `[T,3]` | SMPL-X translation in meters |
| `betas` | `[16]` | Body-shape coefficients |
| `gender` | scalar | `neutral`, `male`, or `female` |

Each `object.npz` must contain:

| Key | Shape | Description |
| --- | --- | --- |
| `angles` | `[T,3]` | Object rotation as an axis-angle vector |
| `trans` | `[T,3]` | Object translation in meters |
| `name` | scalar | Name matching a directory under `objects/` |

The human and object trajectories must have the same number of frames. Object
meshes must use the same metric canonical frame as the object poses.
`text.txt` contains one or more UTF-8 descriptions of the interaction.

Each scene is a three-dimensional NumPy array in `(X,Y,Z)` order. Boolean
arrays use `True` for occupied voxels; floating-point arrays are interpreted as
signed-distance fields with negative values inside geometry. The grid is
centered in XZ with the floor at `Y=0`; its voxel size is passed to the
placement command.

#### Step 1: Build Swept-Volume Occupancies

Reconstruct the human and object meshes, interpolate fast motion between
frames, and voxelize their swept volumes:

```bash
bash dataset_construction/scripts/01_build_swept_occupancies.sh \
  /path/to/custom_data cuda:0
```

#### Step 2: Search Scene Placements

The placement search applies a shared yaw and ground-plane translation to each
human--object trajectory, then checks support and swept-volume collisions:

```bash
bash dataset_construction/scripts/02_search_scene_placements.sh \
  /path/to/custom_data
```

The search produces one JSON file per input sequence. Each accepted candidate
contains a scene ID, yaw, ground-plane translation, support score, and separate
human/scene and object/scene collision scores.

#### Step 3: Export Accepted Placements

For each selected candidate, apply the same yaw and translation to the full
human and object trajectories. Export the transformed motion with human joints
and SMPL-X parameters, object translation and rotation, the scene and object
IDs, text descriptions, and valid-frame masks. Contact labels may be supplied
by the source data or recomputed from hand/foot distance and relative motion.

```bash
bash dataset_construction/scripts/03_export_accepted_placements.sh \
  /path/to/custom_data cuda:0
```

#### Step 4: Generate Model Features

Finally, compute the object BPS representation, normalization statistics, and
training windows. The retained scene grids are used to extract local crops
during model training.

```bash
bash dataset_construction/scripts/04_generate_model_features.sh \
  /path/to/custom_data /path/to/object_bps_basis.pt cuda:0
```

## Training

### Stage I: Coarse Motion Generation

```bash
cd "${INTERWEAVE_REPO_ROOT}/model_training/code"
export ROOT_DIR="${INTERWEAVE_REPO_ROOT}/model_training"

CUDA_VISIBLE_DEVICES=0,1,2,3 STAGE1_TRAIN_CONFIG=train_stage1 \
python train_stage1.py dataset=unified
```

The default configuration uses four GPUs, a per-GPU batch size of 256, 16
frames per window, and 500 diffusion steps. Checkpoints are saved under
`${ROOT_DIR}/results/interweave_stage1/checkpoints/`.

### Stage II: Interaction Refinement

Stage II is trained on free-running Stage-I predictions. The preparation
script generates the rollouts, geometric features, manifest, hand cache, and
normalization statistics:

```bash
bash model_training/code/scripts/prepare_stage2.sh \
  /path/to/InterWeave \
  /path/to/stage1-checkpoint.pth \
  /path/to/stage2-artifacts \
  cuda:0
```

Launch distributed training:

```bash
source /path/to/stage2-artifacts/stage2_env.sh
export INTERWEAVE_STAGE2_OUTPUT=/path/to/stage2-output
export GPU_IDS=0,1,2,3,4,5,6,7
export NPROC_PER_NODE=8

bash model_training/code/scripts/train_stage2.sh
```

The default launcher uses eight GPUs, a per-GPU batch size of 16, 40 epochs,
AdamW, and AMP. Checkpoints are saved to
`${INTERWEAVE_STAGE2_OUTPUT}/checkpoints/`.

## Inference

### Stage I: Coarse Motion Generation

```bash
python model_training/code/infer_stage1.py \
  --checkpoint /path/to/stage1-checkpoint.pth \
  --dataset-root /path/to/InterWeave \
  --task-root /path/to/task-jsons \
  --output-dir /path/to/stage1-results \
  --object-root /path/to/object-meshes \
  --smplx-root /path/to/smplx-models \
  --normalization /path/to/norm.npy \
  --device cuda:0
```

Each scene has one JSON file containing its initial state and human/object
goals. Stage I writes `*_motion_params.pkl` files under the output directory.

### Stage II: Interaction Refinement

```bash
python model_training/code/infer_stage2.py \
  --input-dir /path/to/stage1-results \
  --output-dir /path/to/stage2-results \
  --checkpoint /path/to/stage2-checkpoint.pt \
  --object-root /path/to/object-meshes \
  --scene-root /path/to/scene-geometry \
  --smplx-root /path/to/body-models \
  --device cuda:0
```

Stage II recursively processes every `*_motion_params.pkl` produced by Stage I.
Use `python model_training/code/infer_stage1.py --help` or
`python model_training/code/infer_stage2.py --help` for additional options.

## Citation

If you find InterWeave useful, please cite:

```bibtex
@misc{gao2027interweave,
  title  = {InterWeave: Bring Human--Object Interactions into 3D Scenes via Hierarchical Motion and Contact Generation},
  author = {Gao, Yukang and Chen, Xingyu and Gu, Yi and Cao, Hanyang and Zhou, Yangchen and Zhang, Fanghai and Xu, Renjing and Han, Lei},
  year   = {2027},
  note   = {Project page: https://gaoyukang33.github.io/InterWeave.web/}
}
```

