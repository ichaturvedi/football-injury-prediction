# Team-Aware Control (TAC) for Football Injury-Risk Prediction

Video-based multi-agent trajectory forecasting, control-inspired trajectory correction, and player-level risk analysis.

## Demonstration
<img width="320" height="180" alt="football_demo" src="https://github.com/user-attachments/assets/8c504942-36fb-4d3d-a84f-d5b823b3cd6c" />

*Example football footage illustrating a player and ball during a match. This is a video illustration, not an overlay of ByteTrack identities, Social-LSTM predictions, or TAC risk scores.*

## Overview

The research pipeline combines:

1. **YOLO + ByteTrack:** detect players and associate detections across frames.
2. **Social-LSTM:** forecast future positions from historical trajectories and neighbourhood occupancy features.
3. **Team-Aware Control (TAC):** use jersey-based team association and control-inspired shared team response to correct predicted trajectories.
4. **Risk analysis:** derive movement-related risk proxies and combine them with a KNN-based injury profile score.
5. **Evaluation:** compare raw and corrected Average Displacement Error (ADE), Final Displacement Error (FDE), and player risk rankings.

The control-inspired module is not a literal biomechanical model. Video-derived risk scores are not clinical injury diagnoses.

## Repository layout

```text
football-injury-prediction/
├── README.md
├── requirements.txt
├── football_bytetrack_gpu.py
├── train_social_lstm_gpu.py
├── football_pipeline_injury_id_evaluation_track_metrics_with_videos_ade_fde_only.py
├── football_best_bytetrack.yaml
├── assets/
│   └── football_demo.gif
├── CardClips/                 # sample original football videos
├── CardClipsOut/              # matching *_tracks.csv and *_tracked.mp4
├── models/                    # compatible trained TorchScript model
├── sensor.csv                 # example injury-profile data, if distributable
└── injury_labels.xlsx         # manually annotated incident-associated IDs
```

The directories above are the recommended layout. Keep actual file names, and only publish data/models when permissions and licences allow.

## Data

- `CardClips/`: original SoccerNet-derived example clips, including Chelsea vs Burnley (21 February 2015) and Chelsea vs Swansea (8 August 2015).
- `CardClipsOut/`: tracking CSV files and corresponding annotated videos. Required CSV fields are `Frame`, `TrackID`, `X`, `Y`, `Width`, `Height`.
- `sensor.csv`: injury-related reference features for KNN-based risk fusion.
- `injury_labels.xlsx`: manually identified player IDs for evaluating incident-associated risk rankings.

The structured injury dataset is not paired with the individuals in the football videos. See the [University Football Injury Prediction Dataset](https://www.kaggle.com/datasets/yuanchunhong/university-football-injury-prediction).

## Installation

```bash
git clone https://github.com/ichaturvedi/football-injury-prediction.git
cd football-injury-prediction
python -m venv tac_env
source tac_env/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `tac_env\Scripts\activate`. For CUDA, install a PyTorch build compatible with the installed GPU driver and CUDA runtime. The supplied requirements list is not a fully tested, version-locked environment.

## Run

### 1. Detect and track players

```bash
python football_bytetrack_gpu.py \
  --input CardClips \
  --output CardClipsOut \
  --model yolo11n.pt \
  --tracker football_best_bytetrack.yaml \
  --save-video
```

This produces `*_tracks.csv` and optionally `*_tracked.mp4` files. The tracking YAML must be supplied separately if not already committed.

### 2. Train Social-LSTM

```bash
python train_social_lstm_gpu.py \
  --csv-folder CardClipsOut \
  --output social_lstm_output \
  --obs 12 --pred 16 --grid 8
```

The training script builds observation/prediction windows and saves checkpoints and model exports. Confirm the exact exported TorchScript filename and input/output shape before using it in the next stage.

### 3. Apply TAC and evaluate risk

```bash
python football_pipeline_injury_id_evaluation_track_metrics_with_videos_ade_fde_only.py \
  CardClipsOut models/football_social_lstm_torchscript.pt results \
  --sensor sensor.csv \
  --injury-labels injury_labels.xlsx \
  --videos CardClipsOut \
  --train-start-file 0 --train-end-file 0 \
  --test-start-file 1 --test-end-file -1
```

The train/test file indices above are illustrative. Choose non-overlapping ranges that match the number of tracking CSVs. The script calibrates the team-pressure parameter on training files and uses a frozen parameter on test files. The trained model must match the requested `--obs`, `--pred`, and `--grid` settings.

## Evaluation

For predicted positions $\hat{\mathbf p}_t$ and reference positions $\mathbf p_t$ over $T$ forecast steps:

$$
\mathrm{ADE}=\frac{1}{T}\sum_{t=1}^{T}\|\hat{\mathbf p}_t-\mathbf p_t\|_2
$$

$$
\mathrm{FDE}=\|\hat{\mathbf p}_T-\mathbf p_T\|_2
$$

The pipeline reports raw Social-LSTM and TAC-corrected trajectory errors and generates player-level risk outputs. A correction does not necessarily reduce ADE/FDE in every sequence.

## Limitations and future work

Broadcast footage can cause fragmented identities; jersey-colour team association may fail under occlusion or similar uniforms. Future work includes pose-assisted identity association, paired video/wearable data, and wearable deployment of selected monitoring components.

## Citation

Please cite the associated TAC research paper when its final bibliographic details become available.

## Acknowledgements

This project builds on YOLO, ByteTrack, Social-LSTM and control-inspired dynamical modelling. Respect the licensing conditions of the video and injury-related datasets.
