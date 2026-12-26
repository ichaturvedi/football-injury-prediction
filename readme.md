# Team-Aware Control (TAC) for Football Injury-Risk Prediction

### Video-Based Multi-Agent Trajectory Forecasting and Control-Inspired Risk Analysis

## 1. Overview

This repository contains the Python implementation of a **Team-Aware Control (TAC)** framework for football player trajectory prediction and injury-risk analysis.

The framework integrates:

1. **YOLO and ByteTrack** for player detection and tracking.
2. **Social-LSTM** for multi-agent trajectory forecasting.
3. **Team-aware hydraulic/control-inspired correction** for refining predicted trajectories.
4. **Trajectory-derived movement features** for estimating player-level risk.
5. **K-nearest neighbours (KNN)** for incorporating injury-related information from a structured football dataset.
6. **Risk fusion and ranking** for identifying players associated with potentially higher injury risk.

The proposed hydraulic correction is a control-inspired temporal regularisation mechanism rather than a literal biomechanical model of football players.

The framework is intended for research into multi-agent trajectory modelling, movement analysis and injury-risk assessment.

---

## 2. Methodology

### Stage 1: Player Detection and Tracking

Football videos are processed using YOLO for player detection and ByteTrack for associating detections across consecutive frames.

The tracking stage produces:

- Frame numbers
- Player track identifiers
- Bounding-box coordinates
- Player positions
- Annotated tracking videos

### Stage 2: Social-LSTM Trajectory Forecasting

Social-LSTM uses historical player trajectories and information about neighbouring players to predict future positions.

The model incorporates:

- Historical movement sequences
- Spatial relationships between players
- Social occupancy grids
- Temporal motion dependencies

The trained model generates future player trajectories for subsequent correction and evaluation.

### Stage 3: Team-Aware Hydraulic Correction

The TAC module applies a control-inspired correction to the Social-LSTM predictions.

Players are assigned to teams using jersey-colour information extracted from video.

The correction stage:

1. Groups tracked players by team.
2. Estimates team-level movement signals.
3. Generates a shared, damped team-response signal.
4. Applies individual trajectory corrections.
5. Produces corrected future trajectories.

The model uses empirically selected control parameters, including natural-frequency and damping terms.

### Stage 4: Injury-Risk Estimation

Corrected trajectories are analysed to estimate movement-related features, including:

- Sprint speed
- Agility
- Reaction time
- Movement-derived stress

These are movement-based proxies rather than direct physiological measurements.

### Stage 5: Sensor-Based Risk Fusion

A structured football injury dataset provides additional injury-related information.

A KNN-based component uses selected variables corresponding to the video-derived movement features.

Trajectory-based and profile-based risk estimates are combined to generate player-level risk scores.

### Stage 6: Evaluation

**Trajectory prediction**

- Average Displacement Error (ADE)
- Final Displacement Error (FDE)
- Raw versus TAC-corrected prediction accuracy

**Injury-risk ranking**

- Ranking of manually identified incident-associated players
- Top-k retrieval
- Percentile-based risk ranking

The incident-associated player is manually identified in the tracked football footage for evaluation. These annotations should not be interpreted as independently verified clinical injury diagnoses.

---

## 3. Repository Structure

The proposed repository organisation is:

```text
Football-TAC-GitHub/
|
|-- README.md
|-- requirements.txt
|
|-- CardClips/
|   |-- red_SoccerNet_...Burnley_000003.mp4
|   `-- red_SoccerNet_...Swansea_000022.mp4
|
|-- CardClipsOut/
|   |-- *_tracks.csv
|   `-- *_tracked.mp4
|
|-- football_bytetrack_gpu.py
|-- train_social_lstm_gpu.py
|-- football_pipeline_injury_id_evaluation_track_metrics_with_videos_ade_fde_only.py
|
|-- football_social_lstm_torchscript.pt
|-- sensor.csv
|-- injury_labels.xlsx
`-- results/
```

**Note:** This is the intended GitHub layout. The model filename, output paths and normalised script names should be checked against the uploaded files before publication.

---

## 4. Dataset

### 4.1 Football Video Dataset

The football experiments use selected clips from SoccerNet football recordings.

The sample videos are located in `CardClips/`.

The repository includes examples from:

- Chelsea vs Burnley, 21 February 2015
- Chelsea vs Swansea, 8 August 2015

Users should obtain any additional football footage through the appropriate dataset provider and comply with the applicable licensing conditions.

### 4.2 Tracking Data

Tracking outputs are stored in `CardClipsOut/`.

The expected tracking information includes:

| Field | Description |
|---|---|
| Frame | Video frame number |
| TrackID | ByteTrack player identifier |
| X | Bounding-box horizontal coordinate |
| Y | Bounding-box vertical coordinate |
| Width | Bounding-box width |
| Height | Bounding-box height |

### 4.3 Injury-Related Dataset

The sensor-based risk component uses selected variables from the [University Football Injury Prediction Dataset](https://www.kaggle.com/datasets/yuanchunhong/university-football-injury-prediction).

The structured dataset is used to provide injury-related reference examples for the KNN component.

It should not be assumed that the dataset's records correspond directly to the players appearing in the SoccerNet videos.

---

## 5. Installation

### 5.1 Clone the Repository

```bash
git clone https://github.com/ichaturvedi/football-injury-prediction.git
cd football-injury-prediction
```

### 5.2 Create a Python Environment

```bash
python -m venv tac_env
source tac_env/bin/activate
```

On Windows:

```bat
tac_env\Scripts\activate
```

### 5.3 Install Dependencies

The pipeline uses libraries including:

- PyTorch
- Ultralytics
- OpenCV
- NumPy
- Pandas
- SciPy
- scikit-learn
- OpenPyXL

Install the repository's verified dependencies using:

```bash
pip install -r requirements.txt
```

**The final `requirements.txt` should be generated from the actual scripts and tested environment.** GPU-enabled PyTorch must be installed using a build compatible with the available hardware.

---

## 6. Running the Framework

### Step 1: Generate ByteTrack Trajectories

Place the original football videos in `CardClips/`.

```bash
python football_bytetrack_gpu.py --help
```

Use the script's supported arguments to select the input video directory and tracking output directory. Generated tracking CSV files and annotated videos should be stored in `CardClipsOut/`.

### Step 2: Train Social-LSTM

The Social-LSTM training stage uses the tracking CSV files.

```bash
python train_social_lstm_gpu.py --csv-folder CardClipsOut --output social_lstm_output
```

The trained model is subsequently used to forecast player trajectories. The model configuration, including observation length and prediction horizon, must match the settings expected by the inference pipeline.

### Step 3: Apply TAC Correction and Estimate Risk

The main evaluation pipeline combines Social-LSTM trajectory prediction, team assignment, hydraulic/control-inspired correction, movement-feature extraction, sensor-based risk fusion and player-level ranking.

An illustrative invocation, following the interface used in the project, is:

```bash
python football_pipeline_injury_id_evaluation_track_metrics_with_videos_ade_fde_only.py \
    CardClipsOut \
    football_social_lstm_torchscript.pt \
    results \
    --sensor sensor.csv \
    --injury-labels injury_labels.xlsx \
    --videos CardClipsOut
```

The exact command-line options should be verified against the final uploaded script before use.

---

## 7. Evaluation Metrics

### Average Displacement Error

ADE measures the average Euclidean distance between predicted and reference positions over the prediction horizon.

$$
\mathrm{ADE}=\frac{1}{T}\sum_{t=1}^{T}\left\|\hat{\mathbf p}_t-\mathbf p_t\right\|_2
$$

### Final Displacement Error

FDE measures the prediction error at the final forecast timestep.

$$
\mathrm{FDE}=\left\|\hat{\mathbf p}_T-\mathbf p_T\right\|_2
$$

Both metrics are evaluated for raw Social-LSTM trajectories and TAC-corrected trajectories.

### Injury-Risk Ranking

The framework ranks tracked players according to their estimated risk scores. Manually identified incident-associated players provide reference labels for assessing whether relevant tracks appear among the highest-ranked players.

---

## 8. Research Limitations

1. Broadcast-video tracking may generate fragmented player identities.
2. Jersey-colour assignment may be affected by lighting, occlusion and similar uniforms.
3. Video-derived movement features are not equivalent to direct wearable-sensor measurements.
4. The structured injury dataset is not paired with the SoccerNet video observations.
5. Control-inspired trajectory correction does not guarantee improved ADE or FDE for every sequence.
6. High predicted risk should not be interpreted as a clinical injury diagnosis.

---

## 9. Future Work

Future research will investigate:

- Deployment of selected risk-monitoring components on wearable devices such as the Apple Watch.
- Development of synchronised video and wearable-sensor datasets.
- Pose-assisted player identity association to reduce fragmented tracks.
- Improved validation of player-level injury-risk estimates.
- Further evaluation of TAC under different football scenarios.

---

## 10. Citation

If you use this repository, please cite the associated TAC research paper. The final bibliographic entry and BibTeX citation will be added when the manuscript's publication details are available.

---

## 11. Acknowledgements

This research uses football video and tracking data for the development and evaluation of multi-agent trajectory forecasting and risk-analysis methods.

The framework builds upon established work in object tracking, Social-LSTM trajectory prediction and control-inspired dynamical modelling.
