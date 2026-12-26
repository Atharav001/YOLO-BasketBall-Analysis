# HoopSIght-basketball-analysis

Turn a basketball clip into an annotated game video. The pipeline tracks players and the ball, estimates possession changes, and plots player positions on a top-down court. The finished AVI overlays team control, passes, interceptions, distance, and estimated speed on the original footage.

This project builds on Abdullah Tarek’s basketball analysis repository. The original project is the reference for the training notebooks, sample footage, and pretrained detector downloads. [Original repository](https://github.com/abdullahtarek/basketball_analysis) · [Original demo video](https://youtu.be/xWpP0LjEUng)

## Models and sample footage

The repository includes three sample MP4s in `input_videos/`, the court diagram in `images/`, and the training notebooks. The three pretrained detectors are stored in Git LFS. Install Git LFS before cloning. The table also lists the original downloads.

| Required local path | Purpose | Upstream download |
| --- | --- | --- |
| `models/player_detector.pt` | Detect players before assigning track IDs | [Player weights](https://drive.google.com/file/d/1fVBLZtPy9Yu6Tf186oS4siotkioHBLHy/view?usp=sharing) |
| `models/ball_detector_model.pt` | Locate the basketball | [Ball weights](https://drive.google.com/file/d/1KejdrcEnto2AKjdgdo1U1syr5gODp6EL/view?usp=sharing) |
| `models/court_keypoint_detector.pt` | Locate court landmarks for the overhead view | [Court weights](https://drive.google.com/file/d/1nGoG-pUkSg4bWAUIeQ8aN6n7O1fOkXU0/view?usp=sharing) |

The default team classifier downloads `patrickjohncyh/fashion-clip` on first use. To run offline with the three bundled detectors, use `--team-method color` and set both jersey colors. The pipeline creates its intermediate results and output video locally.

## Run the first sample

Use Python 3.9 to match the project Dockerfile. Run commands from the repository root so the relative model and court-image paths resolve correctly.

```bash
git lfs install
gh repo clone Atharav001/HoopSIght-basketball-analysis
cd HoopSIght-basketball-analysis
git lfs pull
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the first sample and open the resulting AVI in a video player.

```bash
python main.py input_videos/video_1.mp4 \
  --stub_path stubs/video_1 \
  --output_video output_videos/video_1.avi
```

For another game, supply its jersey descriptions and overlay colors. The court length and width are in meters. Six-digit colors use RGB order.

```bash
python main.py game.mp4 --team-prompts "red jersey" "yellow jersey" \
  --team-colors D32F2F FFD600 --court-meters 28 15 --output_video results/game.mp4
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--batch-size` | 8 | Lower this to reduce inference memory. |
| `--stub_path` | `stubs` | Shared cache root for any number of clips. Raw detections and sampled jersey scores are stored as JSON. Legacy pickle caches are left alone. |
| `--refresh-cache` | Off | Recompute entries used in this run. |
| `--ball-gap` | 0.25 seconds | Maximum interval between detections eligible for interpolation. Use zero to disable interpolation. |
| `--output_video` | `output_videos/output_video.avi` | Choose AVI (XVID) or MP4 (mp4v). A matching JSONL report is written beside it. |
| `--team-method` | `clip` | Use `color` for offline classification by median torso color. Supply the actual jersey colors with `--team-colors`. |
| `--team-prompts` / `--team-colors` | White / dark blue | Two FashionCLIP descriptions and two display colors in team order. Gray indicates insufficient evidence. |
| `--court-meters` | 28 by 15 | Physical size of the reference court. The detector expects the bundled 18-landmark ordering. |

## How the analysis works

```mermaid
flowchart TD
    training["Optional Roboflow training notebooks"] -. replacement weights .-> models["Three local YOLO detectors"]
    video["Input video"] --> decode["OpenCV decodes timestamped batches"]
    decode --> detect["Player boxes, highest-confidence ball, court landmarks"]
    models --> detect
    cache["Per-stage JSON cache keyed by clip, weights and inference settings"] <--> detect
    decode --> cut["Compare adjacent downscaled frames for camera cuts"]
    detect --> track["ByteTrack player IDs"]
    cut -->|reset| track
    track --> vote["Sample jersey crops and combine up to five scores per ID"]
    decode --> vote
    clip["FashionCLIP and team prompts, or offline jersey colors"] --> vote
    vote <--> scores["Crop-score cache includes model revision and prompts"]
    detect --> ball["Reject implausible jumps and fill short bounded gaps"]
    cut -->|reset| ball
    track --> ball
    ball --> hold["Confirm sustained possession using player size and time"]
    track --> hold
    vote --> events["Known team and holder changes within a short interval"]
    hold --> events
    detect --> fit["RANSAC fit checked by inliers, reprojection error and court coverage"]
    layout["Reference landmarks and court dimensions"] --> fit
    fit --> pos["Project player feet onto court"]
    track --> pos
    pos --> motion["Consecutive positions and elapsed time → meters and km/h"]
    cut -->|reset motion and possession| motion
    events --> render["Incremental totals and per-frame overlays"]
    hold --> render
    ball --> render
    motion --> render
    decode --> render
    image["Tactical court image and team colors"] --> render
    render --> out["AVI or MP4 on source playback timeline"]
    events --> report["Timestamped JSONL frames, events and final coverage summary"]
    fit --> report
    motion --> report
```

Each JSONL frame records the source frame number, seconds, scene-cut flag, team assignments, holder ID (`-1` means unknown), tactical positions, km/h estimates, projection diagnostics and any inferred event. The summary records total distance by track, calibrated-frame fraction, frames with player or ball coverage, and team-identification counts. Ball coverage includes short interpolations. Possession percentages include unknown frames in the denominator. A pass or interception is an estimate based on a confirmed change of holder.

Projection requires at least four landmark pairs, 60% inliers, 5% reference-court coverage and a mean inlier error of at most three tactical pixels. A rejected fit leaves motion unavailable for that frame. Distances use the configured physical scale. Speed uses up to half a second of consecutive displacements and elapsed time. Check court dimensions and landmark alignment before interpreting speed. Camera cuts use an image-change heuristic and can be missed.

Source timestamps drive the analysis. If the decoder does not supply increasing timestamps, the nominal frame rate supplies the missing intervals. The constant-rate output writer samples the source timeline, so variable-rate clips can have repeated or skipped display frames. The report keeps one record per decoded source frame.

## Check a run

Run `python -m unittest discover -s tests` for regression checks covering a labeled pass and interception at two frame rates, cuts and ball gaps, a known metric displacement, court fitting and cache reuse. For a visual check, the first second of `video_3.mp4` shows one red player dribbling with no pass or interception. Compare that interval with the frame-level events in the report. Inspect ball coverage and holder IDs alongside the event count.

## Run with Docker

From the repository root, build the image and mount the weights, cache, and output directories. The bundled sample clips are copied into the image. Its entry point already runs `python main.py`.

```bash
docker build -t basketball-analysis .
mkdir -p stubs output_videos
docker run --rm \
  -v "$PWD/models:/app/models:ro" \
  -v "$PWD/stubs:/app/stubs" \
  -v "$PWD/output_videos:/app/output_videos" \
  basketball-analysis input_videos/video_1.mp4 \
  --stub_path stubs/video_1 --output_video output_videos/video_1.avi
```

## Train replacement weights

Open the notebook for the detector you want to replace. The notebooks contain dataset retrieval and training steps. Supply your own Roboflow credentials in your notebook session, then copy the trained checkpoint to the corresponding path in the weights table.

| Training notebook | Task |
| --- | --- |
| [Player detection](./training_notebooks/basketball_player_detection_training.ipynb) | Detect players for tracking |
| [Ball detection](./training_notebooks/basketball_ball_training.ipynb) | Detect the ball in gameplay footage |
| [Court keypoints](./training_notebooks/basketball_court_keypoint_training.ipynb) | Predict the court landmarks expected by the tactical projection |

## Where to change the pipeline

| File | Responsibility |
| --- | --- |
| `main.py` | CLI, input checks, decoding, annotation, encoding and JSONL reports |
| `analysis_cache.py` | Content identities, cache metadata and atomic entry writes |
| `inference.py` | Batch detection, camera cuts, tracking and team voting |
| `game_analysis.py` | Ball-gap handling, court-fit validation, movement, possession and events |
| `tactical_view_converter/`, `ball_aquisition/`, `drawers/utils.py` | Reference geometry, possession geometry and overlay primitives |
