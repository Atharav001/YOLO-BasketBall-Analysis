# YOLO Basketball Analysis

Turn a basketball clip into an annotated game video. The pipeline tracks players and the ball, estimates possession changes, and plots player positions on a top-down court. The finished AVI overlays team control, passes, interceptions, distance, and estimated speed on the original footage.

This project builds on Abdullah Tarek’s basketball analysis repository. The original project is the reference for the training notebooks, sample footage, and pretrained detector downloads. [Original repository](https://github.com/abdullahtarek/basketball_analysis) · [Original demo video](https://youtu.be/xWpP0LjEUng)

## Models and sample footage

The repository includes three sample MP4s in `input_videos/`, the court diagram in `images/`, and the training notebooks. The three pretrained detectors are stored in Git LFS. Install Git LFS before cloning. The table also lists the original downloads.

| Required local path | Purpose | Upstream download |
| --- | --- | --- |
| `models/player_detector.pt` | Detect players before assigning track IDs | [Player weights](https://drive.google.com/file/d/1fVBLZtPy9Yu6Tf186oS4siotkioHBLHy/view?usp=sharing) |
| `models/ball_detector_model.pt` | Locate the basketball | [Ball weights](https://drive.google.com/file/d/1KejdrcEnto2AKjdgdo1U1syr5gODp6EL/view?usp=sharing) |
| `models/court_keypoint_detector.pt` | Locate court landmarks for the overhead view | [Court weights](https://drive.google.com/file/d/1nGoG-pUkSg4bWAUIeQ8aN6n7O1fOkXU0/view?usp=sharing) |

Team assignment also loads `patrickjohncyh/fashion-clip` through Transformers. Allow network access on the first uncached classification run. The pipeline creates its intermediate results and output video locally.

## Run the first sample

Use Python 3.9 to match the project Dockerfile. Run commands from the repository root so the relative model and court-image paths resolve correctly.

```bash
git lfs install
gh repo clone Atharav001/YOLO-BasketBall-Analysis
cd YOLO-BasketBall-Analysis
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

| Argument | Default | How to use it |
| --- | --- | --- |
| `input_video` | Required | Supply a readable video file. Start with a short clip because frames are held in memory. |
| `--stub_path` | `stubs` | Use a separate directory per clip. Choose a fresh directory after changing weights or team prompts to recompute the results. |
| `--output_video` | `output_videos/output_video.avi` | Include a directory in the path. The writer creates it and encodes the video with XVID at 24 FPS. |

A rerun reads cached player tracks, ball detections, court keypoints, and team assignments from pickle files with fixed names. Reusing one cache directory across clips can apply detections from the wrong game. Use caches you generated yourself.

## How the analysis works

The CLI and Docker entry point both run `main.py`. Follow the arrows for data dependencies. The three YOLO stages run sequentially in batches of 20 frames. The training notebooks are an optional source of replacement weights.

```mermaid
flowchart TD
    train["Roboflow datasets → three training notebooks"] -. replacement weights .-> weights["Local Git LFS detectors"]
    video["Input video"] --> frames["OpenCV decodes all frames into RAM"]
    weights --> players["Player YOLO → ByteTrack → player boxes by ID"]
    weights --> ball["Ball YOLO → highest-confidence Ball box"]
    weights --> court["Court pose YOLO → image landmarks"]
    frames --> players
    frames --> ball
    frames --> court
    frames --> teams["Crop players → FashionCLIP → team by ID"]
    players --> teams
    prompts["FashionCLIP weights and two jersey descriptions"] --> teams
    ball --> clean["Reject large jumps → interpolate and backfill boxes"]
    players --> holder["Box containment or proximity → sustained holder ID"]
    clean --> holder
    teams --> events["Compare successive known holders and teams"]
    holder --> events
    events --> counts["Same team: pass / different teams: interception"]
    court --> valid["Validate landmark proportions"]
    layout["Reference landmarks and court dimensions"] --> valid
    valid --> project["Fit homography from at least four valid pairs"]
    layout --> project
    players -->|box bottom centers| project
    project --> pos["In-bounds tactical positions by ID"]
    pos --> dist["Scale displacement to meters and multiply by 0.4"]
    dist --> speed["Windowed speed estimate at assumed 30 FPS"]
    frames --> render["Draw overlays on source frames"]
    players --> render
    teams --> render
    holder --> render
    clean --> render
    valid --> render
    counts --> render
    pos --> render
    dist --> render
    speed --> render
    img["images/basketball_court.png"] --> render
    render --> out["OpenCV XVID writer → annotated AVI at 24 FPS"]
```

**Cache behavior.** The player, ball, court and team stages each read a separate pickle from `--stub_path`. A matching frame count bypasses that stage’s computation. A miss writes the new result. Ball boxes and court landmarks are cached before cleanup and validation. All three YOLO models are constructed before the cache checks. FashionCLIP loads only on a team-cache miss.

**Overlay order.** Player IDs, team colors and holder marker → ball marker → court landmarks → frame number → cumulative team control → cumulative passes and interceptions → player distance and speed → tactical court inset. Team control counts each team’s possession frames against all elapsed frames, so unassigned frames can leave the percentages below 100%.

## Improvements for other games

| Priority | Current behavior | Proposed change |
| --- | --- | --- |
| 1 · Prevent stale results | Two different clips of equal length can pass every cache check. Changing a detector or jersey prompt can also leave old assignments in place. | Derive a cache directory from the clip identity and record the weights, settings and upstream stage versions. Add a refresh option and print which stages were reused. |
| 2 · Preserve timing and scale | Speed assumes 30 FPS, playback uses 24 FPS, and displacement includes a fixed 0.4 multiplier. A player seen again after a gap can appear to jump. | Use source timestamps for speed and playback. Calibrate against known court distances and skip motion estimates across tracking gaps or camera cuts. |
| 3 · Configure a new matchup | The classifier uses “white shirt” and “dark blue shirt” and clears its per-ID decisions every 50 frames. One poor crop can label a player incorrectly. | Accept jersey descriptions and overlay colors as run settings. Combine several clear crops per ID and expose uncertain assignments. |
| 4 · Handle lost balls and cuts | The jump filter allows 25 pixels per elapsed frame, interpolation can span long gaps, and possession uses a 50-pixel proximity threshold and an 11-frame hold. Apparent holder changes can become events. | Scale distances to player size and durations to seconds. Bound interpolation, retain an unknown state, reset on cuts and suppress events across ambiguous intervals. |
| 5 · Check court calibration | A frame with fewer than four usable landmarks has no tactical positions. An unstable fit can still move a stationary player on the map. | Score fits by reprojection error and court coverage, expose court dimensions, and report the share of frames suitable for movement statistics. |
| 6 · Support full games | Decoding retains the entire clip, overlays process frame lists repeatedly, and cumulative counters revisit earlier frames. | Decode and render in bounded chunks, carry tracker and possession state across chunks, use limited lookahead for ball gaps and update totals incrementally. |
| 7 · Make runs diagnosable | Video I/O assumes readable frames and an available XVID writer. Most results are visible only as overlays. | Validate input, weights, output path and codec at startup. Export timestamped events and tracking coverage. Check known events on short labeled clips spanning different gyms, camera angles, uniforms and frame rates. |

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

| Location | Responsibility |
| --- | --- |
| `main.py`, `configs/` | Stage order, CLI options, default weight and output paths |
| `trackers/`, `court_keypoint_detector/` | Player and ball detection, track IDs, court landmarks |
| `team_assigner/`, `ball_aquisition/`, `pass_and_interception_detector/` | Jersey classification, possession estimates, event counting |
| `tactical_view_converter/`, `speed_and_distance_calculator/` | Court projection and physical movement estimates |
| `drawers/`, `utils/` | Video overlays, frame I/O, bounding-box helpers, cache handling |
