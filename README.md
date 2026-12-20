# YOLO Basketball Analysis

Turn a basketball clip into an annotated game video. The pipeline tracks players and the ball, estimates possession changes, and plots player positions on a top-down court. The finished AVI overlays team control, passes, interceptions, distance, and estimated speed on the original footage.

This project builds on Abdullah Tarek’s basketball analysis repository. The original project is the reference for the training notebooks, sample footage, and pretrained detector downloads. [Original repository](https://github.com/abdullahtarek/basketball_analysis) · [Original demo video](https://youtu.be/xWpP0LjEUng) · [Downloadable HTML walkthrough](./basketball-analysis-guide.html)

## Files you need to add

The repository includes three sample MP4s in `input_videos/`, the court diagram in `images/`, and the training notebooks. Download the three pretrained weights linked by the original project and save each at the exact path below. The default Git ignore rules exclude `.pt` files.

| Required local path | Purpose | Upstream download |
| --- | --- | --- |
| `models/player_detector.pt` | Detect players before assigning track IDs | [Player weights](https://drive.google.com/file/d/1fVBLZtPy9Yu6Tf186oS4siotkioHBLHy/view?usp=sharing) |
| `models/ball_detector_model.pt` | Locate the basketball | [Ball weights](https://drive.google.com/file/d/1KejdrcEnto2AKjdgdo1U1syr5gODp6EL/view?usp=sharing) |
| `models/court_keypoint_detector.pt` | Locate court landmarks for the overhead view | [Court weights](https://drive.google.com/file/d/1nGoG-pUkSg4bWAUIeQ8aN6n7O1fOkXU0/view?usp=sharing) |

Team assignment also loads `patrickjohncyh/fashion-clip` through Transformers. Allow network access on the first uncached classification run. The pipeline creates its intermediate results and output video locally.

## Run the first sample

Use Python 3.9 to match the project Dockerfile. Run commands from the repository root so the relative model and court-image paths resolve correctly.

```bash
gh repo clone Atharav001/YOLO-BasketBall-Analysis
cd YOLO-BasketBall-Analysis
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

After placing the weights in `models/`, run the first sample and open the resulting AVI in a video player.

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

1. **Track players and the ball.** YOLO detects players and ByteTrack links them across frames. A separate ball detector supplies positions that the tracker filters and interpolates across gaps.
2. **Assign teams.** FashionCLIP compares player crops with two jersey descriptions. The defaults are “white shirt” and “dark blue shirt.” Adjust the prompts in `team_assigner/team_assigner.py` for other uniforms.
3. **Estimate possession and events.** The possession detector relates the ball location to nearby player boxes. Changes between identified ball holders feed the same-team pass and opposing-team interception counters. Missed detections or switched track IDs can affect these counts.
4. **Project movement onto the court.** Court landmarks anchor a homography that maps players to the tactical court image. Projected displacements supply distance and speed estimates. The speed calculation assumes 30 FPS by default, independently of the 24 FPS output writer. For other source frame rates, pass the source FPS to `calculate_speed` in `main.py`.
5. **Render the result.** Drawers combine tracks, possession, team totals, court landmarks, movement estimates, and the tactical inset into one video.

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
