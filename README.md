# HoopSIght

Basketball video analysis that turns a broadcast clip into player tracks, possession estimates and a top-down view of the court. HoopSIght writes an annotated video for playback and a timestamped JSONL file for inspecting individual predictions.

## Game footage and predictions

The left panel shows the input. The right panel shows the same play with player IDs, a ball marker, a tactical court inset and running team totals. Both panels follow the same source frames.

![Synchronized basketball footage on the left and HoopSIght predictions on the right](docs/media/comparison.gif)

[Watch the input clip](input_videos/video_1.mp4) · [Watch the full prediction](docs/media/prediction.mp4)

## Reading the predictions

| Output | What it tells you |
| --- | --- |
| Player tracks | An ID follows a player through a shot. Jersey colors indicate the estimated team. Gray means the classifier has insufficient evidence. |
| Possession and events | A sustained ball-holder change can register as a pass or interception. Missing ball observations can leave possession unknown. |
| Court position and motion | Court landmarks map each player’s feet into overhead coordinates. Accepted projections and source timestamps supply distance in meters and speed in km/h. |
| Frame report | Each JSONL record includes source time, boxes, teams, holder, projection diagnostics and any inferred event. The final record summarizes coverage and distance by track. |

## Under the hood

```mermaid
flowchart LR
    video["Video frames"] --> detect["YOLO detection and court landmarks"]
    detect --> track["ByteTrack player IDs"]
    track --> team["Jersey classification"]
    track --> hold["Ball possession"]
    detect --> hold
    hold --> event["Passes and interceptions"]
    team --> event
    detect --> court["Court calibration"]
    court --> motion["Distance and speed"]
    track --> motion
    motion --> output["Annotated video and JSONL"]
    event --> output
```

**Detection and tracking.** Three Ultralytics YOLO models run in PyTorch to locate players, the ball and court markings. Supervision’s ByteTrack associates player boxes across frames. OpenCV and NumPy handle video processing and the court transformation.

**Team assignment.** FashionCLIP compares jersey crops with two descriptions through Hugging Face Transformers. Offline color mode samples the torso instead. Both modes combine evidence from multiple crops before assigning a team.

**Playback and reuse.** The Python CLI processes batches, resets tracking at detected camera cuts and reuses predictions keyed to the footage, weights and inference settings. Git LFS distributes the three detector checkpoints.

## Run the demo

From the repository root, with Python 3.9 and Git LFS installed:

```bash
git lfs pull
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python main.py input_videos/video_1.mp4 \
  --team-method color --batch-size 4 \
  --output_video output_videos/prediction.mp4
```

Open `output_videos/prediction.mp4` to watch the play, or inspect `output_videos/prediction.jsonl` frame by frame. For a different matchup, pass two RGB hex values with `--team-colors` in color mode, or use `--team-method clip --team-prompts "red jersey" "yellow jersey"`. Clip mode downloads FashionCLIP on first use. Run `python main.py --help` for court dimensions, cache settings and other options.

## Sample performance

On the 117-frame demo at 30 FPS, the pipeline tracked at least one player in **117 frames**, accepted the court calibration in **107 frames**, and produced a ball position in **50 frames**, including short interpolations. Ball coverage was **42.7%**, so the event totals can miss possession changes.

A separate court-projection benchmark measured **0.048 ms per frame** for 18 synthetic landmarks and ten player boxes on an arm64 Mac (Python 3.13.7, OpenCV 4.13.0). This is the median of five 1,000-frame batches after warm-up and covers only the projection step.

[Technical references and credits](docs/references.md)
