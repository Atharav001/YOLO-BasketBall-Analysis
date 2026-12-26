# HoopSIght-basketball-analysis

HoopSIght takes basketball footage and produces an annotated video and a timestamped JSONL report. It follows players across frames, estimates who has the ball, and maps player movement onto a reference court. Each report includes tracking coverage so you can judge how much of the game the estimates describe.

## Development stages

| Stage | What changed |
| --- | --- |
| [Initial pipeline](../../commit/1096dde) | Built on Abdullah Tarek’s basketball analysis project. Separate models located players, the ball and court markings. Player tracks and jersey classifications supplied the possession and event overlays. |
| [Model distribution](../../commit/fb65d6b) | Added the three detector checkpoints through Git LFS so a clone can retrieve the matching weights. |
| [Pipeline review](../../commit/3503fb7) | Mapped the data flow and identified assumptions that affected new games, including fixed frame rates, fixed jersey prompts and caches shared between clips. |
| [Streaming analysis](../../commit/6a13eff) | Introduced batch processing, timestamp-based motion estimates, camera-cut handling, configurable teams and court-fit checks. Added clip-specific caches, frame-level reports and regression tests. |
| [Project rename](../../commit/b536339) | Published the project under the HoopSIght name and updated the clone instructions. |

## Technologies and data flow

| Technology | Role in HoopSIght |
| --- | --- |
| Python, OpenCV and NumPy | Decode footage, process batches, compare frames for cuts, project coordinates and render the output. |
| Ultralytics YOLO and PyTorch | Run the player and ball detectors and the court-landmark pose model. |
| Supervision ByteTrack | Link player detections across frames so possession and movement can be attributed to a track. |
| Hugging Face Transformers, FashionCLIP and Pillow | Compare jersey crops with two team descriptions. An offline option compares torso colors using OpenCV. |
| OpenCV RANSAC homography | Fit the camera view to the reference court. Inlier support, spatial coverage and reprojection error determine which frames contribute movement estimates. |
| Roboflow, Jupyter notebooks and Git LFS | The notebooks document dataset retrieval and detector training. Git LFS distributes the resulting model files used by the CLI. |

```mermaid
flowchart TD
    video["Video and timestamps"] --> frames["Decode in batches"]
    frames --> detect["Player, ball and court detectors"]
    weights["Git LFS weights"] --> detect
    detect <--> cache["Detection cache keyed by clip, weights and settings"]
    detect --> tracks["ByteTrack player IDs"]
    frames --> cuts["Camera-cut check"]
    cuts -->|reset| tracks
    tracks --> teams["Jersey crops and team votes"]
    frames --> teams
    prompts["FashionCLIP prompts or team colors"] --> teams
    teams <--> scores["Jersey score cache"]
    detect --> ball["Ball positions and short-gap interpolation"]
    tracks --> ball
    cuts -->|reset| ball
    tracks --> hold["Possession estimate"]
    ball --> hold
    hold --> events["Passes and interceptions"]
    teams --> events
    detect --> fit["Validate court projection"]
    court["Reference landmarks and court dimensions"] --> fit
    fit --> motion["Project player feet and calculate distance and speed"]
    tracks --> motion
    cuts -->|reset| motion
    frames --> render["Draw overlays and tactical inset"]
    motion --> render
    events --> render
    ball --> render
    render --> output["Annotated AVI or MP4"]
    motion --> report["Timestamped JSONL and coverage summary"]
    events --> report
    fit --> report
```

## Performance benchmarks

**Full sample run.** The offline color classifier processed the bundled `video_1.mp4` with a detector batch size of four. The output retained all 117 frames at 30 FPS.

| Measure | Observed result |
| --- | --- |
| Frames with at least one tracked player | 117 / 117 (100%) |
| Frames passing the court calibration checks | 107 / 117 (91.5%) |
| Frames with a ball position, including short interpolations | 50 / 117 (42.7%) |
| Identical second run | Reused all 30 batches for each detector and all 159 sampled jersey scores |

Ball coverage limits how many possessions and passes the system can observe. These figures describe availability on one clip. Measuring event accuracy requires comparison with labeled plays.

**Court projection timing.** On an arm64 Mac with Python 3.13.7 and OpenCV 4.13.0, the median time for 1,000 calls to `game_analysis.project` was **48.2 ms** (about **0.048 ms per frame**). The benchmark used 18 synthetic landmarks and ten player boxes, one warm-up batch and five timed batches. It measures court fitting and foot projection only. End-to-end detector throughput was not recorded.

## Run a sample

From a checkout with Git LFS installed, run the following from the repository root. Python 3.9 matches the Dockerfile.

```bash
git lfs pull
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py input_videos/video_1.mp4 --team-method color --batch-size 4 \
  --output_video output_videos/video_1.mp4
```

Open `output_videos/video_1.mp4` for the overlays and `output_videos/video_1.jsonl` for per-frame measurements. For another matchup, set `--team-colors` to two RGB hex values in color mode, or use `--team-method clip --team-prompts "red jersey" "yellow jersey"`. FashionCLIP downloads its weights on first use. See `python main.py --help` for court dimensions and other settings. Run the regression checks with `python -m unittest discover -s tests`.

## Study resources and project references

- **Original implementation and demonstration.** Abdullah Tarek’s project provides the baseline for the detector training, sample footage and analysis workflow. [Upstream repository](https://github.com/abdullahtarek/basketball_analysis) · [Video walkthrough](https://youtu.be/xWpP0LjEUng)
- **Detector training.** The three notebooks show how the player and ball detection tasks differ from court-landmark prediction. [Player detection](training_notebooks/basketball_player_detection_training.ipynb) · [Ball detection](training_notebooks/basketball_ball_training.ipynb) · [Court landmarks](training_notebooks/basketball_court_keypoint_training.ipynb)
- **Court geometry.** The repository’s dimensions reference and diagram provide context for converting overhead positions to physical distances. [Court dimensions reference](https://www.thehoopsgeek.com/basketball-court-dimensions/) · [Local reference diagram](images/basketball-court-dimensions.png)
- **Jersey classification.** The team classifier loads this FashionCLIP checkpoint to compare cropped player images with jersey descriptions. [FashionCLIP model](https://huggingface.co/patrickjohncyh/fashion-clip)
