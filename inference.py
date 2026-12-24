"""Batch detector inference with frame-ordered tracking and jersey voting."""
from collections import deque
from itertools import islice
from pathlib import Path
from importlib.metadata import version

import cv2
import numpy as np
import supervision as sv
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from ultralytics import YOLO

from analysis_cache import StageCache, file_digest
from configs import PLAYER_DETECTOR_PATH, BALL_DETECTOR_PATH, COURT_KEYPOINT_DETECTOR_PATH
from game_analysis import Observation
from team_assigner import TeamAssigner


class Detectors:
    def __init__(self, args, clip):
        paths = dict(player=PLAYER_DETECTOR_PATH, ball=BALL_DETECTOR_PATH,
                     court=COURT_KEYPOINT_DETECTOR_PATH)
        self.paths = paths
        self.models = {}
        self.caches = {}
        for name, path in paths.items():
            with open(path, 'rb') as stream:
                if stream.read(32).startswith(b'version https://git-lfs'):
                    raise ValueError(f'{path} is a Git LFS pointer. Run git lfs pull.')
            settings = dict(clip=clip, weights=file_digest(path), version=3 if name == "court" else 2,
                            batch=args.batch_size, confidence=.5, ultralytics=version('ultralytics'))
            self.caches[name] = StageCache(args.stub_path, name, settings, args.refresh_cache)

    def predict(self, name, frames):
        if name not in self.models:
            self.models[name] = YOLO(self.paths[name])
        output = []
        for result in self.models[name].predict(frames, conf=.5, verbose=False):
            if name == 'court':
                keypoints = result.keypoints
                if keypoints is None or not len(keypoints.xy):
                    output.append([])
                    continue
                xy = keypoints.xy[0].detach().cpu().numpy().copy()
                if keypoints.conf is not None:
                    xy[keypoints.conf[0].detach().cpu().numpy() < .5] = 0
                output.append(xy.tolist())
                continue
            label = 'Player' if name == 'player' else 'Ball'
            rows = [row for row in result.boxes.data.tolist() if result.names[int(row[-1])] == label]
            if name == 'ball':
                best = max(rows, key=lambda row: row[4], default=None)
                output.append(best[:4] if best else None)
            else:
                output.append([row[:5] for row in rows])
        return output


class Jerseys:
    def __init__(self, args, clip, detector_cache):
        self.palette = None
        if args.team_method == 'color':
            self.palette = cv2.cvtColor(np.uint8([args.team_colors]), cv2.COLOR_BGR2LAB)[0].astype(float)
            settings = dict(clip=clip, upstream=detector_cache.path.name, colors=args.team_colors, version=1)
            self.cache = StageCache(args.stub_path, 'jerseys', settings, args.refresh_cache)
            self.votes = {}
            return
        model = 'patrickjohncyh/fashion-clip'
        try:
            snapshot = snapshot_download(model, local_files_only=True)
        except OSError:
            snapshot = snapshot_download(model, allow_patterns=['*.json', '*.txt', 'pytorch_model.bin'])
        self.snapshot = snapshot
        self.model_name = model
        self.assigner = TeamAssigner(*args.team_prompts)
        settings = dict(clip=clip, upstream=detector_cache.path.name, snapshot=snapshot.split('/')[-1],
                        prompts=args.team_prompts, version=1, transformers=version('transformers'))
        self.cache = StageCache(args.stub_path, 'jerseys', settings, args.refresh_cache)
        self.votes = {}

    @torch.inference_mode()
    def score(self, crop):
        if self.palette is not None:
            h, w = crop.shape[:2]
            torso = crop[h//5:h//2, w//4:3*w//4]
            pixels = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3)
            distances = np.linalg.norm(self.palette - np.median(pixels, axis=0), axis=1)
            return float(distances[1] / max(distances.sum(), 1))
        if not hasattr(self.assigner, 'model'):
            snapshot = Path(self.snapshot)
            if not (snapshot / "pytorch_model.bin").is_file() or not (snapshot / "preprocessor_config.json").is_file():
                self.snapshot = snapshot_download(self.model_name, revision=snapshot.name,
                                                  allow_patterns=["*.json", "*.txt", "pytorch_model.bin"])
            self.assigner.load_model(self.snapshot)
            self.assigner.model.eval()
        image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        prompts = [self.assigner.team_1_class_name, self.assigner.team_2_class_name]
        inputs = self.assigner.processor(text=prompts, images=image, return_tensors='pt', padding=True)
        return self.assigner.model(**inputs).logits_per_image.softmax(1)[0, 0].item()

    def classify(self, index, time, frame, tracks):
        result = {}
        for player, track in tracks.items():
            scores, last = self.votes.get(player, (deque(maxlen=5), -1))
            if time - last >= .16:
                x1, y1, x2, y2 = np.maximum(track['bbox'], 0).astype(int)
                crop = frame[y1:y2, x1:x2]
                if crop.shape[0] >= 20 and crop.shape[1] >= 8 and crop.std() >= 8:
                    key = f'{index}-{x1}-{y1}-{x2}-{y2}'
                    scores.append(self.cache.get(key, lambda: self.score(crop)))
                    last = time
            self.votes[player] = (scores, last)
            if len(scores) >= 3:
                mean = np.mean(scores)
                if abs(mean - .5) >= .10:
                    result[player] = 1 if mean > .5 else 2
        return result


def observations(decoded, detectors, jerseys, batch_size, fps):
    tracker = sv.ByteTrack(frame_rate=max(1, round(fps)))
    previous = None
    offset = largest = 0
    while True:
        batch = list(islice(decoded, batch_size))
        if not batch:
            break
        frames = [item[2] for item in batch]
        results = {}
        for name, cache in detectors.caches.items():
            results[name] = cache.get(batch[0][0], lambda: detectors.predict(name, frames))
        for i, (index, time, frame) in enumerate(batch):
            small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
            cut = previous is not None and bool(cv2.absdiff(previous, small).mean() > 45)
            previous = small
            if cut:
                tracker = sv.ByteTrack(frame_rate=max(1, round(fps)))
                offset = largest
                jerseys.votes.clear()
            rows = np.float32(results['player'][i]).reshape(-1, 5)
            boxes = sv.Detections(xyxy=rows[:, :4], confidence=rows[:, 4], class_id=np.zeros(len(rows), int))
            tracked = tracker.update_with_detections(boxes)
            players = {offset + int(pid): {'bbox': box.tolist()}
                       for pid, box in zip(tracked.tracker_id, tracked.xyxy)}
            if players:
                largest = max(largest, max(players))
            teams = jerseys.classify(index, time, frame, players)
            yield Observation(index, time, frame, players, results['ball'][i],
                              results['court'][i], teams, cut)
