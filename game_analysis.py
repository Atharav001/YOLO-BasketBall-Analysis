"""Temporal and geometric analysis, independent of detector batch boundaries."""
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np

from ball_aquisition import BallAquisitionDetector
from utils import get_center_of_bbox, get_foot_position


@dataclass
class Observation:
    index: int
    time: float
    frame: np.ndarray
    players: dict
    ball: object
    landmarks: list
    teams: dict
    cut: bool
    interpolated: bool = False


def bounded_balls(observations, gap):
    """Delay only a short missing interval. Never fill across camera cuts."""
    pending = deque()
    previous = None
    for obs in observations:
        if obs.cut or (previous and obs.time - previous.time > gap):
            yield from pending
            pending.clear()
            previous = None
        if obs.ball is not None and previous:
            dt = obs.time - previous.time
            heights = [p['bbox'][3] - p['bbox'][1] for p in obs.players.values()]
            scale = np.median(heights) if heights else obs.frame.shape[0] / 5
            delta = np.subtract(get_center_of_bbox(obs.ball), get_center_of_bbox(previous.ball))
            if np.linalg.norm(delta) > scale * (0.35 + 8 * dt):
                obs.ball = None
        if obs.ball is None and previous:
            pending.append(obs)
            continue
        if previous and pending:
            for missing in pending:
                ratio = (missing.time - previous.time) / (obs.time - previous.time)
                missing.interpolated = True
                missing.ball = np.add(previous.ball, ratio * np.subtract(obs.ball, previous.ball)).tolist()
                yield missing
            pending.clear()
        yield obs
        previous = obs if obs.ball is not None else None
    yield from pending


def project(layout, landmarks, players):
    """Fit in tactical pixels and report inlier support and spatial coverage."""
    points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    quality = dict(valid=False, inliers=0, coverage=0.0, error_px=None)
    if len(points) != len(layout.key_points):
        return {}, quality
    valid = np.isfinite(points).all(axis=1) & (points > 0).all(axis=1)
    source = points[valid]
    target = np.float32(layout.key_points)[valid]
    if len(source) < 4:
        return {}, quality
    matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, 3.0)
    if matrix is None:
        return {}, quality
    keep = mask.ravel().astype(bool)
    if keep.sum() < 4:
        return {}, quality
    fitted = cv2.perspectiveTransform(source[keep, None], matrix)[:, 0]
    error = float(np.linalg.norm(fitted - target[keep], axis=1).mean())
    coverage = cv2.contourArea(cv2.convexHull(target[keep])) / (layout.width * layout.height)
    quality.update(inliers=int(keep.sum()), coverage=coverage, error_px=error,
                   valid=bool(keep.mean() >= .6 and coverage >= .05 and error <= 3))
    positions = {}
    if quality['valid'] and players:
        feet = np.float32([get_foot_position(p['bbox']) for p in players.values()])
        mapped = cv2.perspectiveTransform(feet[:, None], matrix)[:, 0]
        for player, (x, y) in zip(players, mapped):
            if 0 <= x <= layout.width and 0 <= y <= layout.height:
                positions[player] = (float(x), float(y))
    return positions, quality


class GameState:
    def __init__(self, layout):
        self.layout = layout
        self.geometry = BallAquisitionDetector()
        self.control = Counter()
        self.events = Counter()
        self.totals = Counter()
        self.reset_shot()

    def reset_shot(self):
        self.candidate = self.last_holder = -1
        self.last_team = 0
        self.since = self.last_seen = 0
        self.previous = {}
        self.previous_time = None
        self.motion_windows = {}

    def possession(self, obs):
        candidate = -1
        if obs.ball is not None and obs.players:
            heights = [p['bbox'][3] - p['bbox'][1] for p in obs.players.values()]
            self.geometry.possession_threshold = .35 * np.median(heights)
            candidate = self.geometry.find_best_candidate_for_possession(
                get_center_of_bbox(obs.ball), obs.players, obs.ball)
        if candidate != self.candidate:
            self.candidate, self.since = candidate, obs.time
        holder = candidate if obs.time - self.since >= .32 else -1
        team = obs.teams.get(holder, 0)
        event = None
        if obs.ball is None or (holder != -1 and not team):
            self.last_holder = -1
        if team and holder != -1:
            if self.last_holder not in (-1, holder) and obs.time - self.last_seen <= .65:
                kind = 'pass' if self.last_team == team else 'interception'
                self.events[kind, team] += 1
                event = dict(kind=kind, team=team, sender=self.last_holder, receiver=holder)
            self.last_holder, self.last_team, self.last_seen = holder, team, obs.time
        self.control[team] += 1
        return holder, event

    def motion(self, positions, time):
        speeds = {}
        dt = time - self.previous_time if self.previous_time is not None else 0
        scale = [self.layout.actual_width_in_meters / self.layout.width,
                 self.layout.actual_height_in_meters / self.layout.height]
        windows = {}
        for player in positions.keys() & self.previous.keys():
            if 0 < dt <= .25:
                delta = np.subtract(positions[player], self.previous[player]) * scale
                distance = float(np.linalg.norm(delta))
                self.totals[player] += distance
                window = self.motion_windows.get(player, deque())
                window.append((self.previous_time, dt, distance))
                while len(window) > 1 and time - window[0][0] > .5:
                    window.popleft()
                speeds[player] = 3.6 * sum(d for _, _, d in window) / sum(t for _, t, _ in window)
                windows[player] = window
        self.motion_windows = windows
        self.previous, self.previous_time = positions, time
        return speeds
