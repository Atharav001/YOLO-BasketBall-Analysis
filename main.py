import argparse
import json
import math
import os
from collections import Counter
from contextlib import ExitStack
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from analysis_cache import file_digest
from configs import OUTPUT_VIDEO_PATH, STUBS_DEFAULT_PATH
from drawers.utils import draw_ellipse, draw_traingle
from game_analysis import GameState, bounded_balls, project
from inference import Detectors, Jerseys, observations
from tactical_view_converter import TacticalViewConverter


def color(value):
    try:
        rgb = bytes.fromhex(value.lstrip('#'))
        if len(rgb) == 3:
            return tuple(reversed(rgb))
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('Use a six-digit RGB hex color.')


def parse_args():
    parser = argparse.ArgumentParser(description='Track a basketball game and export timestamped statistics.')
    parser.add_argument('input_video', type=Path)
    parser.add_argument('--output_video', type=Path, default=Path(OUTPUT_VIDEO_PATH))
    parser.add_argument('--stub_path', default=STUBS_DEFAULT_PATH)
    parser.add_argument('--refresh-cache', action='store_true')
    parser.add_argument('--team-method', choices=['clip', 'color'], default='clip',
                        help='Use FashionCLIP prompts or offline torso-color matching')
    parser.add_argument('--team-prompts', nargs=2, default=['white shirt', 'dark blue shirt'])
    parser.add_argument('--team-colors', nargs=2, type=color, default=[color('eef5ff'), color('000080')])
    parser.add_argument('--court-meters', nargs=2, type=float, default=[28., 15.], metavar=('LENGTH', 'WIDTH'))
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--ball-gap', type=float, default=.25, help='Maximum interpolation interval in seconds')
    args = parser.parse_args()
    if (args.batch_size < 1 or not 0 <= args.ball_gap <= 2 or
            not all(math.isfinite(n) for n in args.court_meters) or
            args.court_meters[0] <= 11.58 or args.court_meters[1] <= 14.1):
        parser.error('Check batch size, ball gap (0–2 s), and dimensions against the supported court landmarks.')
    return args


def decode(cap, fps):
    index, first, last = 0, None, -1
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if first is None:
            first = timestamp if math.isfinite(timestamp) else 0
        timestamp -= first
        if not math.isfinite(timestamp) or timestamp <= last:
            timestamp = last + 1 / fps if index else 0
        yield index, timestamp, frame
        index, last = index + 1, timestamp


def annotate(obs, layout, court, colors, positions, quality, speeds, state, holder):
    frame = obs.frame.copy()
    height, width = frame.shape[:2]
    for x, y in obs.landmarks:
        if x > 0 and y > 0:
            cv2.circle(frame, (int(x), int(y)), 3, (50, 160, 255), -1)
    inset = court.copy()
    for player, track in obs.players.items():
        team = obs.teams.get(player)
        ink = colors[team - 1] if team else (150, 150, 150)
        box = track['bbox']
        draw_ellipse(frame, box, ink, player)
        if player == holder:
            draw_traingle(frame, box, (0, 0, 255))
        if player in speeds:
            cv2.putText(frame, f'{speeds[player]:.1f} km/h  {state.totals[player]:.1f} m',
                        (int(box[0]), int(box[3])+18), 0, .5, ink, 2)
        if player in positions:
            point = tuple(map(int, positions[player]))
            cv2.circle(inset, point, 5, ink, -1)
            if player == holder:
                cv2.circle(inset, point, 7, (0, 0, 255), 2)
    if obs.ball is not None:
        draw_traingle(frame, obs.ball, (0, 255, 0))
    w = max(1, min(layout.width, width // 3))
    h = max(1, min(height // 3, round(w * layout.height / layout.width)))
    frame[:h, :w] = cv2.resize(inset, (w, h))
    label = 'court OK' if quality['valid'] else 'court uncertain'
    lines = [f'Frame {obs.index}   {obs.time:.2f}s   {label}']
    for team in (1, 2):
        control = 100 * state.control[team] / (obs.index + 1)
        lines.append(f"T{team}  control {control:.0f}%  passes {state.events['pass',team]}  interceptions {state.events['interception',team]}")
    for i, line in enumerate(lines):
        origin = (5, height - (2-i)*20 - 8)
        cv2.putText(frame, line, origin, 0, .5, (0, 0, 0), 3)
        cv2.putText(frame, line, origin, 0, .5, (255, 255, 255), 1)
    return frame


def run(args):
    output = args.output_video
    codecs = {'.avi': 'XVID', '.mp4': 'mp4v'}
    codec = codecs.get(output.suffix.lower())
    report = output.with_suffix('.jsonl')
    if not codec or args.input_video.resolve() in (output.resolve(), report.resolve()):
        raise ValueError('Choose a separate .avi or .mp4 output path.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(args.input_video))
        stack.callback(cap.release)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f'Cannot open video or read its frame rate: {args.input_video}')
        decoded = decode(cap, fps)
        first = next(decoded, None)
        if first is None:
            raise ValueError('Input contains no decodable video frames.')
        decoded = chain([first], decoded)
        temp = Path(stack.enter_context(TemporaryDirectory(dir=output.parent)))
        h, w = first[2].shape[:2]
        writer = cv2.VideoWriter(str(temp / output.name), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        stack.callback(writer.release)
        if not writer.isOpened():
            raise ValueError(f'Cannot open {codec} writer for {output}')
        layout = TacticalViewConverter('images/basketball_court.png', *args.court_meters)
        image = cv2.imread(layout.court_image_path)
        if image is None:
            raise ValueError('Cannot read tactical court image. Run from the repository root.')
        court = cv2.resize(image, (layout.width, layout.height))
        clip = file_digest(args.input_video)
        detectors = Detectors(args, clip)
        jerseys = Jerseys(args, clip, detectors.caches['player'])
        stream = observations(decoded, detectors, jerseys, args.batch_size, fps)
        state, coverage = GameState(layout), Counter()
        previous_frame = None
        written = 0
        with (temp / report.name).open('w') as log:
            for obs in bounded_balls(stream, args.ball_gap):
                if obs.cut:
                    state.reset_shot()
                positions, quality = project(layout, obs.landmarks, obs.players)
                speeds = state.motion(positions, obs.time)
                holder, event = state.possession(obs)
                frame = annotate(obs, layout, court, args.team_colors, positions, quality, speeds, state, holder)
                # Sample the source timeline on the constant-rate encoder's clock.
                target = round(obs.time * fps)
                while previous_frame is not None and written < target:
                    writer.write(previous_frame)
                    written += 1
                previous_frame = frame
                coverage.update(frames=1, calibrated=int(quality['valid']), tracked=int(bool(obs.players)),
                                ball=int(obs.ball is not None), identified=len(obs.teams), player_boxes=len(obs.players))
                record = dict(frame=obs.index, seconds=obs.time, cut=obs.cut, holder=holder,
                              teams=obs.teams, players=obs.players, ball_box=obs.ball, ball_interpolated=obs.interpolated,
                              projection=quality, positions=positions, speed_kmh=speeds, event=event)
                log.write(json.dumps(record) + '\n')
            writer.write(previous_frame)
            summary = dict(coverage=coverage, calibrated_fraction=coverage['calibrated']/coverage['frames'],
                           distance_m=state.totals, encoded_frames=written+1)
            log.write(json.dumps(dict(summary=summary)) + '\n')
        writer.release()
        if not (temp / output.name).stat().st_size:
            raise OSError('Encoder produced an empty video.')
        os.replace(temp / report.name, report)
        os.replace(temp / output.name, output)
        print(f'{output} and {report}: {coverage["frames"]} source frames, {summary["calibrated_fraction"]:.1%} calibrated.')
        for name, cache in {**detectors.caches, 'jerseys': jerseys.cache}.items():
            print(f'{name}: {cache.hits} reused, {cache.misses} computed')


if __name__ == '__main__':
    run(parse_args())
