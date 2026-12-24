import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analysis_cache import StageCache
from game_analysis import GameState, Observation, bounded_balls, project
from tactical_view_converter import TacticalViewConverter


def observation(frame, x=None, cut=False):
    return Observation(frame, frame / 30, np.zeros((64, 96, 3), np.uint8),
                       {}, [x, 5, x+2, 7] if x is not None else None, [], {}, cut)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.layout = TacticalViewConverter('unused')

    def test_short_gap_and_cut(self):
        samples = [observation(0, 2), observation(1), observation(2, 4),
                   observation(3), observation(4, 8, cut=True), observation(20)]
        result = list(bounded_balls(samples, .25))
        self.assertEqual(result[1].ball[0], 3)
        self.assertIsNone(result[3].ball)
        self.assertIsNone(result[-1].ball)

    def test_metric_scale_and_time(self):
        state = GameState(self.layout)
        state.motion({1: (0, 0)}, 0)
        self.assertAlmostEqual(state.motion({1: (30, 0)}, .2)[1], 50.4)
        self.assertAlmostEqual(state.totals[1], 2.8)
        state.motion({}, .3)
        self.assertEqual(state.motion({1: (80, 0)}, .4), {})

    def test_calibration(self):
        image_points = np.float32(self.layout.key_points) * 2 + 10
        positions, quality = project(self.layout, image_points, {7: {'bbox': [90, 50, 130, 110]}})
        self.assertTrue(quality['valid'])
        np.testing.assert_allclose(positions[7], [50, 50], atol=.01)
        self.assertFalse(project(self.layout, [], {})[1]['valid'])

    def test_known_handoffs_at_two_frame_rates(self):
        for fps in (25, 60):
            state = GameState(self.layout)
            events = []
            for index in range(3*fps):
                player = index // fps + 1
                team = 2 if player == 3 else 1
                obs = SimpleNamespace(time=index/fps, players={player: {'bbox': [1,1,20,50]}},
                                      teams={player: team}, ball=[8,10,12,14])
                _, event = state.possession(obs)
                if event:
                    events.append(event['kind'])
            self.assertEqual(events, ['pass', 'interception'])
            state.reset_shot()
            self.assertEqual(state.last_holder, -1)

    def test_missing_ball_breaks_event_chain(self):
        state = GameState(self.layout)
        events = []
        for frame in range(45):
            player = 1 if frame < 15 else 2
            obs = SimpleNamespace(time=frame/30, players={player: {'bbox': [1, 1, 20, 50]}},
                                  teams={player: player}, ball=None if frame == 15 else [8, 10, 12, 14])
            _, event = state.possession(obs)
            if event:
                events.append(event)
        self.assertFalse(events)

    def test_cache_identity_and_refresh(self):
        with tempfile.TemporaryDirectory() as root:
            def cache(clip, refresh=False):
                return StageCache(Path(root), 'ball', {'clip': clip}, refresh)
            self.assertEqual(cache('first').get(0, lambda: 5), 5)
            self.assertEqual(cache('first').get(0, lambda: 9), 5)
            self.assertEqual(cache('second').get(0, lambda: 9), 9)
            self.assertEqual(cache('first', True).get(0, lambda: 8), 8)
