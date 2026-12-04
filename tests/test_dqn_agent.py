from contextlib import redirect_stderr
from io import StringIO
import random
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from scripts.dqn_agent import DQNAgent
from scripts.play_tiny_tarmac import (
    AIRPORTS,
    FEATURE_SIZE,
    build_game_settings,
    candidate_actions,
    choose_episode_settings,
    encode_candidate,
    parse_args,
    play_parallel_runs,
)


class DQNAgentTests(unittest.TestCase):
    def test_training_updates_network_weights(self):
        agent = DQNAgent(feature_size=4, hidden_size=4, seed=7)
        agent.batch_size = 1
        agent.online["w1"][:] = 0.1
        agent.online["b1"][:] = 1.0
        agent.online["w2"][:] = 0.1
        agent.online["b2"][:] = 1.0
        agent.online["w3"][:] = 0.1
        agent.target = {key: value.copy() for key, value in agent.online.items()}
        state = np.ones((2, 4), dtype=np.float32)
        before = agent.online["w1"].copy()

        agent.remember(state, 0, 5.0, state, False, 1.0)
        loss = agent.train_step()

        self.assertIsNotNone(loss)
        self.assertFalse(np.allclose(agent.online["w1"], before))

    def test_checkpoint_round_trip_preserves_q_values(self):
        agent = DQNAgent(feature_size=FEATURE_SIZE, seed=17)
        candidates = np.arange(3 * FEATURE_SIZE, dtype=np.float32).reshape(
            3, FEATURE_SIZE
        ) / 100.0
        expected = agent.q_values(candidates)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "agent.npz"
            agent.save(checkpoint)
            loaded = DQNAgent.load(checkpoint, seed=99)

        np.testing.assert_allclose(loaded.q_values(candidates), expected)
        self.assertAlmostEqual(loaded.epsilon, agent.epsilon, places=6)
        self.assertEqual(loaded.episodes, agent.episodes)

    def test_airport_can_be_random_or_fixed_and_seed_can_be_replayed(self):
        rng = random.Random(123)
        random_airport, fixed_seed = choose_episode_settings("random", 424242, rng)
        self.assertIn(random_airport, AIRPORTS)
        self.assertEqual(fixed_seed, 424242)

        airport, generated_seed = choose_episode_settings("chennai", None, rng)
        self.assertEqual(airport, "chennai")
        self.assertGreaterEqual(generated_seed, 1)

    def test_parallel_games_require_positive_count_and_headless_mode(self):
        self.assertEqual(parse_args(["-m", "3"]).parallel_games, 3)
        self.assertTrue(parse_args(["-m", "1", "--headed"]).headed)

        invalid_options = (
            ["-m", "0"],
            ["-m", "2", "--headed"],
        )
        for options in invalid_options:
            with self.subTest(options=options), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:
                    parse_args(options)
                self.assertEqual(error.exception.code, 2)

    def test_parallel_worker_settings_randomize_and_respect_overrides(self):
        rng = random.Random(42)
        settings = build_game_settings("random", 424242, None, None, 4, rng)

        self.assertEqual([game["seed"] for game in settings], [424242, 424243, 424244, 424245])
        for game in settings:
            self.assertIn(game["airport"], AIRPORTS)
            self.assertIn(game["speed"], (1, 2, 3, 4))
            self.assertGreaterEqual(game["poll_ms"], 20)
            self.assertLessEqual(game["poll_ms"], 100)

        fixed = build_game_settings(
            "queenstown",
            900,
            4,
            60,
            2,
            random.Random(8),
        )
        self.assertEqual(
            [(game["airport"], game["seed"], game["speed"], game["poll_ms"]) for game in fixed],
            [("queenstown", 900, 4, 60), ("queenstown", 901, 4, 60)],
        )

        single = build_game_settings("queenstown", None, None, None, 1, random.Random(3))
        self.assertEqual((single[0]["speed"], single[0]["poll_ms"]), (1, 100))

    def test_parallel_runs_train_one_shared_agent_across_games(self):
        class FakePage:
            def __init__(self, index):
                self.index = index
                self.read_count = 0

            def wait_for_timeout(self, timeout_ms):
                time.sleep(timeout_ms / 1000.0)

        pages = [FakePage(0), FakePage(1)]
        states = [
            [
                {"airportId": "queenstown", "t": 0.0, "over": None, "stats": {"score": 0}},
                {
                    "airportId": "queenstown",
                    "t": 1.0,
                    "over": {"cause": "test"},
                    "stats": {"score": 2},
                },
            ],
            [
                {"airportId": "tokyo", "t": 0.0, "over": None, "stats": {"score": 0}},
                {
                    "airportId": "tokyo",
                    "t": 1.0,
                    "over": {"cause": "test"},
                    "stats": {"score": 3},
                },
            ],
        ]

        def fake_snapshot(page):
            state = states[page.index][page.read_count]
            page.read_count += 1
            return state

        runs = [
            {
                "page": page,
                "airport": airport,
                "index": index,
                "last_decision_time": -0.5,
                "next_report": 30,
                "next_poll_at": 0.0,
                "poll_ms": 20,
                "pending": None,
            }
            for index, (page, airport) in enumerate(zip(pages, ("queenstown", "tokyo")))
        ]
        wait_action = {
            "type": "wait",
            "features": np.zeros(FEATURE_SIZE, dtype=np.float32),
            "prior": 0.0,
        }
        agent = DQNAgent(FEATURE_SIZE, seed=3)

        with (
            patch("scripts.play_tiny_tarmac.snapshot", side_effect=fake_snapshot),
            patch("scripts.play_tiny_tarmac.candidate_actions", return_value=[wait_action]),
        ):
            finals = play_parallel_runs(runs, agent)

        self.assertEqual([final["stats"]["score"] for final in finals], [2, 3])
        self.assertEqual(agent.decisions, 2)
        self.assertEqual(len(agent.memory), 2)

    def test_wait_action_has_fixed_finite_feature_vector(self):
        state = {
            "airportId": "chennai",
            "t": 0.0,
            "fogActive": False,
            "stats": {"score": 0, "peakTraffic": 0},
            "planes": [],
            "gates": [{"free": True}],
            "runways": [{"closed": False}],
            "holds": [],
        }
        action = {"type": "wait", "plane": None, "target": None}

        features = encode_candidate(state, action, reward_rate=6.0)

        self.assertEqual(features.shape, (FEATURE_SIZE,))
        self.assertTrue(np.all(np.isfinite(features)))

    def test_candidate_builder_masks_closed_runways_and_offers_approach_hold(self):
        plane = {
            "id": "p1",
            "code": "AA1",
            "state": "HOLDING",
            "cls": "small",
            "x": 400.0,
            "y": 500.0,
            "fuel": 80.0,
            "maxFuel": 85.0,
            "approachSpeed": 72.0,
            "climbSpeed": 105.0,
            "radius": 12.0,
            "emergency": False,
            "vip": False,
            "runwayId": None,
            "readySince": 0.0,
            "approachPhase": "fix",
            "taxiT": 0.0,
            "rollElapsed": 0.0,
            "takeoffStart": {"x": 0.0, "y": 0.0},
        }
        open_runway = {
            "id": "r1",
            "name": "09",
            "closed": False,
            "length": 300.0,
            "conflictsWith": [],
            "direction": {"x": 1.0, "y": 0.0},
            "threshold": {"x": 700.0, "y": 500.0},
            "rolloutEnd": {"x": 1000.0, "y": 500.0},
            "approachFix": {"x": 490.0, "y": 500.0},
        }
        closed_runway = {**open_runway, "id": "r2", "closed": True}
        state = {
            "airportId": "chennai",
            "t": 0.0,
            "fogActive": False,
            "stats": {"score": 0, "peakTraffic": 0},
            "planes": [plane],
            "gates": [{"free": True}],
            "runways": [open_runway, closed_runway],
            "holds": [],
        }

        actions = candidate_actions(state, reward_rate=6.0)
        land_runways = {
            action["target"]["id"] for action in actions if action["type"] == "land"
        }

        self.assertEqual(land_runways, {"r1"})

        approaching = {**plane, "state": "ON_APPROACH", "runwayId": "r1"}
        hold = {
            "id": "h1",
            "x": 400.0,
            "y": 300.0,
            "members": 1,
            "capacity": 3,
            "hasRoom": True,
        }
        state["planes"] = [approaching]
        state["holds"] = [hold]
        actions = candidate_actions(state, reward_rate=6.0)
        hold_actions = [action for action in actions if action["type"] == "hold"]

        self.assertEqual(
            [(action["plane"]["id"], action["target"]["id"]) for action in hold_actions],
            [("p1", "h1")],
        )

        for low_fuel in (10.0, 9.0):
            state["planes"] = [{**approaching, "fuel": low_fuel}]
            actions = candidate_actions(state, reward_rate=6.0)
            self.assertFalse(
                any(action["type"] == "hold" for action in actions),
                f"fuel={low_fuel}",
            )

        state["planes"] = [approaching]
        state["holds"] = [{**hold, "hasRoom": False}]
        actions = candidate_actions(state, reward_rate=6.0)
        self.assertFalse(any(action["type"] == "hold" for action in actions))


if __name__ == "__main__":
    unittest.main()
