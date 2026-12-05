import unittest

from scripts.play_tiny_tarmac import (
    PlaywrightTimeoutError,
    configure_parallel_game,
    format_game_hook_timeout,
    runway_slot_is_safe,
    set_game_speed,
)


class FakeKeyboard:
    def __init__(self, page):
        self.page = page
        self.presses = 0

    def press(self, key):
        self.page.assertEqual(key, "f")
        self.presses += 1


class FakeSpeedPage:
    def __init__(self, test_case, fail_at=None):
        self.test_case = test_case
        self.speed = 1
        self.fail_at = fail_at
        self.keyboard = FakeKeyboard(self)
        self.waited_for = []

    def assertEqual(self, first, second):
        self.test_case.assertEqual(first, second)

    def wait_for_function(self, _expression, *, arg, timeout):
        self.test_case.assertEqual(timeout, 5_000)
        self.waited_for.append(arg)
        if arg == self.fail_at:
            raise PlaywrightTimeoutError("timed out")
        self.speed = arg

    def evaluate(self, _expression):
        return self.speed


class GameSpeedTests(unittest.TestCase):
    def test_waits_for_each_increment_to_reach_requested_speed(self):
        page = FakeSpeedPage(self)

        set_game_speed(page, 4)

        self.assertEqual(page.waited_for, [2, 3, 4])
        self.assertEqual(page.keyboard.presses, 3)
        self.assertEqual(page.speed, 4)

    def test_raises_with_actual_speed_when_increment_times_out(self):
        page = FakeSpeedPage(self, fail_at=3)

        with self.assertRaisesRegex(
            RuntimeError, r"Could not set game speed to 3x \(actual: 2x\)"
        ):
            set_game_speed(page, 4)

        self.assertEqual(page.keyboard.presses, 2)


class ParallelGameConfigurationTests(unittest.TestCase):
    def test_sets_exact_speed_and_pauses_before_parallel_launch(self):
        class FakePage:
            def __init__(self):
                self.scene = {"speed": 1, "paused": False}

            def evaluate(self, expression, speed=None):
                if speed is not None:
                    self.scene["speed"] = speed
                    self.scene["paused"] = True
                    return
                return self.scene["speed"]

        page = FakePage()
        configure_parallel_game(page, 4)

        self.assertEqual(page.scene, {"speed": 4, "paused": True})

    def test_reports_when_requested_speed_cannot_be_set(self):
        class FakePage:
            def evaluate(self, _expression, _speed=None):
                return 2

        with self.assertRaisesRegex(
            RuntimeError, r"Could not configure parallel game speed to 4x \(actual: 2x\)"
        ):
            configure_parallel_game(FakePage(), 4)


class GameHookTimeoutTests(unittest.TestCase):
    def test_timeout_message_includes_game_identity_page_state_and_browser_events(self):
        message = format_game_hook_timeout(
            8,
            10,
            "losangeles",
            12345,
            '{"canvasCount": 1, "hasSimulationHook": false}',
            ["page crashed", "request failed: /src/main.ts (net::ERR_ABORTED)"],
        )

        self.assertIn("game 8/10 (losangeles, seed 12345)", message)
        self.assertIn('"hasSimulationHook": false', message)
        self.assertIn("page crashed", message)
        self.assertIn("request failed: /src/main.ts", message)

    def test_timeout_message_says_when_no_browser_failures_were_observed(self):
        message = format_game_hook_timeout(
            3,
            10,
            "chennai",
            987,
            '{"readyState": "complete"}',
            [],
        )

        self.assertIn("No browser page errors, crashes, or failed requests", message)


def make_runway(runway_id, y, conflicts=None):
    return {
        "id": runway_id,
        "name": runway_id,
        "closed": False,
        "length": 300,
        "conflictsWith": conflicts or [],
        "direction": {"x": 1.0, "y": 0.0},
        "threshold": {"x": 700.0, "y": float(y)},
        "approachFix": {"x": 490.0, "y": float(y)},
        "rolloutEnd": {"x": 1000.0, "y": float(y)},
    }


def make_plane(plane_id, state, x, y, runway_id=None, phase="fix"):
    return {
        "id": plane_id,
        "code": plane_id,
        "state": state,
        "cls": "small",
        "x": float(x),
        "y": float(y),
        "fuel": 80.0,
        "approachSpeed": 70.0,
        "climbSpeed": 100.0,
        "radius": 12.0,
        "emergency": False,
        "vip": False,
        "runwayId": runway_id,
        "readySince": 0.0,
        "approachPhase": phase,
        "taxiT": 0.0,
        "rollElapsed": 0.0,
        "takeoffStart": {"x": 700.0, "y": float(y)},
    }


class RunwaySchedulingTests(unittest.TestCase):
    def test_same_runway_queue_requires_safe_arrival_spacing(self):
        runway = make_runway("r1", 500)
        active = make_plane("active", "ON_APPROACH", -700, 500, "r1")
        spaced = make_plane("spaced", "HOLDING", -2030, 500)
        too_close = make_plane("too-close", "HOLDING", -1050, 500)

        self.assertTrue(
            runway_slot_is_safe(
                {"fogActive": False, "planes": [active, spaced], "runways": [runway]},
                spaced,
                runway,
                "land",
            )
        )
        self.assertFalse(
            runway_slot_is_safe(
                {"fogActive": False, "planes": [active, too_close], "runways": [runway]},
                too_close,
                runway,
                "land",
            )
        )

    def test_independent_runway_remains_available_during_other_approach(self):
        first = make_runway("r1", 250)
        second = make_runway("r2", 750)
        active = make_plane("active", "ON_APPROACH", -700, 250, "r1")
        waiting = make_plane("waiting", "HOLDING", 200, 750)
        state = {
            "fogActive": False,
            "planes": [active, waiting],
            "runways": [first, second],
        }

        self.assertTrue(runway_slot_is_safe(state, waiting, second, "land"))

    def test_parallel_approach_paths_with_insufficient_clearance_are_rejected(self):
        first = make_runway("r1", 250)
        second = make_runway("r2", 330)
        active = make_plane("active", "ON_APPROACH", -700, 250, "r1")
        waiting = make_plane("waiting", "HOLDING", -700, 330)
        state = {
            "fogActive": False,
            "planes": [active, waiting],
            "runways": [first, second],
        }

        self.assertFalse(runway_slot_is_safe(state, waiting, second, "land"))

    def test_crossing_runway_is_blocked_during_landing_roll(self):
        first = make_runway("r1", 250, ["r2"])
        second = {
            "id": "r2",
            "name": "r2",
            "closed": False,
            "length": 300,
            "conflictsWith": ["r1"],
            "direction": {"x": 0.7071, "y": 0.7071},
            "threshold": {"x": 700.0, "y": 250.0},
            "approachFix": {"x": 551.5, "y": 101.5},
            "rolloutEnd": {"x": 848.5, "y": 398.5},
        }
        active = make_plane("active", "LANDING", 700, 250, "r1")
        waiting = make_plane("waiting", "HOLDING", 551.5, 101.5)
        state = {
            "fogActive": False,
            "planes": [active, waiting],
            "runways": [first, second],
        }

        self.assertFalse(runway_slot_is_safe(state, waiting, second, "land"))

    def test_takeoff_clearance_blocks_arrival_until_the_runway_roll_clears(self):
        runway = make_runway("r1", 500)
        departing = make_plane("departing", "TAKEOFF", 700, 500, "r1")
        arriving_soon = make_plane("soon", "HOLDING", 490, 500)
        arriving_later = make_plane("later", "HOLDING", 0, 500)

        def safe_for(plane):
            return runway_slot_is_safe(
                {
                    "fogActive": False,
                    "planes": [departing, plane],
                    "runways": [runway],
                },
                plane,
                runway,
                "land",
            )

        self.assertFalse(safe_for(arriving_soon))
        self.assertTrue(safe_for(arriving_later))


if __name__ == "__main__":
    unittest.main()
