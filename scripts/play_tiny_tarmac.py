#!/usr/bin/env python3
"""Play one local Tiny Tarmac run using the development simulation hook."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from urllib.parse import urlencode, urlsplit

try:
    import numpy as np
except ImportError as error:
    raise SystemExit(
        "NumPy is required. Install the Python dependencies with "
        "`python -m pip install -r requirements.txt`."
    ) from error

try:
    from .dqn_agent import DQNAgent
except ImportError:
    from dqn_agent import DQNAgent

try:
    from playwright.sync_api import (
        Error as PlaywrightError,
        TimeoutError as PlaywrightTimeoutError,
        sync_playwright,
    )
except ImportError as error:
    raise SystemExit(
        "Playwright is required. Install it with `python -m pip install playwright` "
        "and `python -m playwright install chromium`."
    ) from error


LOCAL_BASE_URL = "http://localhost:5199"
SCORE_ENDPOINT_PATH = "/api/scores"
APPROACH_DISTANCE = 210
ARRIVAL_FUEL_PRIORITY = 45
HOLD_FUEL_FLOOR = 10.0
TAXI_TIME = 2.6
LANDING_ROLL_TIME = 2.3
LANDING_HEADWAY = 12.0
CONFLICT_HEADWAY = 12.0
SAME_RUNWAY_MIXED_GAP = 4.0
CROSSING_RUNWAY_MIXED_GAP = 8.0
RUNWAY_CLEAR_BUFFER = 4.0
AIRSPACE_CLEARANCE = 75.0
AIRSPACE_TIME_GAP = 8.0
OUTBOUND_CLEAR_DISTANCE = 180.0
DECISION_INTERVAL = 0.5
FEATURE_SIZE = 56
SCORE_RATE_REWARD_REFERENCE = 10.0
TOTAL_SCORE_REWARD_REFERENCE = 100.0
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "tiny_tarmac_dqn.npz"
AIRPORTS = (
    "queenstown",
    "santorini",
    "marrakesh",
    "manchester",
    "chennai",
    "rio",
    "sydney",
    "tokyo",
    "dubai",
    "losangeles",
)

FLIGHT_STATES = {"INBOUND", "ORBITING", "HOLDING"}
RUNWAY_USE_STATES = {
    "ON_APPROACH",
    "LANDING",
    "TAXI_OUT",
    "TAKEOFF",
    "OUTBOUND",
}

SNAPSHOT_JS = """(approachDistance) => {
  const sim = window.__sim;
  if (!sim) return null;
  return {
    airportId: sim.airport.id,
    t: sim.t,
    over: sim.over,
    fogActive: sim.fogActive,
    stats: {
      score: sim.scoring.score,
      landings: sim.scoring.landings,
      departures: sim.scoring.departures,
      cancellations: sim.scoring.cancellations,
      goArounds: sim.scoring.goArounds,
      peakTraffic: sim.scoring.peakTraffic
    },
    planes: sim.planes.map((plane) => ({
      id: plane.id,
      code: plane.code,
      state: plane.state,
      cls: plane.cls,
      x: plane.pos.x,
      y: plane.pos.y,
      fuel: plane.fuel,
      maxFuel: plane.maxFuel,
      approachSpeed: plane.p.approach,
      climbSpeed: plane.p.climb,
      radius: plane.p.radius,
      emergency: plane.emergency,
      vip: plane.vip,
      runwayId: plane.runwayId,
      readySince: plane.readySince,
      approachPhase: plane.approachPhase,
      taxiT: plane.taxiT,
      rollElapsed: plane.rollElapsed,
      takeoffStart: plane.takeoffStart
    })),
    runways: sim.runways.map((runway) => {
      const direction = runway.dir();
      const threshold = runway.threshold();
      return {
        id: runway.id,
        name: runway.name(),
        closed: runway.isClosed(sim.t),
        length: runway.def.length,
        conflictsWith: runway.def.conflictsWith || [],
        direction,
        threshold,
        rolloutEnd: runway.rolloutEnd(),
        approachFix: {
          x: threshold.x - direction.x * approachDistance,
          y: threshold.y - direction.y * approachDistance
        }
      };
    }),
    gates: sim.gates.map((gate) => ({ id: gate.id, free: gate.free })),
    holds: sim.holds.map((hold) => ({
      id: hold.id,
      x: hold.def.x,
      y: hold.def.y,
      members: hold.members.length,
      capacity: hold.def.capacity,
      hasRoom: hold.hasRoom
    }))
  };
}"""

COMMAND_JS = """({method, planeId, targetId}) => {
  const sim = window.__sim;
  if (!sim) throw new Error("The development simulation hook is unavailable.");
  if (!["commandLand", "commandTakeoff", "commandHold"].includes(method)) {
    throw new Error(`Unsupported bot command: ${method}`);
  }
  return sim[method](planeId, targetId);
}"""


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or evaluate the Tiny Tarmac DQN on local game episode(s)."
    )
    parser.add_argument(
        "-a",
        "--airport",
        choices=("random", *AIRPORTS),
        default="random",
        help="airport for this game (default: choose randomly)",
    )
    parser.add_argument(
        "-H",
        "--headed",
        action="store_true",
        help="show a maximized Chromium window while the bot plays",
    )
    parser.add_argument(
        "-s",
        "--speed",
        type=int,
        choices=(1, 2, 3, 4),
        help="in-game speed from 1x to 4x (single-game default: 1x; parallel: random)",
    )
    parser.add_argument(
        "-p",
        "--poll-ms",
        type=int,
        help="poll interval in milliseconds (single-game default: 100; parallel: random 20-100)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="fixed traffic seed for repeatable evaluation (default: random)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"checkpoint to load/save (default: {DEFAULT_WEIGHTS})",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="ignore existing checkpoint weights and start with a new model",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="evaluate a checkpoint greedily on a fixed airport and seed without training",
    )
    parser.add_argument(
        "-m",
        "--parallel-games",
        type=int,
        default=1,
        metavar="N",
        help="run N games concurrently in headless mode (default: 1)",
    )
    args = parser.parse_args(argv)
    if args.poll_ms is not None and args.poll_ms < 20:
        parser.error("--poll-ms must be at least 20")
    if args.parallel_games < 1:
        parser.error("--parallel-games must be at least 1")
    if args.parallel_games > 1 and args.headed:
        parser.error("--parallel-games greater than 1 is headless-only; remove --headed")
    if args.eval and (args.airport == "random" or args.seed is None):
        parser.error("--eval requires an explicit --airport and --seed")
    if args.eval and (args.parallel_games > 1 or args.fresh):
        parser.error("--eval cannot be combined with --parallel-games or --fresh")
    return args


def replay_path_for(weights_path: Path) -> Path:
    weights_path = Path(weights_path)
    return weights_path.with_name(f"{weights_path.stem}.replay.npz")


def should_persist_replay(parallel_games: int) -> bool:
    return parallel_games > 1


def episode_reward_potential(score: float, elapsed_seconds: float) -> float:
    if elapsed_seconds < 0:
        raise ValueError("elapsed_seconds cannot be negative.")
    score_rate = score * 60.0 / elapsed_seconds if elapsed_seconds > 0 else 0.0
    return 0.5 * (
        score_rate / SCORE_RATE_REWARD_REFERENCE
    ) + 0.5 * (score / TOTAL_SCORE_REWARD_REFERENCE)


def choose_episode_settings(airport_option: str, seed_option: int | None, rng=None) -> tuple[str, int]:
    chooser = rng or random.SystemRandom()
    if airport_option == "random":
        airport = chooser.choice(AIRPORTS)
    elif airport_option in AIRPORTS:
        airport = airport_option
    else:
        raise ValueError(f"Unknown airport: {airport_option}")
    seed = seed_option if seed_option is not None else chooser.randrange(1, 2**31)
    return airport, seed


def build_game_settings(
    airport_option: str,
    seed_option: int | None,
    speed_option: int | None,
    poll_ms_option: int | None,
    game_count: int,
    rng=None,
) -> list[dict]:
    chooser = rng or random.SystemRandom()
    settings = []
    for index in range(game_count):
        worker_seed = seed_option + index if seed_option is not None else None
        airport, seed = choose_episode_settings(airport_option, worker_seed, chooser)
        speed = speed_option
        if speed is None:
            speed = chooser.choice((1, 2, 3, 4)) if game_count > 1 else 1
        poll_ms = poll_ms_option
        if poll_ms is None:
            poll_ms = chooser.randint(20, 100) if game_count > 1 else 100
        settings.append(
            {
                "airport": airport,
                "seed": seed,
                "speed": speed,
                "poll_ms": poll_ms,
            }
        )
    return settings


def snapshot(page) -> dict:
    state = page.evaluate(SNAPSHOT_JS, APPROACH_DISTANCE)
    if state is None:
        raise RuntimeError("The local development simulation hook disappeared.")
    return state


def set_game_speed(page, speed: int) -> None:
    page.evaluate(
        """(requestedSpeed) => {
          if (!window.__scene) throw new Error("The development game scene is unavailable.");
          window.__scene.speed = requestedSpeed;
        }""",
        speed,
    )
    actual_speed = page.evaluate("() => window.__scene && window.__scene.speed")
    if actual_speed != speed:
        raise RuntimeError(
            f"Could not set game speed to {speed}x (actual: {actual_speed}x)."
        )


def configure_parallel_game(page, speed: int) -> None:
    page.evaluate(
        """(requestedSpeed) => {
          if (!window.__scene) throw new Error("The development game scene is unavailable.");
          window.__scene.paused = true;
          window.__scene.speed = requestedSpeed;
        }""",
        speed,
    )
    actual_speed = page.evaluate("() => window.__scene && window.__scene.speed")
    if actual_speed != speed:
        raise RuntimeError(
            f"Could not configure parallel game speed to {speed}x "
            f"(actual: {actual_speed}x)."
        )


def format_game_hook_timeout(
    game_number: int,
    game_count: int,
    airport: str,
    seed: int,
    page_state: str,
    browser_events: list[str],
) -> str:
    message = (
        f"The game simulation hook did not appear for game {game_number}/{game_count} "
        f"({airport}, seed {seed}). Page state: {page_state}."
    )
    if browser_events:
        message += " Browser events: " + " | ".join(browser_events[-5:])
    else:
        message += " No browser page errors, crashes, or failed requests were recorded."
    message += (
        " Confirm the Vite development server is running and open the local app, "
        "not a production build."
    )
    return message


def record_startup_event(events: list[str], message: str) -> None:
    if len(events) < 50:
        events.append(message[:500])


def distance(a: dict, b: dict) -> float:
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def arrival_candidates(planes: list[dict]) -> list[dict]:
    candidates = [plane for plane in planes if plane["state"] in FLIGHT_STATES]
    return sorted(
        candidates,
        key=lambda plane: (
            plane["emergency"],
            -plane["fuel"],
            plane["vip"],
        ),
        reverse=True,
    )


def choose_arrival(planes: list[dict]) -> dict | None:
    candidates = arrival_candidates(planes)
    return candidates[0] if candidates else None


def arrival_eta(plane: dict, runway: dict, fog_active: bool) -> float:
    speed = max(1.0, plane["approachSpeed"] * (0.62 if fog_active else 1.0))
    if plane["state"] == "ON_APPROACH" and plane["approachPhase"] == "final":
        path_length = distance(plane, runway["threshold"])
    else:
        path_length = distance(plane, runway["approachFix"]) + distance(
            runway["approachFix"], runway["threshold"]
        )
    turn_allowance = 0.0 if plane["state"] == "ON_APPROACH" else 2.0
    return path_length / speed + turn_allowance


def _point_after(point: dict, direction: dict, amount: float) -> dict:
    return {
        "x": point["x"] + direction["x"] * amount,
        "y": point["y"] + direction["y"] * amount,
    }


def _path_segments(legs: list[tuple]) -> list[tuple]:
    elapsed = 0.0
    segments = []
    for start, end, speed, layer, fixed_duration in legs:
        length = distance(start, end)
        duration = fixed_duration if fixed_duration is not None else length / max(1.0, speed)
        if layer is not None and length > 0.1 and duration > 0:
            segments.append((start, end, elapsed, elapsed + duration, layer))
        elapsed += duration
    return segments


def _arrival_path(plane: dict, runway: dict, fog_active: bool) -> list[tuple]:
    speed = max(1.0, plane["approachSpeed"] * (0.62 if fog_active else 1.0))
    position = {"x": plane["x"], "y": plane["y"]}
    if plane["state"] == "LANDING":
        roll_time = max(0.05, LANDING_ROLL_TIME - plane["rollElapsed"])
        roll_length = min(130.0, runway["length"] * 0.45)
        roll_end = _point_after(position, runway["direction"], roll_length)
        return _path_segments(
            [(position, roll_end, max(20.0, speed * 0.6), "ground", roll_time)]
        )

    if plane["state"] == "ON_APPROACH" and plane["approachPhase"] == "final":
        legs = [(position, runway["threshold"], speed, "air", None)]
    else:
        legs = [
            (position, runway["approachFix"], speed, "air", None),
            (runway["approachFix"], runway["threshold"], speed, "air", None),
        ]
    roll_length = min(130.0, runway["length"] * 0.45)
    roll_end = _point_after(runway["threshold"], runway["direction"], roll_length)
    legs.append(
        (runway["threshold"], roll_end, max(20.0, speed * 0.6), "ground", LANDING_ROLL_TIME)
    )
    return _path_segments(legs)


def _departure_path(
    plane: dict,
    runway: dict,
    *,
    taxi_remaining: float,
    position: dict,
    rolling: bool,
) -> list[tuple]:
    speed = max(40.0, plane["climbSpeed"] * 0.65)
    outbound_end = _point_after(runway["rolloutEnd"], runway["direction"], 500.0)
    legs = []
    if taxi_remaining > 0:
        legs.append((position, runway["threshold"], 1.0, None, taxi_remaining))

    takeoff_start = runway["threshold"] if not rolling else position
    remaining = max(0.0, runway["length"] - distance(plane["takeoffStart"], position)) if rolling else runway["length"]
    takeoff_end = runway["rolloutEnd"]
    legs.append((takeoff_start, takeoff_end, speed, "ground", remaining / speed))
    legs.append((takeoff_end, outbound_end, plane["climbSpeed"], "air", None))
    return _path_segments(legs)


def _active_path(plane: dict, runway: dict, fog_active: bool) -> list[tuple]:
    position = {"x": plane["x"], "y": plane["y"]}
    if plane["state"] in {"ON_APPROACH", "LANDING"}:
        return _arrival_path(plane, runway, fog_active)
    if plane["state"] == "TAXI_OUT":
        taxi_remaining = max(0.0, (1.0 - plane["taxiT"]) * TAXI_TIME)
        return _departure_path(
            plane,
            runway,
            taxi_remaining=taxi_remaining,
            position=position,
            rolling=False,
        )
    if plane["state"] == "TAKEOFF":
        return _departure_path(
            plane,
            runway,
            taxi_remaining=0.0,
            position=position,
            rolling=True,
        )
    if plane["state"] == "OUTBOUND":
        outbound_end = _point_after(runway["rolloutEnd"], runway["direction"], 700.0)
        return _path_segments(
            [(position, outbound_end, plane["climbSpeed"], "air", None)]
        )
    return []


def _candidate_path(
    plane: dict,
    runway: dict,
    operation: str,
    fog_active: bool,
) -> list[tuple]:
    if operation == "land":
        return _arrival_path(plane, runway, fog_active)
    return _departure_path(
        plane,
        runway,
        taxi_remaining=TAXI_TIME,
        position={"x": plane["x"], "y": plane["y"]},
        rolling=False,
    )


def _point_segment_fraction(point: dict, start: dict, end: dict) -> float:
    dx = end["x"] - start["x"]
    dy = end["y"] - start["y"]
    length_squared = dx * dx + dy * dy
    if length_squared <= 1e-9:
        return 0.0
    return max(
        0.0,
        min(
            1.0,
            ((point["x"] - start["x"]) * dx + (point["y"] - start["y"]) * dy)
            / length_squared,
        ),
    )


def _closest_segment_fractions(a: dict, b: dict, c: dict, d: dict) -> tuple[float, float, float]:
    ab = {"x": b["x"] - a["x"], "y": b["y"] - a["y"]}
    cd = {"x": d["x"] - c["x"], "y": d["y"] - c["y"]}
    ac = {"x": c["x"] - a["x"], "y": c["y"] - a["y"]}
    denominator = ab["x"] * cd["y"] - ab["y"] * cd["x"]
    if abs(denominator) > 1e-9:
        along_ab = (ac["x"] * cd["y"] - ac["y"] * cd["x"]) / denominator
        along_cd = (ac["x"] * ab["y"] - ac["y"] * ab["x"]) / denominator
        if 0.0 <= along_ab <= 1.0 and 0.0 <= along_cd <= 1.0:
            return along_ab, along_cd, 0.0

    candidates = []
    for fraction_ab, point in ((0.0, a), (1.0, b)):
        fraction_cd = _point_segment_fraction(point, c, d)
        projected = {
            "x": c["x"] + (d["x"] - c["x"]) * fraction_cd,
            "y": c["y"] + (d["y"] - c["y"]) * fraction_cd,
        }
        candidates.append((fraction_ab, fraction_cd, distance(point, projected)))
    for fraction_cd, point in ((0.0, c), (1.0, d)):
        fraction_ab = _point_segment_fraction(point, a, b)
        projected = {
            "x": a["x"] + (b["x"] - a["x"]) * fraction_ab,
            "y": a["y"] + (b["y"] - a["y"]) * fraction_ab,
        }
        candidates.append((fraction_ab, fraction_cd, distance(point, projected)))
    return min(candidates, key=lambda candidate: candidate[2])


def paths_conflict(
    first_path: list[tuple],
    second_path: list[tuple],
    first_radius: float,
    second_radius: float,
) -> bool:
    for first in first_path:
        for second in second_path:
            if first[4] != second[4]:
                continue
            frac_first, frac_second, separation = _closest_segment_fractions(
                first[0], first[1], second[0], second[1]
            )
            if separation > first_radius + second_radius + AIRSPACE_CLEARANCE:
                continue
            first_time = first[2] + frac_first * (first[3] - first[2])
            second_time = second[2] + frac_second * (second[3] - second[2])
            if abs(first_time - second_time) < AIRSPACE_TIME_GAP:
                return True
    return False


def runways_conflict(first: dict, second: dict) -> bool:
    return (
        first["id"] == second["id"]
        or second["id"] in first["conflictsWith"]
        or first["id"] in second["conflictsWith"]
    )


def _runway_window(plane: dict, runway: dict, fog_active: bool) -> tuple[float, float]:
    if plane["state"] == "ON_APPROACH":
        eta = arrival_eta(plane, runway, fog_active)
        return eta, eta + LANDING_ROLL_TIME
    if plane["state"] == "LANDING":
        return 0.0, max(0.0, LANDING_ROLL_TIME - plane["rollElapsed"])
    if plane["state"] == "TAXI_OUT":
        taxi_remaining = max(0.0, (1.0 - plane["taxiT"]) * TAXI_TIME)
        roll = runway["length"] / max(40.0, plane["climbSpeed"] * 0.65)
        return taxi_remaining, taxi_remaining + roll
    if plane["state"] == "TAKEOFF":
        traveled = distance(plane["takeoffStart"], plane)
        remaining = max(0.0, runway["length"] - traveled)
        return 0.0, remaining / max(40.0, plane["climbSpeed"] * 0.65)
    if plane["state"] == "OUTBOUND":
        clear = runway_clear_time(plane, runway)
        return 0.0, clear
    return 0.0, 0.0


def runway_clear_time(plane: dict, runway: dict) -> float:
    if plane["state"] == "LANDING":
        return max(0.0, LANDING_ROLL_TIME - plane["rollElapsed"]) + RUNWAY_CLEAR_BUFFER
    if plane["state"] == "TAXI_OUT":
        taxi_remaining = max(0.0, (1.0 - plane["taxiT"]) * TAXI_TIME)
        return (
            taxi_remaining
            + runway["length"] / max(40.0, plane["climbSpeed"] * 0.65)
            + RUNWAY_CLEAR_BUFFER
        )
    if plane["state"] == "TAKEOFF":
        traveled = distance(plane["takeoffStart"], plane)
        remaining = max(0.0, runway["length"] - traveled)
        return remaining / max(40.0, plane["climbSpeed"] * 0.65) + RUNWAY_CLEAR_BUFFER
    if plane["state"] == "OUTBOUND":
        dx = plane["x"] - runway["rolloutEnd"]["x"]
        dy = plane["y"] - runway["rolloutEnd"]["y"]
        along = dx * runway["direction"]["x"] + dy * runway["direction"]["y"]
        return max(0.0, OUTBOUND_CLEAR_DISTANCE - along) / max(1.0, plane["climbSpeed"])
    if plane["state"] == "ON_APPROACH":
        return arrival_eta(plane, runway, False) + LANDING_ROLL_TIME + RUNWAY_CLEAR_BUFFER
    return 0.0


def runway_slot_is_safe(
    state: dict,
    plane: dict,
    runway: dict,
    operation: str,
) -> bool:
    fog_active = state["fogActive"]
    candidate_path = _candidate_path(plane, runway, operation, fog_active)
    candidate_eta = arrival_eta(plane, runway, fog_active) if operation == "land" else 0.0
    candidate_window = (
        (candidate_eta, candidate_eta + LANDING_ROLL_TIME)
        if operation == "land"
        else (TAXI_TIME, TAXI_TIME + runway["length"] / max(40.0, plane["climbSpeed"] * 0.65))
    )
    runways_by_id = {item["id"]: item for item in state["runways"]}

    for other in state["planes"]:
        if other["id"] == plane["id"] or other["state"] not in RUNWAY_USE_STATES:
            continue
        other_runway = runways_by_id.get(other["runwayId"])
        if other_runway is None:
            continue
        same_runway = runway["id"] == other_runway["id"]
        crosses = runways_conflict(runway, other_runway)
        other_window = _runway_window(other, other_runway, fog_active)

        if same_runway or crosses:
            outbound_clear = (
                other["state"] == "OUTBOUND"
                and runway_clear_time(other, other_runway) <= 0
            )
            if not outbound_clear:
                if operation == "land" and other["state"] == "ON_APPROACH":
                    headway = LANDING_HEADWAY if same_runway else CONFLICT_HEADWAY
                    other_eta = arrival_eta(other, other_runway, fog_active)
                    if abs(candidate_eta - other_eta) < headway:
                        return False
                else:
                    gap = (
                        SAME_RUNWAY_MIXED_GAP
                        if same_runway
                        else CROSSING_RUNWAY_MIXED_GAP
                    )
                    if not (
                        candidate_window[1] + gap <= other_window[0]
                        or other_window[1] + gap <= candidate_window[0]
                    ):
                        return False

        other_path = _active_path(other, other_runway, fog_active)
        if paths_conflict(
            candidate_path,
            other_path,
            plane["radius"],
            other["radius"],
        ):
            return False
    return True


def choose_arrival_runway(state: dict, plane: dict) -> dict | None:
    candidates = []
    for runway in state["runways"]:
        if runway["closed"] or not runway_slot_is_safe(state, plane, runway, "land"):
            continue
        candidates.append(
            (
                arrival_eta(plane, runway, state["fogActive"]),
                distance(plane, runway["approachFix"]),
                runway,
            )
        )
    return min(candidates, key=lambda candidate: candidate[:2])[2] if candidates else None


def choose_departure_runway(state: dict, plane: dict) -> dict | None:
    candidates = []
    for runway in state["runways"]:
        if runway["closed"] or not runway_slot_is_safe(state, plane, runway, "takeoff"):
            continue
        candidates.append((distance(plane, runway["threshold"]), runway))
    return min(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def encode_candidate(state: dict, candidate: dict, reward_rate: float) -> np.ndarray:
    planes = state["planes"]
    gates = state["gates"]
    runways = state["runways"]
    plane = candidate.get("plane")
    runway = candidate.get("target") if candidate["type"] in {"land", "takeoff"} else None
    hold = candidate.get("target") if candidate["type"] == "hold" else None

    features = [float(state["airportId"] == airport) for airport in AIRPORTS]
    ready_count = sum(item["state"] == "READY" for item in planes)
    active_count = sum(item["state"] in RUNWAY_USE_STATES for item in planes)
    flight_count = sum(item["state"] in FLIGHT_STATES for item in planes)
    free_gate_count = sum(gate["free"] for gate in gates)
    open_runway_count = sum(not item["closed"] for item in runways)
    features.extend(
        [
            min(state["t"] / 600.0, 2.0),
            min(state["stats"]["score"] / 100.0, 2.0),
            min(reward_rate / 20.0, 2.0),
            min(len(planes) / 30.0, 1.0),
            min(active_count / 10.0, 1.0),
            min(flight_count / 30.0, 1.0),
            min(ready_count / 10.0, 1.0),
            free_gate_count / max(1, len(gates)),
            open_runway_count / max(1, len(runways)),
            min(len(runways) / 4.0, 1.0),
            float(state["fogActive"]),
            min(state["stats"]["peakTraffic"] / 20.0, 1.0),
        ]
    )

    action_types = ("land", "takeoff", "hold", "wait")
    features.extend(float(candidate["type"] == kind) for kind in action_types)
    plane_states = ("INBOUND", "ORBITING", "HOLDING", "READY")
    features.extend(
        float(plane is not None and plane["state"] == plane_state)
        for plane_state in plane_states
    )
    plane_classes = ("small", "medium", "heavy")
    features.extend(
        float(plane is not None and plane["cls"] == plane_class)
        for plane_class in plane_classes
    )

    if plane is None:
        features.extend([0.0] * 10)
    else:
        features.extend(
            [
                plane["x"] / 1600.0,
                plane["y"] / 1000.0,
                plane["fuel"] / max(1.0, plane["maxFuel"]),
                min(plane["fuel"] / 120.0, 1.0),
                float(plane["emergency"]),
                float(plane["vip"]),
                plane["radius"] / 20.0,
                plane["approachSpeed"] / 100.0,
                plane["climbSpeed"] / 120.0,
                float(plane["fuel"] <= ARRIVAL_FUEL_PRIORITY),
            ]
        )

    if runway is None:
        # Eligible runway actions never use a closed runway; reuse that slot to
        # distinguish a hold that aborts an active approach.
        features.extend(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                float(plane is not None and plane["state"] == "ON_APPROACH"),
                float(candidate.get("approachAbortRequired", False)),
                0.0,
                0.0,
            ]
        )
    else:
        active_on_runway = sum(
            item["runwayId"] == runway["id"] and item["state"] in RUNWAY_USE_STATES
            for item in planes
        )
        eta = (
            arrival_eta(plane, runway, state["fogActive"])
            if candidate["type"] == "land"
            else TAXI_TIME + runway["length"] / max(40.0, plane["climbSpeed"] * 0.65)
        )
        features.extend(
            [
                runway["threshold"]["x"] / 1600.0,
                runway["threshold"]["y"] / 1000.0,
                runway["direction"]["x"],
                runway["direction"]["y"],
                runway["length"] / 400.0,
                float(runway["closed"]),
                min(active_on_runway / 4.0, 1.0),
                min(len(runway["conflictsWith"]) / 4.0, 1.0),
                min(eta / 120.0, 1.0),
            ]
        )

    if hold is None:
        features.extend([0.0] * 4)
    else:
        features.extend(
            [
                hold["x"] / 1600.0,
                hold["y"] / 1000.0,
                hold["members"] / max(1, hold["capacity"]),
                distance(plane, hold) / 1600.0,
            ]
        )

    if len(features) != FEATURE_SIZE:
        raise RuntimeError(f"Expected {FEATURE_SIZE} action features, generated {len(features)}.")
    return np.asarray(features, dtype=np.float32)


def candidate_prior(state: dict, candidate: dict) -> float:
    plane = candidate.get("plane")
    if candidate["type"] == "land":
        urgent_fuel = (
            1.25 + 0.75 * (ARRIVAL_FUEL_PRIORITY - plane["fuel"]) / ARRIVAL_FUEL_PRIORITY
            if plane["fuel"] <= ARRIVAL_FUEL_PRIORITY
            else 0.0
        )
        return 3.0 * float(plane["emergency"]) + urgent_fuel + 0.3 * float(plane["vip"])
    if candidate["type"] == "takeoff":
        ready_age = max(0.0, state["t"] - plane["readySince"])
        return 0.6 + 0.7 * float(plane["vip"]) + min(ready_age / 75.0, 1.0) * 0.4
    if candidate["type"] == "hold":
        if plane["state"] == "ON_APPROACH":
            return 2.0 if candidate.get("approachAbortRequired") else -1.5
        return -0.5
    return -1.5


def candidate_actions(state: dict, reward_rate: float) -> list[dict]:
    actions = []
    free_gates = any(gate["free"] for gate in state["gates"])

    for plane in state["planes"]:
        if plane["state"] in FLIGHT_STATES and free_gates:
            for runway in state["runways"]:
                if runway["closed"] or not runway_slot_is_safe(state, plane, runway, "land"):
                    continue
                actions.append(
                    {
                        "type": "land",
                        "method": "commandLand",
                        "plane": plane,
                        "target": runway,
                        "label": f"Land on runway {runway['name']}",
                    }
                )

        approach_abort_required = False
        if plane["state"] == "ON_APPROACH":
            assigned_runway = next(
                (
                    runway
                    for runway in state["runways"]
                    if runway["id"] == plane["runwayId"]
                ),
                None,
            )
            approach_is_safe = (
                assigned_runway is not None
                and not assigned_runway["closed"]
                and runway_slot_is_safe(state, plane, assigned_runway, "land")
            )
            if approach_is_safe:
                continue
            approach_abort_required = True

        if plane["fuel"] > HOLD_FUEL_FLOOR and plane["state"] in {
            "INBOUND",
            "ORBITING",
            "ON_APPROACH",
        }:
            for hold in state["holds"]:
                if hold["hasRoom"]:
                    actions.append(
                        {
                            "type": "hold",
                            "method": "commandHold",
                            "plane": plane,
                            "target": hold,
                            "approachAbortRequired": approach_abort_required,
                            "label": f"Hold at {hold['id']}",
                        }
                    )

        if plane["state"] == "READY":
            for runway in state["runways"]:
                if runway["closed"] or not runway_slot_is_safe(state, plane, runway, "takeoff"):
                    continue
                actions.append(
                    {
                        "type": "takeoff",
                        "method": "commandTakeoff",
                        "plane": plane,
                        "target": runway,
                        "label": f"Depart from runway {runway['name']}",
                    }
                )

    actions.append(
        {"type": "wait", "method": None, "plane": None, "target": None, "label": "Wait"}
    )
    for action in actions:
        action["features"] = encode_candidate(state, action, reward_rate)
        action["prior"] = candidate_prior(state, action)
    return actions


def send_command(
    page,
    state: dict,
    method: str,
    plane: dict,
    target: dict,
    action: str,
    run_label: str | None = None,
) -> bool:
    accepted = page.evaluate(
        COMMAND_JS,
        {"method": method, "planeId": plane["id"], "targetId": target["id"]},
    )
    timestamp = format_time(state["t"])
    if run_label is not None:
        timestamp = f"{run_label} {timestamp}"
    if not accepted:
        print(
            f"[{timestamp}] Game rejected {action} for {plane['code']}; "
            "rechecking on the next poll.",
            file=sys.stderr,
            flush=True,
        )
        return False
    print(
        f"[{timestamp}] {action} {plane['code']} "
        f"({plane['state']}, fuel={plane['fuel']:.0f}s)",
        flush=True,
    )
    return True


def format_time(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 60:02d}:{total % 60:02d}"


def remember_transition(
    agent: DQNAgent,
    pending: dict,
    state: dict,
    next_features: np.ndarray,
    done: bool,
) -> None:
    previous_potential = episode_reward_potential(
        pending["score"],
        pending["time"],
    )
    next_potential = episode_reward_potential(
        state["stats"]["score"],
        state["t"],
    )
    elapsed = max(0.0, state["t"] - pending["time"])
    reward = next_potential - previous_potential
    agent.remember(
        pending["candidate_features"],
        pending["action_index"],
        reward,
        next_features,
        done,
        elapsed,
    )
    agent.train_step()


def play_run(
    page,
    airport: str,
    poll_ms: int,
    agent: DQNAgent,
    *,
    train: bool = True,
) -> dict:
    next_report = 30
    last_decision_time = -DECISION_INTERVAL
    pending = None
    while True:
        state = snapshot(page)
        if state["airportId"] != airport:
            raise RuntimeError(
                f"Expected airport {airport}, got {state['airportId']} from the game."
            )
        if state["over"] is not None:
            if train and pending is not None:
                terminal_features = np.empty((0, FEATURE_SIZE), dtype=np.float32)
                remember_transition(agent, pending, state, terminal_features, True)
                for _ in range(8):
                    agent.train_step()
            return state

        if state["t"] - last_decision_time >= DECISION_INTERVAL:
            actions = candidate_actions(state, agent.reward_rate)
            candidate_features = np.stack([action["features"] for action in actions])
            if train and pending is not None:
                remember_transition(agent, pending, state, candidate_features, False)
            pending = None

            priors = np.asarray([action["prior"] * 1.5 for action in actions], dtype=np.float32)
            action_index = agent.choose_action(
                candidate_features,
                priors,
                explore=train,
            )
            action = actions[action_index]
            accepted = True
            if action["type"] != "wait":
                accepted = send_command(
                    page,
                    state,
                    action["method"],
                    action["plane"],
                    action["target"],
                    action["label"],
                )
            if train and accepted:
                pending = {
                    "candidate_features": candidate_features,
                    "action_index": action_index,
                    "score": state["stats"]["score"],
                    "time": state["t"],
                }
            elif train:
                agent.remember(
                    candidate_features,
                    action_index,
                    -1.0,
                    candidate_features,
                    False,
                    0.1,
                )
                agent.train_step()
            last_decision_time = state["t"]

        if state["t"] >= next_report:
            score_rate = state["stats"]["score"] * 60.0 / max(1.0, state["t"])
            print(
                f"[{format_time(state['t'])}] score={state['stats']['score']} "
                f"aircraft={len(state['planes'])} "
                f"gates-in-use={sum(not gate['free'] for gate in state['gates'])} "
                f"rate={score_rate:.1f}/min",
                flush=True,
            )
            next_report = state["t"] + 30
        page.wait_for_timeout(poll_ms)


def play_parallel_runs(runs: list[dict], agent: DQNAgent) -> list[dict]:
    active_runs = list(runs)
    while active_runs:
        for run in active_runs[:]:
            poll_started = time.monotonic()
            if poll_started < run["next_poll_at"]:
                continue
            state = snapshot(run["page"])
            run["next_poll_at"] = poll_started + run["poll_ms"] / 1000.0
            if state["airportId"] != run["airport"]:
                raise RuntimeError(
                    f"Expected airport {run['airport']}, got {state['airportId']} "
                    f"from game {run['index'] + 1}."
                )
            if state["over"] is not None:
                if run["pending"] is not None:
                    terminal_features = np.empty((0, FEATURE_SIZE), dtype=np.float32)
                    remember_transition(agent, run["pending"], state, terminal_features, True)
                    run["pending"] = None
                    for _ in range(8):
                        agent.train_step()
                run["final"] = state
                active_runs.remove(run)
                continue

            if state["t"] - run["last_decision_time"] >= DECISION_INTERVAL:
                actions = candidate_actions(state, agent.reward_rate)
                candidate_features = np.stack([action["features"] for action in actions])
                if run["pending"] is not None:
                    remember_transition(agent, run["pending"], state, candidate_features, False)
                    run["pending"] = None

                priors = np.asarray(
                    [action["prior"] * 1.5 for action in actions],
                    dtype=np.float32,
                )
                action_index = agent.choose_action(candidate_features, priors)
                action = actions[action_index]
                accepted = True
                if action["type"] != "wait":
                    accepted = send_command(
                        run["page"],
                        state,
                        action["method"],
                        action["plane"],
                        action["target"],
                        action["label"],
                        run_label=f"game {run['index'] + 1}",
                    )
                if accepted:
                    run["pending"] = {
                        "candidate_features": candidate_features,
                        "action_index": action_index,
                        "score": state["stats"]["score"],
                        "time": state["t"],
                    }
                else:
                    agent.remember(
                        candidate_features,
                        action_index,
                        -1.0,
                        candidate_features,
                        False,
                        0.1,
                    )
                    agent.train_step()
                run["last_decision_time"] = state["t"]

            if state["t"] >= run["next_report"]:
                score_rate = state["stats"]["score"] * 60.0 / max(1.0, state["t"])
                print(
                    f"[game {run['index'] + 1} {format_time(state['t'])}] "
                    f"score={state['stats']['score']} aircraft={len(state['planes'])} "
                    f"gates-in-use={sum(not gate['free'] for gate in state['gates'])} "
                    f"rate={score_rate:.1f}/min",
                    flush=True,
                )
                run["next_report"] = state["t"] + 30

        if active_runs:
            next_poll = min(run["next_poll_at"] for run in active_runs)
            wait_ms = max(1, int((next_poll - time.monotonic()) * 1000))
            active_runs[0]["page"].wait_for_timeout(wait_ms)

    return [run["final"] for run in runs]


def main() -> None:
    args = parse_args()
    chooser = random.SystemRandom()
    game_settings = build_game_settings(
        args.airport,
        args.seed,
        args.speed,
        args.poll_ms,
        args.parallel_games,
        chooser,
    )
    if not args.fresh and args.weights.is_file():
        agent = DQNAgent.load(args.weights, seed=args.seed)
        print(f"Loaded DQN weights from {args.weights}", flush=True)
        if args.eval:
            agent.epsilon = 0.0
            agent.epsilon_min = 0.0
        elif should_persist_replay(args.parallel_games):
            replay_path = replay_path_for(args.weights)
            if replay_path.is_file():
                replay_size = agent.load_replay(replay_path)
                print(
                    f"Loaded {replay_size} replay experiences from {replay_path}",
                    flush=True,
                )
            else:
                print(
                    f"No training replay at {replay_path}; starting with an empty buffer.",
                    flush=True,
                )
    elif args.eval:
        raise SystemExit(f"Cannot evaluate; no model checkpoint at {args.weights}.")
    else:
        agent = DQNAgent(FEATURE_SIZE, seed=args.seed)
        if args.fresh:
            print("Starting with fresh DQN weights.", flush=True)
        else:
            print(f"No checkpoint at {args.weights}; starting with fresh DQN weights.", flush=True)

    blocked_uploads = 0

    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(
                headless=not args.headed,
                args=["--start-maximized"] if args.headed else [],
            )
        except PlaywrightError as error:
            raise SystemExit(
                "Could not launch Chromium. Run `python -m playwright install chromium` "
                "and try again."
            ) from error

        try:
            def guard_score_upload(route) -> None:
                nonlocal blocked_uploads
                request_url = urlsplit(route.request.url)
                if (
                    route.request.method == "POST"
                    and request_url.path.rstrip("/") == SCORE_ENDPOINT_PATH
                ):
                    blocked_uploads += 1
                    print(
                        "[guard] blocked shared leaderboard score upload",
                        flush=True,
                    )
                    route.abort("blockedbyclient")
                else:
                    route.continue_()

            runs = []
            for index, settings in enumerate(game_settings):
                airport = settings["airport"]
                episode_seed = settings["seed"]
                speed = settings["speed"]
                poll_ms = settings["poll_ms"]
                if args.headed:
                    context = browser.new_context(no_viewport=True)
                else:
                    context = browser.new_context(
                        viewport={"width": 1600, "height": 1000},
                        screen={"width": 1600, "height": 1000},
                    )
                context.route("**/*", guard_score_upload)
                page = context.new_page()
                startup_events = []
                page.on(
                    "pageerror",
                    lambda error, events=startup_events: record_startup_event(
                        events, f"page error: {error}"
                    ),
                )
                page.on(
                    "crash",
                    lambda events=startup_events: record_startup_event(
                        events, "page crashed"
                    ),
                )
                page.on(
                    "console",
                    lambda message, events=startup_events: record_startup_event(
                        events,
                        f"console {message.type}: {message.text}"
                    )
                    if message.type in ("error", "warning")
                    else None,
                )
                page.on(
                    "requestfailed",
                    lambda request, events=startup_events: record_startup_event(
                        events,
                        f"request failed: {request.url} ({request.failure})"
                    ),
                )
                page_params = {"airport": airport, "seed": episode_seed}
                if args.parallel_games > 1:
                    page_params["botRenderer"] = "canvas"
                url = f"{LOCAL_BASE_URL}/?{urlencode(page_params)}"
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=15_000)
                except PlaywrightError as error:
                    raise SystemExit(
                        f"Could not load {LOCAL_BASE_URL}. Start the local app with "
                        "`pnpm dev` or `npm run dev`."
                    ) from error

                try:
                    page.wait_for_function(
                        "() => window.__sim && window.__scene",
                        timeout=30_000,
                    )
                except PlaywrightTimeoutError as error:
                    try:
                        page_state = json.dumps(
                            page.evaluate(
                                """() => ({
                                  title: document.title,
                                  readyState: document.readyState,
                                  visibility: document.visibilityState,
                                  canvasCount: document.querySelectorAll('canvas').length,
                                  fontStatus: document.fonts.status,
                                  hasSimulationHook: Boolean(window.__sim && window.__scene)
                                })"""
                            ),
                            sort_keys=True,
                        )
                    except PlaywrightError as state_error:
                        page_state = f"unavailable ({state_error})"
                    raise SystemExit(
                        format_game_hook_timeout(
                            index + 1,
                            len(game_settings),
                            airport,
                            episode_seed,
                            page_state,
                            startup_events,
                        )
                    ) from error

                if args.parallel_games > 1:
                    configure_parallel_game(page, speed)
                else:
                    set_game_speed(page, speed)

                runs.append(
                    {
                        "page": page,
                        "context": context,
                        "airport": airport,
                        "seed": episode_seed,
                        "speed": speed,
                        "poll_ms": poll_ms,
                        "next_poll_at": time.monotonic(),
                        "index": index,
                        "last_decision_time": -DECISION_INTERVAL,
                        "next_report": 30,
                        "pending": None,
                    }
                )
                if args.parallel_games == 1:
                    print(
                        f"Playing {airport} locally at {speed}x "
                        f"(seed {episode_seed}, poll {poll_ms}ms). "
                        "Shared leaderboard uploads are blocked.",
                        flush=True,
                    )
                else:
                    print(
                        f"[game {index + 1}/{args.parallel_games}] Ready: {airport} "
                        f"at {speed}x (seed {episode_seed}, poll {poll_ms}ms).",
                        flush=True,
                    )

            if args.parallel_games == 1:
                runs[0]["final"] = play_run(
                    runs[0]["page"],
                    runs[0]["airport"],
                    runs[0]["poll_ms"],
                    agent,
                    train=not args.eval,
                )
            else:
                print(
                    f"Training {args.parallel_games} games concurrently in headless mode "
                    "with one shared DQN.",
                    flush=True,
                )
                for run in runs:
                    run["page"].evaluate("() => { window.__scene.paused = false; }")
                finals = play_parallel_runs(runs, agent)
                for run, final in zip(runs, finals):
                    run["final"] = final

            for run in runs:
                page = run["page"]
                try:
                    page.wait_for_function(
                        "() => window.__scene && window.__scene.scene.isActive('gameover')",
                        timeout=60_000,
                    )
                except PlaywrightTimeoutError as error:
                    raise RuntimeError(
                        "The simulation ended, but the game's results scene did not open."
                    ) from error
                page.wait_for_timeout(500)
                final = snapshot(page)
                run["final"] = final
                stats = final["stats"]
                if args.eval:
                    episode_rate = stats["score"] * 60.0 / max(1.0, final["t"])
                else:
                    episode_rate = agent.finish_episode(stats["score"], final["t"])
                prefix = (
                    f"[game {run['index'] + 1}/{args.parallel_games}] "
                    if args.parallel_games > 1
                    else ""
                )
                print(
                    f"{prefix}Run ended at {format_time(final['t'])}: "
                    f"{final['over']['reason']} — {final['over']['text']}",
                    flush=True,
                )
                print(
                    f"{prefix}Score: {stats['score']} | landings: {stats['landings']} | "
                    f"departures: {stats['departures']} | "
                    f"cancellations: {stats['cancellations']} | "
                    f"go-arounds: {stats['goArounds']} | peak traffic: {stats['peakTraffic']}",
                    flush=True,
                )
                print(
                    f"{prefix}Score rate: {episode_rate:.2f}/sim-minute | "
                    f"rolling rate: {agent.reward_rate:.2f}/sim-minute | "
                    f"episodes: {agent.episodes} | epsilon: {agent.epsilon:.3f}",
                    flush=True,
                )

            if args.eval:
                print("Evaluation complete; checkpoint and training state were not changed.", flush=True)
            else:
                agent.save(args.weights)
                print(f"Saved DQN weights to {args.weights}", flush=True)
                if should_persist_replay(args.parallel_games):
                    replay_path = replay_path_for(args.weights)
                    agent.save_replay(replay_path)
                    print(f"Saved replay training state to {replay_path}", flush=True)
            if blocked_uploads == 0:
                print("No score POST was attempted; no leaderboard upload was made.", flush=True)
            else:
                print(f"Blocked leaderboard uploads: {blocked_uploads}", flush=True)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
