"""Small NumPy DQN for ranking safe, variable-sized Tiny Tarmac actions."""

from __future__ import annotations

from collections import deque
import math
import os
from pathlib import Path

import numpy as np


class DQNAgent:
    FORMAT_VERSION = 1
    REPLAY_FORMAT_VERSION = 2

    def __init__(
        self,
        feature_size: int,
        hidden_size: int = 64,
        seed: int | None = None,
    ) -> None:
        if feature_size <= 0 or hidden_size <= 0:
            raise ValueError("feature_size and hidden_size must be positive")

        self.feature_size = feature_size
        self.hidden_size = hidden_size
        self.rng = np.random.default_rng(seed)
        self.online = self._new_network()
        self.target = {key: value.copy() for key, value in self.online.items()}
        self.adam_m = {key: np.zeros_like(value) for key, value in self.online.items()}
        self.adam_v = {key: np.zeros_like(value) for key, value in self.online.items()}
        self.memory: deque = deque(maxlen=12_000)

        self.learning_rate = 0.0005
        self.gamma = 0.995
        self.batch_size = 32
        self.target_update_interval = 100
        self.epsilon = 0.1
        self.epsilon_decay = 0.999
        self.epsilon_min = 0.03
        self.reward_rate = 6.0
        self.episodes = 0
        self.decisions = 0
        self.training_steps = 0
        self.optimizer_steps = 0

    def _new_network(self) -> dict[str, np.ndarray]:
        rng = self.rng
        return {
            "w1": rng.normal(0.0, math.sqrt(2.0 / self.feature_size),
                             (self.feature_size, self.hidden_size)).astype(np.float32),
            "b1": np.zeros(self.hidden_size, dtype=np.float32),
            "w2": rng.normal(0.0, math.sqrt(2.0 / self.hidden_size),
                             (self.hidden_size, self.hidden_size)).astype(np.float32),
            "b2": np.zeros(self.hidden_size, dtype=np.float32),
            "w3": rng.normal(0.0, math.sqrt(1.0 / self.hidden_size),
                             (self.hidden_size, 1)).astype(np.float32),
            "b3": np.zeros(1, dtype=np.float32),
        }

    def _candidate_matrix(self, features) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float32)
        if matrix.size == 0:
            return np.empty((0, self.feature_size), dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2 or matrix.shape[1] != self.feature_size:
            raise ValueError(
                f"Expected candidate features with shape (n, {self.feature_size}); "
                f"received {matrix.shape}."
            )
        return matrix

    @staticmethod
    def _forward(
        matrix: np.ndarray,
        parameters: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        z1 = matrix @ parameters["w1"] + parameters["b1"]
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ parameters["w2"] + parameters["b2"]
        a2 = np.maximum(z2, 0.0)
        q_values = (a2 @ parameters["w3"] + parameters["b3"]).reshape(-1)
        return q_values, (z1, a1, z2, a2)

    def q_values(self, features) -> np.ndarray:
        matrix = self._candidate_matrix(features)
        return self._forward(matrix, self.online)[0]

    def choose_action(self, features, prior_scores=None, *, explore: bool = True) -> int:
        matrix = self._candidate_matrix(features)
        if len(matrix) == 0:
            raise ValueError("At least one safe candidate action is required.")

        if explore and self.rng.random() < self.epsilon:
            action_index = int(self.rng.integers(len(matrix)))
        else:
            q_values = self._forward(matrix, self.online)[0]
            if prior_scores is not None:
                priors = np.asarray(prior_scores, dtype=np.float32)
                if priors.shape != q_values.shape:
                    raise ValueError("prior_scores must have one value per candidate.")
                q_values = q_values + priors
            action_index = int(np.argmax(q_values))

        if explore:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            self.decisions += 1
        return action_index

    def remember(
        self,
        state_features,
        action_index: int,
        reward: float,
        next_features,
        done: bool,
        elapsed_seconds: float,
    ) -> None:
        state = self._candidate_matrix(state_features)
        next_state = self._candidate_matrix(next_features)
        if not 0 <= action_index < len(state):
            raise ValueError("action_index is outside the current candidate set.")
        if elapsed_seconds < 0:
            raise ValueError("elapsed_seconds cannot be negative.")
        self.memory.append(
            (
                state[action_index].copy(),
                float(reward),
                next_state.copy(),
                bool(done),
                float(elapsed_seconds),
            )
        )

    def train_step(self) -> float | None:
        if len(self.memory) < self.batch_size:
            return None

        indices = self.rng.choice(len(self.memory), self.batch_size, replace=False)
        batch = [self.memory[int(index)] for index in indices]
        states = np.stack([item[0] for item in batch]).astype(np.float32)
        targets = np.empty(self.batch_size, dtype=np.float32)

        for i, (_, reward, next_candidates, done, elapsed) in enumerate(batch):
            if done or len(next_candidates) == 0:
                targets[i] = reward
            else:
                next_q = self._forward(next_candidates, self.target)[0]
                discount = self.gamma ** elapsed
                targets[i] = reward + discount * float(np.max(next_q))

        predicted, cache = self._forward(states, self.online)
        errors = predicted - targets
        absolute_errors = np.abs(errors)
        loss = np.where(
            absolute_errors <= 1.0,
            0.5 * errors * errors,
            absolute_errors - 0.5,
        ).mean()
        d_q = (np.clip(errors, -1.0, 1.0) / self.batch_size).reshape(-1, 1)

        z1, a1, z2, a2 = cache
        gradients: dict[str, np.ndarray] = {}
        gradients["w3"] = a2.T @ d_q
        gradients["b3"] = d_q.sum(axis=0)
        d_a2 = d_q @ self.online["w3"].T
        d_z2 = d_a2 * (z2 > 0)
        gradients["w2"] = a1.T @ d_z2
        gradients["b2"] = d_z2.sum(axis=0)
        d_a1 = d_z2 @ self.online["w2"].T
        d_z1 = d_a1 * (z1 > 0)
        gradients["w1"] = states.T @ d_z1
        gradients["b1"] = d_z1.sum(axis=0)

        gradient_norm = math.sqrt(
            sum(float(np.sum(gradient * gradient)) for gradient in gradients.values())
        )
        if gradient_norm > 10.0:
            scale = 10.0 / gradient_norm
            gradients = {key: value * scale for key, value in gradients.items()}

        self.optimizer_steps += 1
        beta1, beta2 = 0.9, 0.999
        correction1 = 1.0 - beta1**self.optimizer_steps
        correction2 = 1.0 - beta2**self.optimizer_steps
        for key, gradient in gradients.items():
            self.adam_m[key] = beta1 * self.adam_m[key] + (1.0 - beta1) * gradient
            self.adam_v[key] = beta2 * self.adam_v[key] + (1.0 - beta2) * gradient * gradient
            m_hat = self.adam_m[key] / correction1
            v_hat = self.adam_v[key] / correction2
            self.online[key] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)

        self.training_steps += 1
        if self.training_steps % self.target_update_interval == 0:
            self.target = {key: value.copy() for key, value in self.online.items()}
        return float(loss)

    def finish_episode(self, score: int, elapsed_seconds: float) -> float:
        if elapsed_seconds <= 0:
            raise ValueError("elapsed_seconds must be positive.")
        observed_rate = score * 60.0 / elapsed_seconds
        self.reward_rate = 0.8 * self.reward_rate + 0.2 * observed_rate
        self.episodes += 1
        return observed_rate

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "format_version": np.asarray(self.FORMAT_VERSION, dtype=np.int32),
            "feature_size": np.asarray(self.feature_size, dtype=np.int32),
            "hidden_size": np.asarray(self.hidden_size, dtype=np.int32),
            "epsilon": np.asarray(self.epsilon, dtype=np.float32),
            "reward_rate": np.asarray(self.reward_rate, dtype=np.float32),
            "episodes": np.asarray(self.episodes, dtype=np.int64),
            "decisions": np.asarray(self.decisions, dtype=np.int64),
            "training_steps": np.asarray(self.training_steps, dtype=np.int64),
            "optimizer_steps": np.asarray(self.optimizer_steps, dtype=np.int64),
        }
        for key, value in self.online.items():
            payload[f"online_{key}"] = value
            payload[f"target_{key}"] = self.target[key]
            payload[f"adam_m_{key}"] = self.adam_m[key]
            payload[f"adam_v_{key}"] = self.adam_v[key]

        temporary_path = path.with_suffix(path.suffix + ".tmp")
        with temporary_path.open("wb") as stream:
            np.savez_compressed(stream, **payload)
        os.replace(temporary_path, path)

    def save_replay(self, path: Path) -> None:
        transitions = list(self.memory)
        next_offsets = np.zeros(len(transitions) + 1, dtype=np.int64)
        if transitions:
            next_offsets[1:] = np.cumsum(
                [len(transition[2]) for transition in transitions],
                dtype=np.int64,
            )
            next_candidates = np.concatenate(
                [transition[2] for transition in transitions if len(transition[2])],
                axis=0,
            ) if next_offsets[-1] else np.empty((0, self.feature_size), dtype=np.float32)
            states = np.stack([transition[0] for transition in transitions]).astype(
                np.float32
            )
        else:
            next_candidates = np.empty((0, self.feature_size), dtype=np.float32)
            states = np.empty((0, self.feature_size), dtype=np.float32)

        payload = {
            "format_version": np.asarray(self.REPLAY_FORMAT_VERSION, dtype=np.int32),
            "feature_size": np.asarray(self.feature_size, dtype=np.int32),
            "states": states,
            "rewards": np.asarray(
                [transition[1] for transition in transitions], dtype=np.float32
            ),
            "next_offsets": next_offsets,
            "next_candidates": next_candidates,
            "dones": np.asarray(
                [transition[3] for transition in transitions], dtype=np.bool_
            ),
            "elapsed": np.asarray(
                [transition[4] for transition in transitions], dtype=np.float32
            ),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        with temporary_path.open("wb") as stream:
            np.savez_compressed(stream, **payload)
        os.replace(temporary_path, path)

    def load_replay(self, path: Path) -> int:
        with np.load(Path(path), allow_pickle=False) as checkpoint:
            version = int(checkpoint["format_version"])
            if version not in (1, self.REPLAY_FORMAT_VERSION):
                raise ValueError(f"Unsupported DQN replay format version: {version}.")
            feature_size = int(checkpoint["feature_size"])
            if feature_size != self.feature_size:
                raise ValueError(
                    f"Replay feature size {feature_size} does not match model "
                    f"feature size {self.feature_size}."
                )

            states = np.asarray(checkpoint["states"], dtype=np.float32)
            rewards = np.asarray(checkpoint["rewards"], dtype=np.float32)
            next_offsets = np.asarray(checkpoint["next_offsets"], dtype=np.int64)
            next_candidates = np.asarray(
                checkpoint["next_candidates"], dtype=np.float32
            )
            dones = np.asarray(checkpoint["dones"], dtype=np.bool_)
            elapsed = np.asarray(checkpoint["elapsed"], dtype=np.float32)

        count = len(states)
        if states.shape != (count, self.feature_size):
            raise ValueError(f"Invalid replay states shape: {states.shape}.")
        if next_candidates.ndim != 2 or next_candidates.shape[1] != self.feature_size:
            raise ValueError(
                f"Invalid replay next-candidates shape: {next_candidates.shape}."
            )
        if (
            rewards.shape != (count,)
            or dones.shape != (count,)
            or elapsed.shape != (count,)
            or next_offsets.shape != (count + 1,)
            or next_offsets[0] != 0
            or next_offsets[-1] != len(next_candidates)
            or np.any(np.diff(next_offsets) < 0)
        ):
            raise ValueError("Replay checkpoint has inconsistent transition arrays.")

        self.memory.clear()
        start = max(0, count - self.memory.maxlen)
        for index in range(start, count):
            next_start = int(next_offsets[index])
            next_end = int(next_offsets[index + 1])
            self.memory.append(
                (
                    states[index].copy(),
                    float(rewards[index]),
                    next_candidates[next_start:next_end].copy(),
                    bool(dones[index]),
                    float(elapsed[index]),
                )
            )
        return len(self.memory)

    @classmethod
    def load(cls, path: Path, seed: int | None = None) -> DQNAgent:
        with np.load(Path(path), allow_pickle=False) as checkpoint:
            version = int(checkpoint["format_version"])
            if version != cls.FORMAT_VERSION:
                raise ValueError(f"Unsupported DQN checkpoint version: {version}.")
            feature_size = int(checkpoint["feature_size"])
            hidden_size = int(checkpoint["hidden_size"])
            agent = cls(feature_size, hidden_size, seed)
            for key, current in agent.online.items():
                for prefix, destination in (
                    ("online_", agent.online),
                    ("target_", agent.target),
                    ("adam_m_", agent.adam_m),
                    ("adam_v_", agent.adam_v),
                ):
                    value = np.asarray(checkpoint[f"{prefix}{key}"], dtype=np.float32)
                    if value.shape != current.shape:
                        raise ValueError(
                            f"Invalid DQN checkpoint shape for {prefix}{key}: {value.shape}."
                        )
                    destination[key] = value.copy()

            agent.epsilon = float(checkpoint["epsilon"])
            agent.reward_rate = float(checkpoint["reward_rate"])
            agent.episodes = int(checkpoint["episodes"])
            agent.decisions = int(checkpoint["decisions"])
            agent.training_steps = int(checkpoint["training_steps"])
            agent.optimizer_steps = int(checkpoint["optimizer_steps"])
        return agent
