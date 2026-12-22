"""環境の定義."""

import os
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
from gymnasium import spaces
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode
from ray.rllib.utils.typing import MultiAgentDict

from kodoku.env_wrapper import MultiEnvWrapper
from kodoku.schemas import Config
from simulator.engine import SimpleBattlefieldSimulator
from simulator.objects import SimpleBattlefieldUnit

# renderで使う色
BLACK = (0, 0, 0)
BLUE = (255, 0, 0)
RED = (0, 0, 255)
RENDER_FPS = 1


class SimpleBattlefieldEnv(MultiEnvWrapper):
    """非対称型RL環境."""

    def __init__(self, config: dict[str, Any]) -> None:
        """環境の初期化."""
        super().__init__()
        self.config = Config.from_dict(config)
        self.render_enabled = bool(config.get("render", False)) and bool(
            os.getenv("DISPLAY")
        )
        self.sim = None
        self.events = {}
        self.possible_agents = [
            f"{team}{i}"
            for team, count in (
                ("atk", self.config.atk_num),
                ("def", self.config.def_num),
            )
            for i in range(count)
        ]
        self.agents = self.possible_agents.copy()
        spaces_by_team = self.get_spaces()
        self.observation_spaces = {a: spaces_by_team[a[:3]][0] for a in self.agents}
        self.action_spaces = {a: spaces_by_team[a[:3]][1] for a in self.agents}

    def get_spaces(self):
        obs = spaces.Box(0, 1, (3 * len(self.possible_agents),), dtype=np.float32)
        act = spaces.Box(-1, 1, (2,), dtype=np.float32)
        return {"atk": (obs, act), "def": (obs, act)}

    def get_policy_mapping_fn(self) -> Callable[[str, MultiAgentEpisode], str]:
        teams = {agent: agent[:3] for agent in self.possible_agents}

        def mapping(agent_id, episode, **kwargs):
            return teams[agent_id]

        return mapping

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.sim = SimpleBattlefieldSimulator(self.config, rng=self.np_random)
        self.events = {}
        self.agents = self.possible_agents.copy()
        return self.get_obs(), {}

    def step(self, action_dict: MultiAgentDict):
        units = self.sim.atk_units + self.sim.def_units
        active = set(self.agents)
        for unit in units:
            if unit.name in active:
                unit.accel = action_dict[unit.name]

        events = self.events = self.sim.step()
        done = bool(events.get("ATK_BREACH") or events.get("ATK_EXTINCT"))
        timeout = not done and bool(events.get("TIMELIMIT"))
        attack_reward = (
            0.1 * (events["DEF_KILLED"] - events["ATK_KILLED"])
            + events["ATK_APPROACH"]
            - 0.5 * events["TIME_ELAPSE"]
            + events.get("ATK_BREACH", 0)
            - events.get("ATK_EXTINCT", 0)
        )
        rewards = {
            a: float(attack_reward if a.startswith("atk") else -attack_reward)
            for a in self.agents
        }
        terminated = {
            u.name: bool(done or u.hp <= 0) for u in units if u.name in active
        }
        truncated = {a: timeout and not terminated[a] for a in self.agents}
        terminated["__all__"] = done
        truncated["__all__"] = timeout
        # Return a final observation for bootstrapping at the time limit.
        self.agents = [a for a in self.agents if not terminated[a]]
        obs = self.get_obs()
        if timeout:
            self.agents = []
        if self.render_enabled:
            self.render()
        return obs, rewards, terminated, truncated, {}

    def log(self) -> dict:
        return {"events": self.events}

    def close(self):
        if self.render_enabled and self.sim is not None:
            cv2.destroyAllWindows()
            self.render_enabled = False

    def get_obs(self) -> dict[str, np.ndarray]:
        """観測を取得する."""

        def append_obs(
            obs: list[float],
            unit: SimpleBattlefieldUnit,
        ) -> list[float]:
            obs.append(unit.pos[0] / self.sim.depth)
            obs.append(unit.pos[1] / self.sim.width)
            obs.append(unit.hp / unit.max_hp)
            return obs

        def make_obs(
            blue_agents: list[SimpleBattlefieldUnit],
            red_agents: list[SimpleBattlefieldUnit],
        ) -> dict[str, np.ndarray]:
            """観測を生成する."""
            obs_dict = {}
            for idx, agent in enumerate(blue_agents):
                if agent.name not in self.agents:
                    continue
                obs = []
                for i in range(len(blue_agents)):
                    # 自分のindex番号を先頭に順番に観測を生成していく
                    unit = blue_agents[(idx + i) % len(blue_agents)]
                    obs = append_obs(obs, unit)

                for i in range(len(red_agents)):
                    # 相手はindex順に観測を生成
                    unit = red_agents[i]
                    obs = append_obs(obs, unit)

                obs_dict[agent.name] = np.asarray(obs, dtype=np.float32)
            return obs_dict

        atk_obs = make_obs(self.sim.atk_units, self.sim.def_units)
        def_obs = make_obs(self.sim.def_units, self.sim.atk_units)
        return atk_obs | def_obs

    def render(self, mode: str = "human") -> None:
        """opencvを使ってシミュレーションを可視化する."""
        if mode == "human":
            img_scale = 256
            field_delta = 10  # 余白のサイズ(delta + img_scale + delta)
            frame_width = int(self.sim.depth * img_scale + field_delta * 2)
            frame_height = int(self.sim.width * img_scale + field_delta * 2)
            field_height = int(self.sim.width * img_scale)
            field_width = int(self.sim.depth * img_scale)

            img = np.ones((frame_height, frame_width, 3), np.uint8) * 255
            img = cv2.rectangle(
                img,
                (field_delta, field_delta),
                (
                    field_width,
                    field_height,
                ),
                BLACK,
                2,
            )
            img = cv2.line(
                img,
                (int((self.sim.def_line) * img_scale + field_delta), field_delta),
                (int((self.sim.def_line) * img_scale + field_delta), field_height),
                BLUE,
                2,
            )
            for unit in self.sim.atk_units:
                img = cv2.circle(
                    img,
                    (int(unit.pos[0] * img_scale), int(unit.pos[1] * img_scale)),
                    int(unit.range * img_scale),
                    (0, 0, int(255 * unit.hp / unit.max_hp)),
                    2,
                )
                cv2.drawMarker(
                    img,
                    (int(unit.pos[0] * img_scale), int(unit.pos[1] * img_scale)),
                    (0, 0, int(255 * unit.hp / unit.max_hp)),
                    markerSize=15,
                )
            for unit in self.sim.def_units:
                img = cv2.circle(
                    img,
                    (int(unit.pos[0] * img_scale), int(unit.pos[1] * img_scale)),
                    int(unit.range * img_scale),
                    (int(255 * unit.hp / unit.max_hp), 0, 0),
                    2,
                )
                cv2.drawMarker(
                    img,
                    (int(unit.pos[0] * img_scale), int(unit.pos[1] * img_scale)),
                    (int(255 * unit.hp / unit.max_hp), 0, 0),
                    markerSize=15,
                )

            # OpenCV ウィンドウに表示
            cv2.imshow("SimpleBattleFieldViewer", img)
            # cv2.waitKey(int(1000 / fps))  # 描画間隔
            key = cv2.waitKey(RENDER_FPS) & 0xFF
            if key == ord("q"):
                self.close()
        else:
            raise NotImplementedError
