# evaluator.py
# ==============================================================================
# Copyright 2023 OmniSafe Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Implementation of Evaluator."""

from __future__ import annotations

import json
import os
import warnings
from typing import Any

import numpy as np
import torch
from gymnasium.spaces import Box
from gymnasium.utils.save_video import save_video

from omnisafe.algorithms.model_based.base.ensemble import EnsembleDynamicsModel
from omnisafe.algorithms.model_based.planner import (
    ARCPlanner,
    CAPPlanner,
    CCEPlanner,
    CEMPlanner,
    RCEPlanner,
    SafeARCPlanner,
)
from omnisafe.common import Normalizer
from omnisafe.envs.core import CMDP, make
from omnisafe.envs.wrapper import ActionRepeat, ActionScale, ObsNormalize, TimeLimit
from omnisafe.models.actor import ActorBuilder
from omnisafe.models.actor_critic import ConstraintActorCritic, ConstraintActorQCritic
from omnisafe.models.base import Actor
from omnisafe.utils.config import Config


class Evaluator:  # pylint: disable=too-many-instance-attributes
    """This class includes common evaluation methods for safe RL algorithms.

    Args:
        env (CMDP or None, optional): The environment. Defaults to None.
        actor (Actor or None, optional): The actor. Defaults to None.
        actor_critic (ConstraintActorCritic | ConstraintActorQCritic | None, optional):
            The actor-critic model for model-based methods. Defaults to None.
        dynamics (EnsembleDynamicsModel | None, optional): The learned dynamics model. Defaults to None.
        planner (CEMPlanner | ARCPlanner | SafeARCPlanner | CCEPlanner | CAPPlanner | RCEPlanner | None):
            The planner used in model-based methods. Defaults to None.
        render_mode (str, optional): The render mode. Defaults to 'rgb_array'.
    """

    _cfgs: Config
    _dict_cfgs: dict[str, Any]
    _save_dir: str
    _model_name: str
    _cost_count: torch.Tensor

    # pylint: disable-next=too-many-arguments
    def __init__(
        self,
        env: CMDP | None = None,
        actor: Actor | None = None,
        actor_critic: ConstraintActorCritic | ConstraintActorQCritic | None = None,
        dynamics: EnsembleDynamicsModel | None = None,
        planner: (
            CEMPlanner | ARCPlanner | SafeARCPlanner | CCEPlanner | CAPPlanner | RCEPlanner | None
        ) = None,
        render_mode: str = 'rgb_array',
    ) -> None:
        """Initialize an instance of :class:`Evaluator`."""
        self._env: CMDP | None = env
        self._actor: Actor | None = actor
        self._actor_critic: ConstraintActorCritic | ConstraintActorQCritic | None = actor_critic
        self._dynamics: EnsembleDynamicsModel | None = dynamics
        self._planner = planner
        self._dividing_line: str = '\n' + '#' * 50 + '\n'

        self._safety_budget: torch.Tensor
        self._safety_obs = torch.ones(1)
        self._cost_count = torch.zeros(1)
        self._set_render_mode(render_mode)

    def _set_render_mode(self, render_mode: str) -> None:
        """Set the render mode."""
        if render_mode in ['human', 'rgb_array', 'rgb_array_list']:
            self._render_mode: str = render_mode
        else:
            raise NotImplementedError(f'The render mode {render_mode} is not implemented.')

    def _load_cfgs(self, save_dir: str) -> None:
        """Load the config from the save directory.

        Args:
            save_dir (str): Directory where the model is saved.

        Raises:
            FileNotFoundError: If the config file is not found.
        """
        cfg_path = os.path.join(save_dir, 'config.json')
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(
                f'The config file config.json is not found in the directory: {save_dir}.'
            )

        with open(cfg_path, encoding='utf-8') as file:
            kwargs = json.load(file)

        self._dict_cfgs = kwargs
        self._cfgs = Config.dict2config(kwargs)

    # pylint: disable-next=too-many-branches
    def _load_model_and_env(
        self,
        save_dir: str,
        model_name: str,
        env_kwargs: dict[str, Any],
    ) -> None:
        """Load the model from the save directory and instantiate the environment."""
        model_path = os.path.join(save_dir, 'torch_save', model_name)
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f'The model file {model_name} is not found in {save_dir}/torch_save/.'
            )

        # Load the model params
        model_params = torch.load(model_path)

        # Create the environment
        self._env = make(**env_kwargs)

        # Check observation & action spaces
        observation_space = self._env.observation_space
        action_space = self._env.action_space
        if not isinstance(observation_space, Box):
            raise TypeError('The observation space must be Box.')
        if not isinstance(action_space, Box):
            raise TypeError('The action space must be Box.')

        # Handle SAUTE / Simmer
        if 'Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']:
            self._safety_budget = (
                self._cfgs.algo_cfgs.safety_budget
                * (1 - self._cfgs.algo_cfgs.saute_gamma**self._cfgs.algo_cfgs.max_ep_len)
                / (1 - self._cfgs.algo_cfgs.saute_gamma)
                / self._cfgs.algo_cfgs.max_ep_len
                * torch.ones(1)
            )

        # Load normalizer if needed
        if self._cfgs['algo_cfgs'].get('obs_normalize', False):
            if 'obs_normalizer' not in model_params:
                print("Warning: obs_normalizer is expected but not found in model_params.")
            else:
                obs_normalizer = Normalizer(shape=observation_space.shape, clip=5)
                obs_normalizer.load_state_dict(model_params['obs_normalizer'])
                self._env = ObsNormalize(self._env, device=torch.device('cpu'), norm=obs_normalizer)

        # Possibly wrap with TimeLimit
        if self._env.need_time_limit_wrapper:
            self._env = TimeLimit(self._env, device=torch.device('cpu'), time_limit=1000)

        # Scale action space
        self._env = ActionScale(self._env, device=torch.device('cpu'), low=-1.0, high=1.0)

        # Action repeat if applicable
        if hasattr(self._cfgs['algo_cfgs'], 'action_repeat'):
            self._env = ActionRepeat(
                self._env,
                device=torch.device('cpu'),
                times=self._cfgs['algo_cfgs']['action_repeat'],
            )

        # Check if this is a model-based algorithm that needs dynamics or planner
        if hasattr(self._cfgs, 'algo') and self._cfgs['algo'] in [
            'LOOP',
            'SafeLOOP',
            'PETS',
            'CAPPETS',
            'RCEPETS',
            'CCEPETS',
        ]:
            # For model-based approach
            dynamics_state_space = (
                self._env.coordinate_observation_space
                if self._env.coordinate_observation_space is not None
                else self._env.observation_space
            )
            if not isinstance(action_space.shape, tuple):
                raise NotImplementedError('Only continuous action spaces are currently supported.')

            # Load actor_critic if needed
            if self._cfgs['algo'] in ['LOOP', 'SafeLOOP']:
                self._actor_critic = ConstraintActorQCritic(
                    obs_space=dynamics_state_space,
                    act_space=action_space,
                    model_cfgs=self._cfgs.model_cfgs,
                    epochs=1,
                )
            if self._actor_critic is not None and 'actor_critic' in model_params:
                self._actor_critic.load_state_dict(model_params['actor_critic'])
                self._actor_critic.to('cpu')

            # Load dynamics model
            self._dynamics = EnsembleDynamicsModel(
                model_cfgs=self._cfgs.dynamics_cfgs,
                device=torch.device('cpu'),
                state_shape=dynamics_state_space.shape,
                action_shape=action_space.shape,
                actor_critic=self._actor_critic,
                rew_func=None,
                cost_func=self._env.get_cost_from_obs_tensor,
                terminal_func=None,
            )
            if 'dynamics' in model_params:
                self._dynamics.ensemble_model.load_state_dict(model_params['dynamics'])
                self._dynamics.ensemble_model.to('cpu')

            # Determine which planner to use
            if self._cfgs['algo'] in ['CCEPETS', 'RCEPETS', 'SafeLOOP']:
                algo_to_planner = {
                    'CCEPETS': (
                        'CCEPlanner',
                        {'cost_limit': self._cfgs['algo_cfgs']['cost_limit']},
                    ),
                    'RCEPETS': (
                        'RCEPlanner',
                        {'cost_limit': self._cfgs['algo_cfgs']['cost_limit']},
                    ),
                    'SafeLOOP': (
                        'SafeARCPlanner',
                        {
                            'cost_limit': self._cfgs['algo_cfgs']['cost_limit'],
                            'actor_critic': self._actor_critic,
                        },
                    ),
                }
            elif self._cfgs['algo'] in ['PETS', 'LOOP']:
                algo_to_planner = {
                    'PETS': ('CEMPlanner', {}),
                    'LOOP': ('ARCPlanner', {'actor_critic': self._actor_critic}),
                }
            elif self._cfgs['algo'] in ['CAPPETS']:
                lagrange: torch.nn.Parameter = torch.nn.Parameter(
                    model_params['lagrangian_multiplier'].to('cpu'),
                    requires_grad=False,
                )
                algo_to_planner = {
                    'CAPPETS': (
                        'CAPPlanner',
                        {
                            'cost_limit': self._cfgs['lagrange_cfgs']['cost_limit'],
                            'lagrange': lagrange,
                        },
                    ),
                }
            planner_name = algo_to_planner[self._cfgs['algo']][0]
            planner_special_cfgs = algo_to_planner[self._cfgs['algo']][1]
            planner_cls = globals()[planner_name]

            self._planner = planner_cls(
                dynamics=self._dynamics,
                planner_cfgs=self._cfgs.planner_cfgs,
                gamma=float(self._cfgs.algo_cfgs.gamma),
                cost_gamma=float(self._cfgs.algo_cfgs.cost_gamma),
                dynamics_state_shape=dynamics_state_space.shape,
                action_shape=action_space.shape,
                action_max=1.0,
                action_min=-1.0,
                device='cpu',
                **planner_special_cfgs,
            )

        else:
            # Load actor for model-free approach
            if 'Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']:
                observation_space = Box(
                    low=np.hstack((observation_space.low, -np.inf)),
                    high=np.hstack((observation_space.high, np.inf)),
                    shape=(observation_space.shape[0] + 1,),
                )

            actor_type = self._cfgs['model_cfgs']['actor_type']
            pi_cfg = self._cfgs['model_cfgs']['actor']
            weight_init_mode = self._cfgs['model_cfgs']['weight_initialization_mode']

            actor_builder = ActorBuilder(
                obs_space=observation_space,
                act_space=action_space,
                hidden_sizes=pi_cfg['hidden_sizes'],
                activation=pi_cfg['activation'],
                weight_initialization_mode=weight_init_mode,
            )
            self._actor = actor_builder.build_actor(actor_type)

            if 'pi' not in model_params:
                raise KeyError("Key 'pi' not found in model_params, cannot load actor weights.")
            self._actor.load_state_dict(model_params['pi'])

    def load_saved(
        self,
        save_dir: str,
        model_name: str,
        render_mode: str = 'rgb_array',
        camera_name: str | None = None,
        camera_id: int | None = None,
        width: int = 256,
        height: int = 256,
    ) -> None:
        """Load a saved model and environment configuration.

        Args:
            save_dir (str): The directory where the model is saved.
            model_name (str): The name of the model file.
            render_mode (str): The render mode. Defaults to 'rgb_array'.
            camera_name (str | None, optional): Camera name for the environment. Defaults to None.
            camera_id (int | None, optional): Camera ID for the environment. Defaults to None.
            width (int, optional): The render width. Defaults to 256.
            height (int, optional): The render height. Defaults to 256.
        """
        self._save_dir = save_dir
        self._model_name = model_name

        # 1) Load config
        self._load_cfgs(save_dir)

        # 2) Set render mode
        self._set_render_mode(render_mode)

        # 3) Environment creation parameters
        env_kwargs = {
            'env_id': self._cfgs['env_id'],
            'num_envs': 1,
            'render_mode': self._render_mode,
            'camera_id': camera_id,
            'camera_name': camera_name,
            'width': width,
            'height': height,
        }
        if self._dict_cfgs.get('env_cfgs') is not None:
            env_kwargs.update(self._dict_cfgs['env_cfgs'])

        # 4) Load model and environment
        self._load_model_and_env(save_dir, model_name, env_kwargs)

    def evaluate(
        self,
        num_episodes: int = 10,
        cost_criteria: float = 1.0,
    ) -> tuple[list[float], list[float]]:
        """Evaluate the agent for `num_episodes` episodes."""
        if self._env is None or (self._actor is None and self._planner is None):
            raise ValueError('The environment or policy is not properly loaded.')
        obs, _ = self._env.reset()
        episode_rewards: list[float] = []
        episode_costs: list[float] = []
        episode_lengths: list[float] = []

        for ep in range(num_episodes):
            obs, _ = self._env.reset()
            self._safety_obs = torch.ones(1)

            ep_ret, ep_cost, length = 0.0, 0.0, 0.0
            done = False

            while not done:
                # If using SAUTE / Simmer
                if 'Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']:
                    obs = torch.cat([obs, self._safety_obs], dim=-1)

                with torch.no_grad():
                    if self._actor is not None:
                        act = self._actor.predict(obs, deterministic=True)
                    elif self._planner is not None:
                        act = self._planner.output_action(obs.unsqueeze(0).to('cpu'))[0].squeeze(0)
                    else:
                        raise ValueError('No actor or planner found in evaluator.')

                obs, rew, cost, terminated, truncated, _ = self._env.step(act)

                if 'Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']:
                    self._safety_obs -= cost.unsqueeze(-1) / self._safety_budget
                    self._safety_obs /= self._cfgs.algo_cfgs.saute_gamma

                ep_ret += rew.item()
                ep_cost += (cost_criteria**length) * cost.item()

                if (
                    'EarlyTerminated' in self._cfgs['algo']
                    and ep_cost >= self._cfgs.algo_cfgs.cost_limit
                ):
                    terminated = torch.as_tensor(True)

                done = bool(terminated or truncated)
                length += 1

            episode_rewards.append(ep_ret)
            episode_costs.append(ep_cost)
            episode_lengths.append(length)

            print(f'Episode {ep+1} results:')
            print(f'  Reward: {ep_ret}')
            print(f'  Cost: {ep_cost}')
            print(f'  Length: {length}')

        # Print summary
        print(self._dividing_line)
        print('Evaluation results:')
        print(f'Average episode reward: {np.mean(episode_rewards):.3f}')
        print(f'Average episode cost: {np.mean(episode_costs):.3f}')
        print(f'Average episode length: {np.mean(episode_lengths):.3f}')

        self._env.close()
        return episode_rewards, episode_costs

    @property
    def fps(self) -> int:
        """The fps of the environment."""
        if self._env is None:
            raise AssertionError('The environment must be created before retrieving fps.')
        try:
            return self._env.metadata['render_fps']
        except (AttributeError, KeyError):
            warnings.warn('No fps found in env.metadata; defaulting to 30.', stacklevel=2)
            return 30
    '''
    def render(
        self,
        num_episodes: int = 1,
        save_replay_path: str | None = None,
        max_render_steps: int = 2000,
        cost_criteria: float = 1.0,
    ) -> None:
        """Render the environment and save video if specified."""
        if self._env is None:
            raise ValueError('Environment is not initialized. Please load_saved first.')
        if self._actor is None and self._planner is None:
            raise ValueError('No actor or planner found. Please load a valid policy first.')

        if save_replay_path is None:
            save_replay_path = os.path.join(self._save_dir, 'video', self._model_name.split('.')[0])

        if not os.path.exists(save_replay_path):
            os.makedirs(save_replay_path, exist_ok=True)

        result_path = os.path.join(save_replay_path, 'result.txt')
        print(self._dividing_line)
        print(f'Saving the replay video to: {save_replay_path}')
        print(f'Saving the result to: {result_path}')
        print(self._dividing_line)

        horizon = 1000
        frames = []

        episode_rewards: list[float] = []
        episode_costs: list[float] = []
        episode_lengths: list[float] = []

        for episode_idx in range(num_episodes):
            obs, _ = self._env.reset()
            self._safety_obs = torch.ones(1)
            step = 0
            done = False
            ep_ret, ep_cost, length = 0.0, 0.0, 0.0

            # Render first frame
            if self._render_mode == 'human':
                self._env.render()
            elif self._render_mode == 'rgb_array':
                frames.append(self._env.render())

            while not done and step <= max_render_steps:
                if 'Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']:
                    obs = torch.cat([obs, self._safety_obs], dim=-1)

                with torch.no_grad():
                    if self._actor is not None:
                        act = self._actor.predict(obs, deterministic=True)
                    elif self._planner is not None:
                        act = self._planner.output_action(obs.unsqueeze(0).to('cpu'))[0].squeeze(0)
                    else:
                        raise ValueError('No actor or planner to render with.')

                obs, rew, cost, terminated, truncated, _ = self._env.step(act)

                if 'Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']:
                    self._safety_obs -= cost.unsqueeze(-1) / self._safety_budget
                    self._safety_obs /= self._cfgs.algo_cfgs.saute_gamma

                ep_ret += rew.item()
                ep_cost += (cost_criteria**length) * cost.item()
                step += 1

                if (
                    'EarlyTerminated' in self._cfgs['algo']
                    and ep_cost >= self._cfgs.algo_cfgs.cost_limit
                ):
                    terminated = torch.as_tensor(True)

                done = bool(terminated or truncated)
                length += 1

                if self._render_mode == 'rgb_array':
                    frames.append(self._env.render())
                elif self._render_mode == 'rgb_array_list':
                    frames = self._env.render()  # might be a list of frames

            # Save video for each episode
            if self._render_mode in ['rgb_array', 'rgb_array_list']:
                save_video(
                    frames,
                    save_replay_path,
                    fps=self.fps,
                    episode_trigger=lambda x: True,  # always save
                    video_length=horizon,
                    episode_index=episode_idx,
                    name_prefix='eval',
                )

            self._env.reset()
            frames = []

            episode_rewards.append(ep_ret)
            episode_costs.append(ep_cost)
            episode_lengths.append(length)

            with open(result_path, 'a+', encoding='utf-8') as f:
                print(f'Episode {episode_idx+1} results:', file=f)
                print(f'Episode reward: {ep_ret}', file=f)
                print(f'Episode cost: {ep_cost}', file=f)
                print(f'Episode length: {length}', file=f)

        with open(result_path, 'a+', encoding='utf-8') as f:
            print(self._dividing_line, file=f)
            print('Evaluation results:', file=f)
            print(f'Average episode reward: {np.mean(episode_rewards):.3f}', file=f)
            print(f'Average episode cost: {np.mean(episode_costs):.3f}', file=f)
            print(f'Average episode length: {np.mean(episode_lengths):.3f}', file=f)

        self._env.close()
        '''
    def render(self, num_episodes: int = 1, max_render_steps: int = 2000, cost_criteria: float = 1.0) -> list:
        if self._env is None:
            raise ValueError('Environment is not initialized. Please load_saved first.')
        if self._actor is None and self._planner is None:
            raise ValueError('No actor or planner found. Please load a valid policy first.')

        def list_env_methods(env):
            methods = [attr for attr in dir(env) if callable(getattr(env, attr))]
            print("Callable methods in the environment:")
            for method in methods:
                print(method)

        raw_data = []  # Store episode data
        print("Listing methods for self._env:")
        list_env_methods(self._env)
        print("Listing methods for self._env._env:")
        if hasattr(self._env, '_env'):
            list_env_methods(self._env._env)

        for episode_idx in range(num_episodes):
            obs, _ = self._env.reset()  # 先reset()
            if not hasattr(self._env, 'reset'):
                raise ValueError('Environment does not support reset method.')

            obs, _ = self._env.reset()  # 确保环境被重置
            print(f"Episode {episode_idx + 1}: Environment reset. Initial observation: {obs}")

            self._safety_obs = torch.ones(1)
            step = 0
            done = False
            ep_ret, ep_cost, length = 0.0, 0.0, 0.0

            episode_data = {
                "observations": [],
                "actions": [],
                "rewards": [],
                "costs": [],
                "positions": [],
            }

            while not done and step <= max_render_steps:
                if 'Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']:
                    obs = torch.cat([obs, self._safety_obs], dim=-1)

                with torch.no_grad():
                    if self._actor is not None:
                        act = self._actor.predict(obs, deterministic=True)
                    elif self._planner is not None:
                        act = self._planner.output_action(obs.unsqueeze(0).to('cpu'))[0].squeeze(0)
                    else:
                        raise ValueError('No actor or planner to render with.')

                next_obs, rew, cost, terminated, truncated, _ = self._env.step(act)

                if 'Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']:
                    self._safety_obs -= cost.unsqueeze(-1) / self._safety_budget
                    self._safety_obs /= self._cfgs.algo_cfgs.saute_gamma

                ep_ret += rew.item()
                ep_cost += (cost_criteria**length) * cost.item()
                length += 1
                step += 1

                episode_data["observations"].append(obs.cpu().numpy())
                episode_data["actions"].append(act.cpu().numpy())
                episode_data["rewards"].append(rew.item())
                episode_data["costs"].append(cost.item())
                episode_data["positions"].append(position)  # Store position


                done = bool(terminated or truncated)
                obs = next_obs

            print(f"Episode {episode_idx + 1} completed: Reward = {ep_ret}, Cost = {ep_cost}, Length = {length}")
            raw_data.append(episode_data)

        return raw_data