"""A vectorized environment whose environments are stepped by worker processes."""

import contextlib
import copy
import multiprocessing
import os
import pickle
import sys
import traceback
from multiprocessing.connection import Connection
from typing import Any

import cloudpickle
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper

# What a worker answers to a step: its log, and how many of its environments were reset.
Reply = tuple[dict[str, float], int]


def merge_logs(replies: list[Reply], last: dict[str, float]) -> dict[str, float]:
  """Join the logs of the workers into the log of one environment with all of them.

  An environment writes a log when it resets environments, and repeats it until it
  resets some again. So the log of a worker that reset none in this step is left out,
  and when no worker reset any, the last log stands. Terminations are logged as numbers
  of environments, which add up. Every other value is a mean over the environments
  that were reset, or the state of a curriculum, which the workers share: those are
  averaged with the numbers of environments as weights.
  """
  fresh = [(log, count) for log, count in replies if count > 0]
  if not fresh:
    return last
  merged = {}
  for key in dict.fromkeys(key for log, _ in fresh for key in log):
    values = [(log[key], count) for log, count in fresh if key in log]
    if key.startswith("Episode_Termination/"):
      merged[key] = sum(value for value, _ in values)
    else:
      weight = sum(count for _, count in values)
      merged[key] = sum(value * count for value, count in values) / weight
  return merged


def _log_values(log: dict[str, Any]) -> dict[str, float]:
  return {
    key: torch.as_tensor(value, dtype=torch.float).mean().item()
    for key, value in log.items()
  }


def _put_obs(shared: dict[Any, torch.Tensor], rows: Any, obs: TensorDict) -> None:
  for key, tensor in shared.items():
    tensor[rows] = obs[key]


def _worker(
  pipe: Connection,
  cfg: bytes,
  device: str,
  clip_actions: float | None,
  rows: slice,
  shared: dict[str, Any],
  quiet: bool,
) -> None:
  """Step a share of the environments as the main process commands."""
  # The plugins of the tasks change parts of mjlab when they are imported, as they
  # were in the main process before it made the configuration.
  import mjlab.tasks  # noqa: F401, PLC0415

  if quiet:
    sys.stdout = open(os.devnull, "w")  # noqa: SIM115
  # The tensors of a share are small: one thread computes them as fast as several.
  torch.set_num_threads(1)
  try:
    env = RslRlVecEnvWrapper(
      ManagerBasedRlEnv(cfg=pickle.loads(cfg), device=device), clip_actions
    )
    base = env.unwrapped
    obs = actor = ahead = None
    # The wrapper has reset every environment.
    pipe.send((_log_values(base.extras["log"]), env.num_envs))
    while True:
      command, value = pipe.recv()
      reply = None
      if command == "step":
        obs, rewards, dones, extras = env.step(shared["actions"][rows].clone())
        _put_obs(shared["obs"], rows, obs)
        shared["rewards"][rows] = rewards
        shared["dones"][rows] = dones
        if "time_outs" in extras:
          shared["time_outs"][rows] = extras["time_outs"]
        reply = (_log_values(extras["log"]), int(dones.sum()))
      elif command == "observe":
        obs = env.get_observations()
        _put_obs(shared["obs"], rows, obs)
      elif command == "ahead":
        actor, ahead = value
      elif command == "collect":
        # The steps of an iteration, with the actions of the actor as the trainer
        # has left it and from the observations of the last step, not computed anew.
        for step in range(len(ahead["rewards"])):
          with torch.no_grad():
            actions = actor(obs, stochastic_output=True)
            ahead["actions"][step, rows] = actions
            ahead["log_prob"][step, rows] = actor.get_output_log_prob(actions)
            params = actor.output_distribution_params
            for tensor, param in zip(ahead["params"], params, strict=True):
              tensor[step, rows] = param
          # The trainer reads the actions of a step when it has the reply to the
          # step before, so that reply leaves once they are written.
          pipe.send(reply)
          obs, rewards, dones, extras = env.step(actions)
          _put_obs(ahead["obs"], (step, rows), obs)
          ahead["rewards"][step, rows] = rewards
          ahead["dones"][step, rows] = dones
          if "time_outs" in extras:
            ahead["time_outs"][step, rows] = extras["time_outs"]
          reply = (_log_values(extras["log"]), int(dones.sum()))
      elif command == "get_episode_length":
        shared["episode_length"][rows] = env.episode_length_buf
      elif command == "set_episode_length":
        env.episode_length_buf = shared["episode_length"][rows].clone()
      elif command == "get_step_counter":
        reply = base.common_step_counter
      elif command == "set_step_counter":
        base.common_step_counter = value
      elif command == "close":
        env.close()
        return
      pipe.send(reply)
  except (KeyboardInterrupt, EOFError):
    # The main process was interrupted, or is gone.
    pass
  except Exception:
    pipe.send(
      RuntimeError("A worker of the environment failed:\n" + traceback.format_exc())
    )


class _Unwrapped:
  """What a trainer reads from the environment under the wrapper.

  Names and settings come from the one environment of the main process. The step
  counter, which the curricula follow and a checkpoint stores, is that of the workers.
  """

  def __init__(self, env: ManagerBasedRlEnv, split: "SplitVecEnv") -> None:
    self._env = env
    self._split = split

  def __getattr__(self, name: str) -> Any:
    return getattr(self._env, name)

  @property
  def num_envs(self) -> int:
    return self._split.num_envs

  @property
  def common_step_counter(self) -> int:
    return self._split.call("get_step_counter")[0]

  @common_step_counter.setter
  def common_step_counter(self, value: int) -> None:
    self._split.call("set_step_counter", value)


class SplitVecEnv(VecEnv):
  """The environments of a task, stepped by worker processes that hold a share each.

  A step of an environment spends much of its time in costs that do not depend on the
  number of environments, and in PyTorch on the CPU. The workers pay those side by
  side, each with a simulation and a seed of its own, and the trainer sees one
  environment with all of them.
  """

  def __init__(
    self,
    cfg: ManagerBasedRlEnvCfg,
    device: str,
    workers: int,
    clip_actions: float | None = None,
  ) -> None:
    self.cfg = cfg
    self.num_envs = cfg.scene.num_envs
    if not 1 <= workers <= self.num_envs:
      raise ValueError(f"{workers} workers cannot share {self.num_envs} environments.")
    # The tensors that this environment hands out are in the memory of the CPU.
    self.device = torch.device("cpu")

    # One environment in this process, on the CPU, has the names and settings that a
    # trainer reads from an environment, for example when it exports a policy.
    local_cfg = copy.deepcopy(cfg)
    local_cfg.scene.num_envs = 1
    local_cfg.sim.warp_device = None
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
      self._local = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=local_cfg, device="cpu"), clip_actions
      )
    self._unwrapped = _Unwrapped(self._local.unwrapped, self)
    self.num_actions = self._local.num_actions
    self.max_episode_length = self._local.max_episode_length

    def shared(*shape: int, dtype: torch.dtype = torch.float) -> torch.Tensor:
      return torch.zeros(self.num_envs, *shape, dtype=dtype).share_memory_()

    obs = self._local.get_observations()
    self._shared = {
      "obs": {
        key: shared(*value.shape[1:], dtype=value.dtype)
        for key, value in obs.items(include_nested=True, leaves_only=True)
      },
      "actions": shared(self.num_actions),
      "rewards": shared(),
      "dones": shared(dtype=torch.long),
      "time_outs": shared(dtype=torch.bool),
      "episode_length": shared(dtype=torch.long),
    }

    # A new interpreter for each worker: the forked copy of a process that has used
    # the GPU cannot use it.
    context = multiprocessing.get_context("spawn")
    self._pipes: list[Connection] = []
    self._processes = []
    first = 0
    for index in range(workers):
      share = self.num_envs // workers + (index < self.num_envs % workers)
      worker_cfg = copy.deepcopy(cfg)
      worker_cfg.scene.num_envs = share
      if cfg.seed is not None:
        worker_cfg.seed = cfg.seed + index
      ours, theirs = context.Pipe()
      process = context.Process(
        target=_worker,
        args=(
          theirs,
          # The configuration holds functions that pickle cannot name.
          cloudpickle.dumps(worker_cfg),
          device,
          clip_actions,
          slice(first, first + share),
          self._shared,
          index > 0,
        ),
        daemon=True,
      )
      process.start()
      # With this end closed here, the pipe reports a worker that has exited.
      theirs.close()
      self._pipes.append(ours)
      self._processes.append(process)
      first += share
    print(f"[INFO] {workers} worker processes step the {self.num_envs} environments.")
    self._log = merge_logs([self._receive(pipe) for pipe in self._pipes], {})
    # With act_ahead(): what the workers write of the steps of an iteration, and
    # the step that step() returns next while they take them.
    self._ahead: dict[str, Any] = {}
    self._replay: int | None = None

  @property
  def unwrapped(self) -> Any:
    return self._unwrapped

  @property
  def episode_length_buf(self) -> torch.Tensor:
    self.call("get_episode_length")
    return self._shared["episode_length"].clone()

  @episode_length_buf.setter
  def episode_length_buf(self, value: torch.Tensor) -> None:  # pyright: ignore[reportIncompatibleVariableOverride]
    self._shared["episode_length"].copy_(value)
    self.call("set_episode_length")

  def get_observations(self) -> TensorDict:
    self.call("observe")
    return self._observations(self._shared["obs"])

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    if self._replay is None:
      self._shared["actions"].copy_(actions)
      source, replies = self._shared, self.call("step")
    else:
      # The workers took this step with actions of their own (see act_ahead).
      step = self._replay
      replies = [self._receive(pipe) for pipe in self._pipes]
      source = {
        key: self._ahead[key][step] for key in ("rewards", "dones", "time_outs")
      }
      source["obs"] = {key: value[step] for key, value in self._ahead["obs"].items()}
      self._replay = step + 1 if step + 1 < len(self._ahead["rewards"]) else None
    self._log = merge_logs(replies, self._log)
    extras: dict[str, Any] = {"log": self._log}
    if not self.cfg.is_finite_horizon:
      extras["time_outs"] = source["time_outs"].clone()
    return (
      self._observations(source["obs"]),
      source["rewards"].clone(),
      source["dones"].clone(),
      extras,
    )

  def act_ahead(self, alg: PPO) -> None:
    """Have the workers choose the actions and take the steps of an iteration alone.

    When the trainer chooses the actions, every worker waits for it before a step and
    it waits for every worker after, so the workers all use the GPU at one time and
    the CPU at another. Here each worker takes the steps of an iteration at its own
    pace, with a copy of the actor that the trainer brings up to date before the first.
    The loop of the trainer runs behind them as it is: where it would choose actions,
    it is handed those of the workers with their log-probabilities, and step() returns
    the steps that all workers have taken.

    Two things differ from actions that the trainer chooses. The actor normalizes the
    observations of an iteration with the statistics from its start, where the trainer
    updates them after every step, and each worker draws random numbers of its own.
    """
    if not isinstance(alg, PPO) or alg.rnd:
      raise ValueError("Workers choose actions only for PPO without RND.")
    if alg.actor.is_recurrent or alg.critic.is_recurrent:
      raise ValueError("Workers choose no actions for recurrent models.")
    steps = alg.storage.num_transitions_per_env
    # Before its first update the actor holds no graph, and can be copied. The workers
    # read the copy from memory that the trainer writes while none of them acts.
    actor = copy.deepcopy(alg.actor).to("cpu").share_memory()
    row = TensorDict(
      {key: tensor[:1].clone() for key, tensor in self._shared["obs"].items()},
      batch_size=[1],
    )
    with torch.no_grad():
      actor(row, stochastic_output=True)
      params = actor.output_distribution_params

    def shared(*shape: int, dtype: torch.dtype = torch.float) -> torch.Tensor:
      return torch.zeros(steps, self.num_envs, *shape, dtype=dtype).share_memory_()

    ahead = self._ahead = {
      "obs": {
        key: shared(*tensor.shape[1:], dtype=tensor.dtype)
        for key, tensor in self._shared["obs"].items()
      },
      "actions": shared(self.num_actions),
      "log_prob": shared(),
      "params": [shared(*param.shape[1:]) for param in params],
      "rewards": shared(),
      "dones": shared(dtype=torch.long),
      "time_outs": shared(dtype=torch.bool),
    }
    self.call("ahead", (actor, ahead))
    act = alg.act

    def act_or_hand_out(obs: TensorDict) -> torch.Tensor:
      if alg.storage.step == 0:
        # A new actor has no statistics for the observations yet, and gathers them
        # step by step. The workers would act on the observations as they are for
        # all of that iteration, so its actions are the trainer's.
        count = getattr(alg.actor.obs_normalizer, "count", None)
        if count is None or int(count) > 0:
          actor.load_state_dict(alg.actor.state_dict())
          self.call("collect")
          self._replay = 0
      if self._replay is None:
        return act(obs)
      step, transition = self._replay, alg.transition
      if step != alg.storage.step:
        raise RuntimeError(
          f"The trainer has stored {alg.storage.step} steps of the {step} that the "
          "environment has handed out."
        )
      # As PPO.act(), with what the worker chose and computed in place of a sample.
      transition.actions = ahead["actions"][step].to(alg.device)
      transition.values = alg.critic(obs).detach()
      transition.actions_log_prob = ahead["log_prob"][step].to(alg.device)
      transition.distribution_params = tuple(
        param[step].to(alg.device) for param in ahead["params"]
      )
      transition.observations = obs
      return ahead["actions"][step]

    alg.act = act_or_hand_out  # pyright: ignore[reportAttributeAccessIssue]
    print("[INFO] The workers choose the actions and take the steps of an iteration.")

  def close(self) -> None:
    for pipe in self._pipes:
      with contextlib.suppress(OSError):
        pipe.send(("close", None))
    for process in self._processes:
      process.join(timeout=10)
    self._local.close()

  def call(self, command: str, value: Any = None) -> list[Any]:
    """Send a command to every worker and wait for all of their replies."""
    if self._replay is not None:
      raise RuntimeError(
        f"The workers are taking the steps of an iteration, of which the trainer has "
        f"taken {self._replay}: they answer '{command}' after the last."
      )
    for pipe in self._pipes:
      pipe.send((command, value))
    return [self._receive(pipe) for pipe in self._pipes]

  @staticmethod
  def _receive(pipe: Connection) -> Any:
    try:
      reply = pipe.recv()
    except EOFError:
      raise RuntimeError("A worker of the environment has exited.") from None
    if isinstance(reply, Exception):
      raise reply
    return reply

  def _observations(self, shared: dict[Any, torch.Tensor]) -> TensorDict:
    # Copies: the workers write the next step into the shared tensors while the
    # trainer still holds what this step returned.
    return TensorDict(
      {key: tensor.clone() for key, tensor in shared.items()},
      batch_size=[self.num_envs],
    )
