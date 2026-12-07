# -*- coding: utf-8 -*-
# EvoCond: Preserving Conditional Tool Relations for Co-Evolving Language Agents

# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
'\nPPO Trainer with Ray-based single controller.\nThis trainer supports model-agonistic model initialization with huggingface\n'
import time
import json
import sys
import os
import uuid
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Optional

import numpy as np
import ray
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import algorithms as core_algos
from verl.trainer.ppo.algorithms import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metrics import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.checkpoint.checkpoint import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.debug import marked_timer
from verl.utils.metric import (
    reduce_metrics,
)
from verl.utils.balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.functionals import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger

WorkerType = type[Worker]

def validation_question_metadata(non_tensor_batch, expected_size):
    """Keep original questions aligned after repeat, without parsing templates."""
    from hashlib import sha256
    import unicodedata
    values = non_tensor_batch.get("question")
    if values is None:
        raise ValueError("Validation export needs original question metadata; template guessing is disabled")
    if len(values) != expected_size:
        raise ValueError("Validation question metadata length does not match the repeated batch")
    questions, hashes = [], []
    for question in values:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Validation question metadata must contain nonempty strings")
        normalized = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
        questions.append(question)
        hashes.append(sha256(normalized.encode("utf-8")).hexdigest())
    return {"question": questions, "question_sha256": hashes}

class Role(Enum):
    '\n    To create more roles dynamically, you can subclass Role and add new members\n    '

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6
    RewardRolloutRef = 7

@dataclass
class ResourcePoolManager:
    '\n    Define a resource pool specification. Resource pool will be initialized first.\n    '

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        'Create Ray resource pools for distributed training.\n\n        Initializes resource pools based on the resource pool specification,\n        with each pool managing GPU resources across multiple nodes.\n        For FSDP backend, uses max_colocate_count=1 to merge WorkerGroups.\n        For Megatron backend, uses max_colocate_count>1 for different models.\n        '
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        # self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {
            node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0)
            for node, node_info in node_available_resources.items()
        }

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum(
            [n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes]
        )
        if total_available_gpus < total_required_gpus:
            raise ValueError(
                f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}"
            )

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(
                    f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}"
                    + "cannot be satisfied in this ray cluster"
                )

def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    'Apply KL penalty to the token-level rewards.\n\n    This function computes the KL divergence between the reference policy and current policy,\n    then applies a penalty to the token-level rewards based on this divergence.\n\n    Args:\n        data (DataProto): The data containing batched model outputs and inputs.\n        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.\n        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".\n\n    Returns:\n        tuple: A tuple containing:\n            - The updated data with token-level rewards adjusted by KL penalty\n            - A dictionary of metrics related to the KL penalty\n    '
    response_mask = data.batch["response_mask"]
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics

def compute_response_mask(data: DataProto):
    "Compute the attention mask for the response part of the sequence.\n\n    This function extracts the portion of the attention mask that corresponds to the model's response,\n    which is used for masking computations that should only apply to response tokens.\n\n    Args:\n        data (DataProto): The data containing batched model outputs and inputs.\n\n    Returns:\n        torch.Tensor: The attention mask for the response tokens.\n    "
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]

def compute_advantage(
    data: DataProto,
    adv_estimator: AdvantageEstimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[AlgoConfig] = None,
) -> DataProto:
    'Compute advantage estimates for policy optimization.\n\n    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.\n    The advantage estimates are used to guide policy optimization in RL algorithms.\n\n    Args:\n        data (DataProto): The data containing batched model outputs and inputs.\n        adv_estimator (AdvantageEstimator): The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).\n        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.\n        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.\n        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.\n        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in\n            GRPO. Defaults to True.\n        config (dict, optional): Configuration dictionary for algorithm settings. Defaults to None.\n\n    Returns:\n        DataProto: The updated data with computed advantages and returns.\n    '
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    if adv_estimator == AdvantageEstimator.GAE:
        # Compute advantages and returns using Generalized Advantage Estimation (GAE)
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.pf_ppo.reweight_method,
                config.pf_ppo.weight_pow,
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        grpo_calculation_mask = data.batch["response_mask"]
        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GiGPO:
        grpo_calculation_mask = data.batch["response_mask"]

        step_rewards = None
        if "step_rewards" in data.batch:
            step_rewards = data.batch["step_rewards"]
            # Convert to numpy if needed because GiGPO algo logic might manipulate it as array or tensor
            # The error previously showed mismatch in sizes, likely because step_rewards was not concatenated across GPUs/workers
            # If it's in data.batch (Tensor), it is already concatenated.
        elif "step_rewards" in data.non_tensor_batch:
            # Fallback for old behavior or single worker
            step_rewards = data.non_tensor_batch["step_rewards"]

        # Ensure it is a Tensor on correct device for arithmetic in core_algos
        if step_rewards is not None and not isinstance(step_rewards, torch.Tensor):
             step_rewards = torch.as_tensor(step_rewards, device=data.batch["response_mask"].device)

        advantages, returns = core_algos.compute_gigpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch.get("traj_index", data.non_tensor_batch.get("uid")),
            step_rewards=step_rewards,
            anchor_obs=data.non_tensor_batch.get("anchor_obs"),
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        # handle all other adv estimator type other than GAE and GRPO
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        adv_kwargs = {
            "token_level_rewards": data.batch["token_level_rewards"],
            "response_mask": data.batch["response_mask"],
            "config": config,
        }
        if "uid" in data.non_tensor_batch:  # optional
            adv_kwargs["index"] = data.non_tensor_batch["uid"]
        if "index" in data.non_tensor_batch:  # alternate group id
            adv_kwargs.setdefault("index", data.non_tensor_batch["index"])
        if "traj_index" in data.non_tensor_batch:
            adv_kwargs["traj_index"] = data.non_tensor_batch["traj_index"]

        # Check for step_rewards in both batch (Tensor) and non_tensor_batch (numpy/list)
        step_rewards = None
        if "step_rewards" in data.batch:
            step_rewards = data.batch["step_rewards"]
        elif "step_rewards" in data.non_tensor_batch:
            step_rewards = data.non_tensor_batch["step_rewards"]
            if not isinstance(step_rewards, torch.Tensor):
                step_rewards = torch.as_tensor(
                    step_rewards, device=data.batch["response_mask"].device
                )

        if step_rewards is not None:
            adv_kwargs["step_rewards"] = step_rewards

        if "anchor_obs" in data.non_tensor_batch:
            adv_kwargs["anchor_obs"] = data.non_tensor_batch["anchor_obs"]
        if "reward_baselines" in data.batch:  # optional
            adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]

        # calculate advantage estimator
        advantages, returns = adv_estimator_fn(**adv_kwargs)
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    return data

class RayPPOTrainer:
    'Distributed PPO trainer using Ray for scalable reinforcement learning.\n\n    This trainer orchestrates distributed PPO training across multiple nodes and GPUs,\n    managing actor rollouts, critic training, and reward computation with Ray backend.\n    Supports various model architectures including FSDP, Megatron, and vLLM integration.\n    '

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
        env_object=None,
    ):
        '\n        Initialize distributed PPO trainer with Ray backend.\n        Note that this trainer runs on the driver process on a single CPU/GPU node.\n\n        Args:\n            config: Configuration object containing training parameters.\n            tokenizer: Tokenizer used for encoding and decoding text.\n            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.\n            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.\n            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.\n            processor: Optional data processor, used for multimodal data\n            reward_fn: Function for computing rewards during training.\n            val_reward_fn: Function for computing rewards during validation.\n            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.\n            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.\n            collate_fn: Function to collate data samples into batches.\n            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.\n            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to None.\n        '

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.env_object = env_object
        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.use_reward_rollout = Role.RewardRolloutRef in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = config.actor_rollout_ref.model.get("lora_rank", 0) > 0

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.GRPO_PASSK,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.OPO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
            AdvantageEstimator.GPG,
            AdvantageEstimator.GiGPO,
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError
        if config.trainer.val_only:
            self.use_critic = False

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _validate_config(self):
        config = self.config
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes
        if config.actor_rollout_ref.actor.strategy == "megatron":
            model_parallel_size = (
                config.actor_rollout_ref.actor.megatron.tensor_model_parallel_size
                * config.actor_rollout_ref.actor.megatron.pipeline_model_parallel_size
            )
            assert (
                n_gpus % (model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size) == 0
            ), (
                f"n_gpus ({n_gpus}) must be divisible by model_parallel_size ({model_parallel_size}) times "
                f"context_parallel_size ({config.actor_rollout_ref.actor.megatron.context_parallel_size})"
            )
            megatron_dp = n_gpus // (
                model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size
            )
            minimal_bsz = megatron_dp * config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu
        else:
            minimal_bsz = n_gpus

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % minimal_bsz == 0, (
            f"real_train_batch_size ({real_train_batch_size}) must be divisible by minimal possible batch size "
            f"({minimal_bsz})"
        )

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            "Validate mutually exclusive micro batch size configuration options.\n\n            Ensures that users don't set both deprecated micro_batch_size and\n            the new micro_batch_size_per_gpu parameters simultaneously.\n\n            Args:\n                mbs: Deprecated micro batch size parameter value.\n                mbs_per_gpu: New micro batch size per GPU parameter value.\n                name (str): Configuration section name for error messages.\n\n            Raises:\n                ValueError: If both parameters are set or neither is set.\n            "
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(
                        f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'."
                    )

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(
                        f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove "
                        f"'{name}.{param}' because only '*_{param_per_gpu}' is supported (the former is deprecated)."
                    )

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
                # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(
                config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic"
            )

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(
                config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model"
            )

        # Actor
        # check if train_batch_size is larger than ppo_mini_batch_size
        # if NOT dynamic_bsz, we must ensure:
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert (
                    config.actor_rollout_ref.actor.ppo_mini_batch_size
                    % config.actor_rollout_ref.actor.ppo_micro_batch_size
                    == 0
                )
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        if self.config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")

        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"} and (
            config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1
            or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1
        ):
            assert config.actor_rollout_ref.model.use_remove_padding, (
                "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."
            )

        if self.use_critic and config.critic.strategy in {"fsdp", "fsdp2"}:
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding, (
                    "When using sequence parallelism for critic, you must enable `use_remove_padding`."
                )

        if config.data.get("val_batch_size", None) is not None:
            print(
                "WARNING: val_batch_size is deprecated."
                + " Validation datasets are sent to inference engines as a whole batch,"
                + " which will schedule the memory themselves."
            )

        # check eval config
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, (
                "validation gen temperature should be greater than 0 when enabling do_sample"
            )

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler: Optional[Sampler]):
        '\n        Creates the train and validation dataloaders.\n        '
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.train import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(
                self.config.data.train_files, self.config.data, self.tokenizer, self.processor
            )
        if val_dataset is None:
            val_dataset = create_rl_dataset(
                self.config.data.val_files, self.config.data, self.tokenizer, self.processor
            )
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.reinforcement import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        num_workers = self.config.data["dataloader_num_workers"]

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=num_workers,
            drop_last=not bool(self.config.trainer.get('teacher_collect_mode') or self.config.data.get('keep_tail', False)),
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=num_workers,
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: "
            f"{len(self.val_dataloader)}"
        )

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")
        actor_training_steps = total_training_steps
        runtime_path = self.config.actor_rollout_ref.env.get('runtime_config_path')
        if runtime_path:
            from control.runtime import load_config
            runtime_config = load_config(runtime_path)
            count = runtime_config.get('actor_batches', runtime_config.get('contextual', {}).get('frozen_batches', 1))
            if runtime_config.get('contextual') is not None or count > 1:
                if runtime_config.get('epoch_batches') is not None and runtime_config['epoch_batches'] != len(self.train_dataloader):
                    raise ValueError('Actual dataloader size differs from the frozen study schedule')
                if not self.config.data.get('keep_tail', False) and (len(self.train_dataloader) % count or total_training_steps % count):
                    raise ValueError('Native dataloader must end on a frozen actor-memory barrier')
                if total_training_steps != len(self.train_dataloader)*self.config.trainer.total_epochs:
                    raise ValueError('Study windows require full declared epochs, not an implicit step truncation')
                actor_training_steps = ((len(self.train_dataloader)+count-1)//count)*self.config.trainer.total_epochs

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = actor_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = actor_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        lines = []
        for i in range(n):
            entry = {k: v[i] for k, v in base_data.items()}
            lines.append(json.dumps(entry, ensure_ascii=False))

        with open(filename, "w") as f:
            f.write("\n".join(lines) + "\n")

        print(f"Dumped generations to {filename}")

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _validate(self):
        probe_path = self.config.actor_rollout_ref.env.get('search_probe_path')
        probe, search_rows = None, {}
        if probe_path:
            from pathlib import Path
            from control.contracts import publish_chunks, strict_json
            if (not self.config.trainer.val_only or self.async_rollout_mode
                    or self.config.actor_rollout_ref.env.get('evaluation_split') != 'validation'):
                raise ValueError('Search probes require synchronous validation-only execution')
            probe_path = Path(probe_path)
            probe = strict_json(probe_path.read_text(encoding='utf-8'), max_text=64*1024*1024)
            probe_actor = self._method_actor()
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []
        sample_turns = []
        sample_question_metadata = {"question": [], "question_sha256": []}

        validation_samples = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)
            if probe is not None:
                tasks = validation_question_metadata(test_batch.non_tensor_batch, len(test_batch))['question_sha256']
                indices = [index for index, task in enumerate(tasks) if task in probe['prefixes']]
                if not indices:
                    continue
                test_batch = test_batch.select_idxs(indices)

            # repeat test batch
            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True
            )

            # we only do validation on rule-based rm
            if probe is None and self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]

            current_batch_inputs = input_texts.copy()
            sample_inputs.extend(input_texts)
            current_question_metadata = validation_question_metadata(test_batch.non_tensor_batch, len(input_texts))
            for key, values in current_question_metadata.items():
                sample_question_metadata[key].extend(values)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_data" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
                non_tensor_batch_keys_to_pop.append("multi_modal_inputs")
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            if "interaction_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("interaction_kwargs")
            if "agent_name" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("agent_name")
            if "question" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("question")
            if "mcp_worthiness" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("mcp_worthiness")
            if "tool_call_count" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tool_call_count")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
                "global_steps": self.global_steps,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            size_divisor = (
                self.actor_rollout_wg.world_size
                if not self.async_rollout_mode
                else self.config.actor_rollout_ref.rollout.agent.num_workers
            )
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            if self.async_rollout_mode:
                self.async_rollout_manager.wake_up()
                test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)
                self.async_rollout_manager.sleep()
            else:
                if self.config.actor_rollout_ref.rollout.max_turns is None:
                    test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
                else:
                    test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences_loop(test_gen_batch_padded)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]

            current_batch_outputs = output_texts.copy()
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True
            if probe is not None:
                identities = list(test_batch.non_tensor_batch['runtime_episode_id'])
                receipts = ray.get(probe_actor.runtime_search_reports.remote(identities))
                tasks = current_question_metadata['question_sha256']
                for task, receipt in zip(tasks, receipts, strict=True):
                    if task in search_rows or receipt['search_probe']['task'] != task:
                        raise ValueError('Probe evidence is missing, duplicated or attached to another question')
                    search_rows[task] = dict(receipt, question_sha256=task)
                self._method_complete(test_batch, {}, 'validation')
                continue

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            evaluation_split = self.config.actor_rollout_ref.env.get('evaluation_split', 'validation')
            self._method_complete(test_batch, {}, evaluation_split)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()

            current_batch_scores = scores.copy()
            sample_scores.extend(scores)
            if not (len(current_batch_inputs) == len(current_batch_outputs) == len(current_batch_scores)):
                raise ValueError("Validation outputs/scores no longer align with original question metadata")

            current_batch_data_sources = test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0])

            for i, (input_text, output_text, score) in enumerate(zip(current_batch_inputs, current_batch_outputs, current_batch_scores)):
                sample_data = {
                    "input": input_text,
                    "question": current_question_metadata["question"][i],
                    "question_sha256": current_question_metadata["question_sha256"][i],
                    "output": output_text,
                    "score": score,
                    "data_source": current_batch_data_sources[i] if i < len(current_batch_data_sources) else "unknown",
                    "batch_index": len(validation_samples) // len(current_batch_inputs),
                    "sample_index": i
                }

                if "reward_extra_info" in result:
                    for key, lst in result["reward_extra_info"].items():
                        if i < len(lst):
                            sample_data[f"extra_{key}"] = lst[i]

                validation_samples.append(sample_data)

            reward_extra_infos_dict["reward"].extend(scores)
            print(f"len reward_extra_infos_dict['reward']: {len(reward_extra_infos_dict['reward'])}")
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)
                    print(f"len reward_extra_infos_dict['{key}']: {len(reward_extra_infos_dict[key])}")

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])

            data_source_lst.append(current_batch_data_sources)

        if probe is not None:
            if search_rows.keys() != probe['prefixes'].keys():
                raise ValueError('Not all declared validation questions were executed')
            publish_chunks(probe_path.parent/'search.jsonl',
                ((json.dumps(search_rows[task], sort_keys=True, allow_nan=False)+'\n').encode('utf-8')
                 for task in sorted(search_rows)))
            return {'val-aux/search/questions': len(search_rows)}
        self._save_validation_samples(validation_samples)

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                scores=sample_scores,
                reward_extra_infos_dict={**reward_extra_infos_dict, **sample_question_metadata},
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_inputs, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict["val-aux/num_turns/min"] = sample_turns.min()
            metric_dict["val-aux/num_turns/max"] = sample_turns.max()
            metric_dict["val-aux/num_turns/mean"] = sample_turns.mean()

        return metric_dict

    def _save_validation_samples(self, validation_samples):
        'Write validation samples to disk.'
        import json
        import os
        from datetime import datetime

        val_data_dir = self.config.trainer.default_local_dir

        if val_data_dir is None:

            val_data_dir = "validation_samples"
            print(f"Warning: default_local_dir not configured, using default: {val_data_dir}")
        else:

            val_data_dir = os.path.join(val_data_dir, "validation_samples")

        try:
            os.makedirs(val_data_dir, exist_ok=True)
            print(f"Validation data directory: {val_data_dir}")
        except Exception as e:
            print(f"Failed to create directory {val_data_dir}: {e}")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        json_path = os.path.join(val_data_dir, f"validation_samples_{timestamp}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(validation_samples, f, ensure_ascii=False, indent=2)

        try:
            import pandas as pd
            csv_path = os.path.join(val_data_dir, f"validation_samples_{timestamp}.csv")
            df = pd.DataFrame(validation_samples)
            df.to_csv(csv_path, index=False, encoding='utf-8', escapechar='\\')
            print(f"Validation samples saved to: {json_path} and {csv_path}")
        except ImportError:
            print(f"Validation samples saved to: {json_path}")

        print(f"Total validation samples: {len(validation_samples)}")
        if validation_samples:
            avg_score = sum(sample['score'] for sample in validation_samples) / len(validation_samples)
            print(f"Average score: {avg_score:.4f}")

            data_source_counts = {}
            for sample in validation_samples:
                source = sample.get('data_source', 'unknown')
                data_source_counts[source] = data_source_counts.get(source, 0) + 1
            print(f"Data source distribution: {data_source_counts}")

    def init_workers(self):
        'Initialize distributed training workers using Ray backend.\n\n        Creates:\n        1. Ray resource pools from configuration\n        2. Worker groups for each role (actor, critic, etc.)\n        '
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
                profile_option=self.config.trainer.npu_profile.options,
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        if self.use_reward_rollout:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardRolloutRef)
            reward_rollout_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.RewardRolloutRef],
                                                      config=self.config.reward_rollout,
                                                      role='reward_rollout')
            self.resource_pool_to_cls[resource_pool]['reward_rollout'] = reward_rollout_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role="ref",
                profile_option=self.config.trainer.npu_profile.options,
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.trainer, "profile_steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.trainer, "profile_steps")
            assert OmegaConf.select(self.config.trainer, "worker_nsight_options") is not None, (
                "worker_nsight_options must be set when profile_steps is set"
            )
            wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                OmegaConf.select(self.config.trainer, "worker_nsight_options")
            )
        wg_kwargs["device_name"] = self.device_name

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            # from verl.experimental.agent_loop import AgentLoopManager

            # self.async_rollout_mode = True
            # self.async_rollout_manager = AgentLoopManager(
            #     config=self.config,
            #     worker_group=self.actor_rollout_wg,
            #     env_object=self.env_object
            # )
            from verl.workers.rollout.server import AsyncLLMServerManager

            self.async_rollout_mode = True
            self.async_rollout_manager = AsyncLLMServerManager(
                config=self.config,
                worker_group=self.actor_rollout_wg,
                env_object=self.env_object
            )

        if self.use_reward_rollout:
            print(f"Preparing to initialize reward_rollout_wg. Keys in all_wg: {all_wg.keys()}")
            try:
                self.reward_rollout_wg = all_wg['reward_rollout']
                print(f"Starting reward_rollout_wg.init_model()")
                self.reward_rollout_wg.init_model()
                print(f"Finished reward_rollout_wg.init_model() successfully")
            except Exception as e:
                import traceback
                print(f"Error initializing reward_rollout_wg: {e}")
                print(traceback.format_exc())
                raise

            self.reward_fn.set_reward_rollout_wg(self.reward_rollout_wg)
            self.val_reward_fn.set_reward_rollout_wg(self.reward_rollout_wg)

            from verl.utils.fs import copy_to_local
            from verl.utils import hf_tokenizer
            reward_local_path = copy_to_local(self.config.reward_rollout.rollout.model_name)
            reward_tokenizer = hf_tokenizer(reward_local_path, trust_remote_code=False)
            self.reward_fn.set_reward_tokenizer(reward_tokenizer)
            self.val_reward_fn.set_reward_tokenizer(reward_tokenizer)

    def _method_actor(self):
        if not self.config.actor_rollout_ref.env.get('runtime_config_path'):
            return None
        actor = ray.get_actor('centralized_tool_actor')
        from control.runtime import load_config
        from control.dynamic import digest
        expected = digest(load_config(self.config.actor_rollout_ref.env.runtime_config_path))
        if ray.get(actor.runtime_identity.remote()) != expected:
            raise RuntimeError('Existing Ray tool actor belongs to a different arm/run')
        return actor

    def _method_complete(self, batch, extra_info, split):
        actor = self._method_actor()
        if actor is None:
            return
        from control.runtime import reward_outcomes
        identities = batch.non_tensor_batch.get('runtime_episode_id')
        if identities is None or len(identities) != len(batch):
            raise ValueError('Official rollout output is missing aligned runtime episode identities')
        outcomes = reward_outcomes(extra_info, len(identities)) if split == 'train' else [None] * len(identities)
        schedule = ray.get(actor.runtime_complete_batch.remote(list(identities), outcomes, split))
        if split == 'train' and schedule is not None:
            self._contextual_schedule = schedule

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )
        method_actor = self._method_actor()
        if method_actor is not None and os.path.exists(local_global_step_folder):
            raise FileExistsError('Preserve the existing paired checkpoint directory before replaying this step')

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        if method_actor is not None:
            ray.get(method_actor.runtime_save.remote(os.path.join(local_global_step_folder, 'method_runtime')))
            from control.runtime import seal_checkpoint
            seal_checkpoint(local_global_step_folder)

        # Advance the latest pointer only after the complete paired commit.
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        import tempfile
        descriptor, temporary = tempfile.mkstemp(prefix='.evocond-', suffix='.tmp', dir=self.config.trainer.default_local_dir)
        try:
            with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
                stream.write(str(self.global_steps))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, local_latest_checkpointed_iteration)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch",file=sys.stderr, flush=True)
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        method_actor = self._method_actor()
        dataloader_local_path = os.path.join(global_step_folder, 'data.pt')
        dataloader_state_dict = None
        if method_actor is not None:
            from control.runtime import verify_checkpoint
            verify_checkpoint(global_step_folder, full=True)
            dataloader_state_dict = torch.load(dataloader_local_path, map_location='cpu', weights_only=False)
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        if method_actor is not None:
            ray.get(method_actor.runtime_restore.remote(os.path.join(global_step_folder, 'method_runtime')))
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            if dataloader_state_dict is None:
                dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        elif method_actor is not None:
            raise ValueError('Paired recovery requires the saved data iterator')
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _start_profiling(self, do_profile: bool) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
            if self.use_reference_policy:
                self.ref_policy_wg.start_profile()
            if self.use_critic:
                self.critic_wg.start_profile()
            if self.use_rm:
                self.rm_wg.start_profile()

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy:
                self.ref_policy_wg.stop_profile()
            if self.use_critic:
                self.critic_wg.stop_profile()
            if self.use_rm:
                self.rm_wg.stop_profile()

    def _collect_reward_extra_metrics(self, reward_extra_infos_dict: dict[str, list]) -> dict[str, float]:
        'Aggregate reward_extra_info into scalar monitoring metrics.'
        agg_metrics: dict[str, float] = {}
        for key, values in reward_extra_infos_dict.items():
            if len(values) == 0:
                continue
            arr = np.asarray(values)
            if np.issubdtype(arr.dtype, np.number):
                valid = arr[~np.isnan(arr)]
                if valid.size == 0:
                    continue
                agg_metrics[f"reward-extra/{key}/mean"] = float(valid.mean())
                agg_metrics[f"reward-extra/{key}/max"] = float(valid.max())
                agg_metrics[f"reward-extra/{key}/min"] = float(valid.min())
            else:
                agg_metrics[f"reward-extra/{key}/count"] = float(len(values))
        return agg_metrics

    def _collect_mcp_metrics(self, batch: DataProto, reward_extra_infos_dict: dict[str, list]) -> dict[str, float]:
        'Count MCP tool invocations and creations.'
        metrics: dict[str, float] = {}

        mcp_name = batch.non_tensor_batch.get("mcp_name")
        if mcp_name is not None:
            mcp_arr = np.asarray(mcp_name)
            if mcp_arr.size > 0:
                valid_mask = ~np.isnan(mcp_arr.astype(float))
                per_traj_calls = valid_mask.sum(axis=1)
                metrics["mcp/tool_calls/mean"] = float(per_traj_calls.mean())
                metrics["mcp/tool_calls/max"] = float(per_traj_calls.max())
                metrics["mcp/tool_calls/min"] = float(per_traj_calls.min())

        for key in ["mcp_create_cnt", "mcp_creation_count", "create_and_execute_mcp"]:
            if key in reward_extra_infos_dict and len(reward_extra_infos_dict[key]) > 0:
                arr = np.asarray(reward_extra_infos_dict[key], dtype=float)
                valid = arr[~np.isnan(arr)]
                if valid.size > 0:
                    metrics[f"mcp/{key}/mean"] = float(valid.mean())
                    metrics[f"mcp/{key}/max"] = float(valid.max())
                    metrics[f"mcp/{key}/min"] = float(valid.min())

        return metrics

    def _collect_gigpo_metrics(self, batch: DataProto) -> dict[str, float]:
        'Record GiGPO monitoring statistics.'
        metrics: dict[str, float] = {}

        step_rewards = batch.batch.get("step_rewards")
        if step_rewards is not None:
            step_rewards_cpu = step_rewards.detach().float().cpu()
            valid_mask = ~torch.isnan(step_rewards_cpu)
            if valid_mask.any():
                valid_vals = step_rewards_cpu[valid_mask]
                metrics["gigpo/step_rewards/mean"] = float(valid_vals.mean())
                metrics["gigpo/step_rewards/std"] = float(valid_vals.std())
                metrics["gigpo/step_rewards/max"] = float(valid_vals.max())
                metrics["gigpo/step_rewards/min"] = float(valid_vals.min())

                per_traj_calls = (step_rewards_cpu != 0).sum(dim=1)
                metrics["gigpo/step_calls/mean"] = float(per_traj_calls.float().mean())
                metrics["gigpo/step_calls/max"] = float(per_traj_calls.float().max())
            metrics["gigpo/step_rewards/shape_0"] = float(step_rewards_cpu.shape[0])
            metrics["gigpo/step_rewards/shape_1"] = float(step_rewards_cpu.shape[1])

        if "advantages" in batch.batch:
            adv = batch.batch["advantages"].detach().float().cpu()
            metrics["gigpo/adv/mean"] = float(adv.mean())
            metrics["gigpo/adv/std"] = float(adv.std())
            metrics["gigpo/adv/max"] = float(adv.max())
            metrics["gigpo/adv/min"] = float(adv.min())

        if "returns" in batch.batch:
            ret = batch.batch["returns"].detach().float().cpu()
            metrics["gigpo/ret/mean"] = float(ret.mean())
            metrics["gigpo/ret/std"] = float(ret.std())

        anchor_obs = batch.non_tensor_batch.get("anchor_obs")
        if anchor_obs is not None:
            anchor_arr = np.asarray(anchor_obs)
            valid_anchor = anchor_arr[anchor_arr != -1]
            if valid_anchor.size > 0:
                metrics["gigpo/anchor_obs/unique"] = float(len(np.unique(valid_anchor)))

        return metrics

    def _collect_tool_rollback_metrics(self, batch: DataProto) -> dict[str, float]:
        """Aggregate tool-call / rollback metrics emitted by agent loop."""
        metrics: dict[str, float] = {}
        keys = [
            "tool_call_total",
            "tool_call_success",
            "first_attempt_total",
            "first_attempt_success",
            "global_rollback_triggered",
            "global_rollback_recovered",
            "global_rollback_failed",
            "rollback_full_turn_count",
            "rollback_tool_call_only_count",
        ]
        for key in keys:
            vals = batch.non_tensor_batch.get(key)
            if vals is None:
                continue
            arr = np.asarray(vals, dtype=float)
            valid = arr[~np.isnan(arr)]
            if valid.size == 0:
                continue
            metrics[f"tool/{key}/sum"] = float(valid.sum())
            metrics[f"tool/{key}/mean"] = float(valid.mean())
            metrics[f"tool/{key}/max"] = float(valid.max())

        if "tool_call_total" in batch.non_tensor_batch and "tool_call_success" in batch.non_tensor_batch:
            total = np.asarray(batch.non_tensor_batch["tool_call_total"], dtype=float)
            success = np.asarray(batch.non_tensor_batch["tool_call_success"], dtype=float)
            denom = total.sum()
            if denom > 0:
                metrics["tool/tool_call_success_rate"] = float(success.sum() / denom)

        if (
            "first_attempt_total" in batch.non_tensor_batch
            and "first_attempt_success" in batch.non_tensor_batch
        ):
            total = np.asarray(batch.non_tensor_batch["first_attempt_total"], dtype=float)
            success = np.asarray(batch.non_tensor_batch["first_attempt_success"], dtype=float)
            denom = total.sum()
            if denom > 0:
                metrics["tool/first_attempt_success_rate"] = float(success.sum() / denom)

        if (
            "global_rollback_triggered" in batch.non_tensor_batch
            and "global_rollback_recovered" in batch.non_tensor_batch
        ):
            triggered = np.asarray(batch.non_tensor_batch["global_rollback_triggered"], dtype=float)
            recovered = np.asarray(batch.non_tensor_batch["global_rollback_recovered"], dtype=float)
            denom = triggered.sum()
            if denom > 0:
                metrics["tool/rollback_recovery_rate"] = float(recovered.sum() / denom)

        return metrics

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=world_size, equal_size=True
        )
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def fit(self):
        '\n        The training loop of PPO.\n        The driver process only need to call the compute functions of the worker group through RPC\n        to construct the PPO dataflow.\n        The light-weight advantage computation is done on the driver process.\n        '
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()
        method_actor = self._method_actor()
        if method_actor is not None:
            ray.get(method_actor.runtime_policy_step.remote(self.global_steps))

        if self.config.actor_rollout_ref.env.get('search_probe_path'):
            logger.log(data=self._validate(), step=self.global_steps)
            return
        if self.config.actor_rollout_ref.env.get('operand_probe_path'):
            if not self.config.trainer.val_only or self.val_reward_fn is None or method_actor is None:
                raise ValueError('Operand probes need the read-only validation driver')
            logger.log(data=self._validate(), step=self.global_steps)
            return

        if self.config.trainer.get('teacher_collect_mode'):
            from verl.trainer.collection import run
            return run(self)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_only", False):
            self.config.trainer.val_before_train = True
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return
        if self.global_steps >= self.total_training_steps:
            print('The restored checkpoint has completed the declared training schedule.')
            return
        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}

                do_profile = (
                    self.global_steps in self.config.trainer.profile_steps
                    if self.config.trainer.profile_steps is not None
                    else False
                )
                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(do_profile)

                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # pop those keys for generation
                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                    non_tensor_batch_keys_to_pop.append("multi_modal_inputs")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "interaction_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("interaction_kwargs")
                if "index" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("index")
                if "agent_name" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("agent_name")
                if "question" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("question")
                if "mcp_worthiness" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("mcp_worthiness")
                if "tool_call_count" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tool_call_count")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                # pass global_steps to trace
                gen_batch.meta_info["global_steps"] = self.global_steps
                gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)

                is_last_step = self.global_steps >= self.total_training_steps

                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, color="red"):
                        if self.async_rollout_mode:
                            self.async_rollout_manager.wake_up()
                            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)
                            self.async_rollout_manager.sleep()
                        else:
                            if self.config.actor_rollout_ref.rollout.max_turns is None:
                                gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                            else:
                                gen_batch_output = self.actor_rollout_wg.generate_sequences_loop(gen_batch)
                        if "timing" in gen_batch_output.meta_info:
                            timing_raw.update(gen_batch_output.meta_info["timing"])
                            gen_batch_output.meta_info.pop("timing", None)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with marked_timer("gen_max", timing_raw, color="purple"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            if not self.async_rollout_mode:
                                gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
                            else:
                                gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)
                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    batch.non_tensor_batch["uid"] = np.array(
                        [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                    )
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)
                    if not self.config.actor_rollout_ref.env.get('runtime_config_path'):
                        try:
                            centralized_tool_actor = ray.get_actor("centralized_tool_actor")
                            start_time = time.time()
                            ray.get(centralized_tool_actor.update_mcp_box.remote(), timeout=30)
                            self.env_object.tool_manager.reload_official_tools()
                            end_time = time.time()
                            print(f"Update MCP box time: {end_time - start_time} seconds")
                        except Exception as e:
                            print(f"WARNING Warning: Actor \'centralized_tool_actor\' not found. Skipping update. {e}")
                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    # TODO: Decouple the DP balancing and mini-batching.
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with marked_timer("reward", timing_raw, color="yellow"):
                        # compute reward model score
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(data=batch, reward_fn=self.reward_fn)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # recompute old_log_probs
                    with marked_timer("old_log_prob", timing_raw, color="blue"):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            # TODO: we may want to add diff of probs too.
                            rollout_old_log_probs = batch.batch["rollout_log_probs"]
                            actor_old_log_probs = batch.batch["old_log_probs"]
                            attention_mask = batch.batch["attention_mask"]
                            responses = batch.batch["responses"]
                            response_length = responses.size(1)
                            response_mask = attention_mask[:, -response_length:]

                            rollout_probs = torch.exp(rollout_old_log_probs)
                            actor_probs = torch.exp(actor_old_log_probs)
                            rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                            rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                            rollout_probs_diff_max = torch.max(rollout_probs_diff)
                            rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                            rollout_probs_diff_std = torch.std(rollout_probs_diff)
                            metrics.update(
                                {
                                    "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                                    "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                                    "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                                }
                            )

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer("ref", timing_raw, color="olive"):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        self._method_complete(batch, reward_extra_infos_dict, 'train')
                        batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        metrics.update(self._collect_reward_extra_metrics(reward_extra_infos_dict))

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # compute advantages, executed on the driver process

                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                        if self.config.algorithm.adv_estimator == AdvantageEstimator.GiGPO:
                            metrics.update(self._collect_gigpo_metrics(batch))
                        if self.config.actor_rollout_ref.env.get('runtime_config_path'):
                            from control.signal import metrics as training_signal_metrics
                            width = batch.batch['advantages'].shape[-1]
                            mask = batch.batch['loss_mask'][:, -width:]
                            metrics.update(training_signal_metrics(
                                batch.batch['token_level_rewards'].sum(-1).detach().float().cpu().tolist(),
                                batch.non_tensor_batch['uid'].tolist(),
                                batch.batch['advantages'].detach().float().cpu().tolist(),
                                mask.detach().cpu().tolist(),
                                answer_correctness=reward_extra_infos_dict.get('answer_correctness')))

                        metrics.update(self._collect_mcp_metrics(batch, reward_extra_infos_dict))

                    schedule = getattr(self, '_contextual_schedule', None)
                    actor_ready = schedule is None or schedule['actor_update_ready']
                    update_batch = batch
                    if schedule is not None:
                        from control.windows import accumulate, join
                        if not hasattr(self, '_contextual_batches'):
                            self._contextual_batches = []
                        update_batch = accumulate(self._contextual_batches, batch, actor_ready,
                            schedule['frozen_batches'], lambda rows: join(rows, DataProto.concat, self.tokenizer.pad_token_id))
                        metrics['method/actor_update_ready'] = int(actor_ready)
                        if is_last_step and not actor_ready:
                            raise ValueError('Training stopped inside a frozen window; no samples may be dropped')
                    # update critic
                    if self.use_critic and actor_ready:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self.critic_wg.update_critic(update_batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps and actor_ready:
                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            update_batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(update_batch)
                        method_actor = self._method_actor()
                        if method_actor is not None:
                            policy_drift = None
                            if schedule is not None and schedule.get('measure_actor_drift', True):
                                from control.drift import estimate, FORMAT
                                started = time.monotonic()
                                current = self.actor_rollout_wg.compute_log_prob(update_batch)
                                try:
                                    policy_drift = estimate(update_batch.batch['old_log_probs'].detach().float().cpu().numpy(),
                                        current.batch['old_log_probs'].detach().float().cpu().numpy(),
                                        update_batch.batch['response_mask'].detach().cpu().numpy(),
                                        actor=schedule['actor'], seconds=time.monotonic()-started,
                                        diagnostics=schedule['actor_drift'])
                                except ValueError as error:
                                    policy_drift = dict(format=FORMAT, actor=schedule['actor'], valid=False,
                                        reason=str(error), elapsed_seconds=time.monotonic()-started)
                                metrics['method/actor_drift_seconds'] = policy_drift['elapsed_seconds']
                                if policy_drift['valid']:
                                    metrics['method/sampled_actor_kl'] = policy_drift['policy_kl']
                                    metrics['method/actor_tail_diagnostic'] = policy_drift['tail_value']
                                    metrics['method/actor_trimmed_diagnostic'] = policy_drift['trimmed_divergence']
                            alignment_update = ray.get(method_actor.runtime_policy_step.remote(self.global_steps, policy_drift))
                            if alignment_update is not None:
                                metrics['method/teacher_soft_reset'] = int(alignment_update['soft_reset'])
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            if "request_id" in batch.non_tensor_batch:
                                reward_extra_infos_dict.setdefault(
                                    "request_id",
                                    batch.non_tensor_batch["request_id"].tolist(),
                                )
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    # validate
                    epoch_step = (self.global_steps-1) % len(self.train_dataloader)+1
                    epoch_end = epoch_step == len(self.train_dataloader)
                    if (
                        actor_ready and self.val_reward_fn is not None
                        and self.config.trainer.test_freq > 0
                        and (is_last_step or epoch_end or epoch_step % self.config.trainer.test_freq == 0)
                    ):
                        with marked_timer("testing", timing_raw, color="green"):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                    esi_close_to_expiration = should_save_ckpt_esi(
                        max_steps_duration=self.max_steps_duration,
                        redundant_time=self.config.trainer.esi_redundant_time,
                    )
                    # Check if the conditions for saving a checkpoint are met.
                    # The conditions include a mandatory condition (1) and
                    # one of the following optional conditions (2/3/4):
                    # 1. The save frequency is set to a positive value.
                    # 2. It's the last training step.
                    # 3. The current step number is a multiple of the save frequency.
                    # 4. The ESI(Elastic Server Instance)/training plan is close to expiration.
                    if actor_ready and self.config.trainer.save_freq > 0 and (
                        is_last_step
                        or epoch_end
                        or epoch_step % self.config.trainer.save_freq == 0
                        or esi_close_to_expiration
                    ):
                        if esi_close_to_expiration:
                            print("Force saving checkpoint: ESI instance expiration approaching.")
                        with marked_timer("save_checkpoint", timing_raw, color="green"):
                            self._save_checkpoint()

                with marked_timer("stop_profile", timing_raw):
                    self._stop_profiling(do_profile)

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                metrics.update(self._collect_tool_rollback_metrics(batch))

                # this is experimental and may be changed/removed in the future in favor of a general-purpose one
                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)

# Author: Weiliang Zhu; Other main author: Yaming Lv
# Email: wlzchina05@gmail.com
