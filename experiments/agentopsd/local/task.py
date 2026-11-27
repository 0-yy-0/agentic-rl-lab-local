"""学生轨迹 → 同一策略的技能教师 → 逐轮 credit；函数取自 ``experiments/agentopsd/train.py``。"""

import asyncio
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np

from local.upstream import load_module

official = load_module("agentopsd", "train.py")


# 训练脚本记录的 SDK 包名；留成常量，方便在离线环境检查版本字段。
PYTRIO_PACKAGE = "pytrio"


def installed_version(name):
    """``train.py`` 记录的版本字段：包不在环境里时退化为 unknown，不中断训练。"""
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def run_metadata():
    """保留 ``train.py`` 记录的优化轮数、技能来源与 Datum SDK 版本。"""
    return {
        "ppo_epochs": official.PPO_EPOCHS,
        "skill_source_commit": official.SKILL_SOURCE_COMMIT,
        "pytrio_version": installed_version(PYTRIO_PACKAGE),
        "tracking_tags": ["alfworld", "agentopsd", "builtin-ppo"],
    }


def prepare(args):
    games = official.shuffled_games(
        args.data_root, args.train_split, args.seed, max_games=args.max_train_games
    )
    config = official.RolloutConfig(
        group_size=args.group_size,
        max_turns=args.max_turns,
        max_trajectory_tokens=args.max_trajectory_tokens,
        max_assistant_tokens=args.max_action_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        include_admissible_actions=args.include_admissible_actions,
        environment_asynchronous=args.environment_asynchronous,
    )
    return games, config, official.SkillProvider(args.skills_dir)


def build_training_datums(trajectories):
    """保留 ``train.py`` 生成的 Datum，另记动作位置；零 logprob 和零优势也是合法 token。"""
    datums = official.build_training_datums(trajectories)
    active = [item for item in trajectories if item.sequence_advantage != 0.0]
    result = []
    for item, trajectory in zip(datums, active, strict=True):
        mask = np.zeros(len(trajectory.full_student_tokens), dtype=np.float32)
        for step, _ in zip(trajectory.steps, trajectory.turn_credits, strict=True):
            mask[step.action_start : step.action_start + len(step.logprobs)] = 1.0
        datum = official.trio.Datum(
            model_input=item.datum.model_input,
            loss_fn_inputs={**item.datum.loss_fn_inputs, "action_mask": mask[1:]},
        )
        result.append(replace(item, datum=datum))
    return result


def collect(args, sampler, tokenizer, games, config, skills, step):
    started = perf_counter()
    sampler.task_id = f"local-step-{step}"
    batch = official.rollout_batch(
        sampler,
        tokenizer,
        official.take_batch(games, step * args.tasks_per_update, args.tasks_per_update),
        config,
        policy_snapshot_id=sampler.task_id,
    )
    rollout_seconds = perf_counter() - started
    started = perf_counter()
    # Teacher 只增加技能提示；复用更新前的同一个采样器与模型权重。
    _, teacher_stats = asyncio.run(
        official.score_trajectories_async(
            sampler,
            tokenizer,
            batch.trajectories,
            skills,
            max_concurrency=args.teacher_concurrency,
        )
    )
    teacher_seconds = perf_counter() - started
    started = perf_counter()
    advantage_stats = official.assign_agentopsd_advantages(
        batch.trajectories,
        official.AgentOPSDConfig(
            gamma=args.gamma,
            reshape_lambda=args.reshape_lambda,
            weight_bound=args.weight_bound,
            epsilon=args.epsilon,
        ),
    )
    datums = build_training_datums(batch.trajectories)
    metrics = official.rollout_metrics(batch, advantage_stats, teacher_stats, datums)
    metrics.update(
        {
            "train/step_skipped": float(not datums),
            "time/rollout_seconds": rollout_seconds,
            "time/teacher_seconds": teacher_seconds,
            "time/reference_seconds": 0.0,
            "time/credit_seconds": perf_counter() - started,
        }
    )
    return datums, metrics
