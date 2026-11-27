"""ReTool 的代码工具与 observation mask 接入 AgentLoop。"""

from dataclasses import asdict
from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
)
from local.tool_verl import (
    VerlSampler,
    indexed_rollout,
    raw_stats,
    shared_tool,
    turn_output,
)
from local.upstream import load_module


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """原生 reward hook：在同步评分进程的主线程里调用 Math-Verify 判分。

    Math-Verify 的解析/比较用 ``signal.alarm`` 限时，只能在主线程运行；异步
    rollout actor 的工作线程一调用就抛 ``ValueError``，``reward.py`` 里 ``score_answer``
    的兜底会把它当成「答案不等价」，正确回答因此被判错。所以评分不放在
    AgentLoop 内，而是交给 verl 原生 reward worker（``reward_manager: remote``
    的同步进程）执行，评分口径仍是 ``experiments/retool/reward.py`` 的 +1 / −1。
    """
    original = load_module("retool", "reward.py")
    if not ground_truth and extra_info:
        # prepare_verl.py 只把参考答案放在 extra_info.example 里。
        ground_truth = (extra_info.get("example") or {}).get("answer", "")
    if not ground_truth:
        raise ValueError("缺少参考答案，无法按原章口径判分")
    result = original.score_answer(solution_str, str(ground_truth))
    return dict(
        score=result.reward,
        correct=result.correct,
        valid_format=result.valid_format,
    )


class ReToolAgentLoop(AgentLoopBase):
    async def run(self, sampling_params, **kwargs):
        rollout = load_module("retool", "rollout.py")
        data = load_module("retool", "data.py")
        sandbox_module = load_module("retool", "sandbox.py")
        values = dict(self.config.tutorial.rollout)
        values["group_size"] = 1
        values["seed"] = self.rollout_config.seed
        question = int(kwargs["index"]) % self.config.data.train_batch_size
        branch = int(kwargs.get("session_id", 0))
        values["temperature"], values["top_p"] = (
            sampling_params["temperature"],
            sampling_params["top_p"],
        )
        config = rollout.RolloutConfig(**values)
        sandbox = shared_tool(
            "retool",
            self.config,
            lambda: sandbox_module.LocalPythonSandbox(
                timeout=self.config.tutorial.sandbox.timeout,
                max_workers=self.config.tutorial.sandbox.workers,
            ),
        )
        example = data.MathExample(**kwargs["extra_info"]["example"])
        sampler = VerlSampler(
            self.server_manager,
            self.tokenizer,
            seed_offsets=(question + branch, question * self.rollout_config.n + branch),
            text_fallback=True,
        )
        run = indexed_rollout(
            rollout.rollout_batch_async,
            "begin_advance",
            question=question,
            branch=branch,
        )
        trajectories = await run(sampler, self.tokenizer, sandbox, [example], config)
        trajectory = trajectories[0]
        prompt, response, mask, logprobs = turn_output(trajectory)
        return AgentLoopOutput(
            prompt_ids=prompt,
            response_ids=response,
            response_mask=mask,
            response_logprobs=logprobs,
            # 不在 async actor 内评分（见本文件 compute_score 的说明）：留空让
            # verl 调原生 reward worker，避免正确回答被判错后打成 0。
            reward_score=None,
            num_turns=len(trajectory.turns),
            metrics=AgentLoopMetrics(),
            extra_fields={
                **sampler.extra_fields,
                "trajectory": asdict(trajectory),
                "tool_stats": raw_stats(sandbox.stats),
                "tool_stats_scope": sandbox.scope,
                "question_index": question,
                "group_index": branch,
            },
        )
