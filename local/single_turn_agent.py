"""GRPO / GSPO 的原章 prompt、停止符与奖励接入原生 verl AgentLoop。"""

from time import perf_counter
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
    register,
)

from local.upstream import load_module


def request_inputs(tokenizer, config, example, *, step, group_index, branch):
    """只转换原章请求；生成、队列和权重同步仍由 verl / vLLM 执行。"""
    rollout = config.actor_rollout_ref.rollout
    chapter = example["chapter"]
    if chapter == "grpo":
        original = load_module("grpo", example["source_script"])
        prompt = original.build_prompt(tokenizer, example["question"])
        stops = original.get_stop_sequences(tokenizer)
    else:
        original = load_module("gspo", "rollout.py")
        prompt = original.build_prompt_tokens(tokenizer, example["question"])
        stops = original.stop_sequences(tokenizer)
    if len(prompt) > config.data.max_prompt_length:
        raise ValueError(
            f"prompt 有 {len(prompt)} 个 token，超过 max_prompt_length={config.data.max_prompt_length}"
        )
    params = {
        "max_tokens": config.data.max_response_length,
        "temperature": rollout.temperature,
        "top_p": rollout.top_p,
        "top_k": rollout.top_k,
        "stop": stops,
        "repetition_penalty": 1.0,
        "logprobs": True,
    }
    if chapter == "gspo":
        # 原章每题一份 seed；原生 AgentLoop 将每题的 n 条回答拆成 n 个请求。
        # branch 是本地请求的确定性拆分规则，平台内部多回答 RNG 顺序没有公开。
        params["seed"] = (
            int(config.data.seed)
            + step * int(config.data.train_batch_size)
            + group_index
            + branch
        )
    return prompt, params


@register("tutorial_single_turn")
class TutorialSingleTurn(AgentLoopBase):
    async def run(self, sampling_params, priority=0, **kwargs):
        example = kwargs["extra_info"]
        prompt, params = request_inputs(
            self.tokenizer,
            self.config,
            example,
            step=int(kwargs["global_steps"]) - 1,
            group_index=int(kwargs["tutorial_group_index"]),
            branch=int(kwargs.get("session_id", 0)),
        )
        started = perf_counter()
        generated = await self.server_manager.generate(
            request_id=uuid4().hex,
            prompt_ids=prompt,
            sampling_params=params,
            priority=int(priority),
        )
        tokens = list(generated.token_ids)
        logprobs = list(generated.log_probs or [])
        if not tokens or len(tokens) != len(logprobs):
            raise ValueError("生成结果需要非空 token，且每个 token 都有旧策略 logprob")
        if len(tokens) > self.config.data.max_response_length:
            raise ValueError("生成返回长度超过本章 max_tokens")
        text = self.tokenizer.decode(tokens, skip_special_tokens=False)
        if example["chapter"] == "grpo":
            original = load_module("grpo", example["source_script"])
            reward = original.grade_answer(text, kwargs["reward_model"]["ground_truth"])
            details = {}
        else:
            original = load_module("gspo", "reward.py")
            result = original.score_answer(
                text,
                kwargs["reward_model"]["ground_truth"],
                completion_tokens=len(tokens),
            )
            reward = result.shaped_reward
            details = {
                "base_reward": result.base_reward,
                "correct": result.correct,
                "valid_format": result.valid_format,
            }
        return AgentLoopOutput(
            prompt_ids=prompt,
            response_ids=tokens,
            response_mask=[1] * len(tokens),
            response_logprobs=logprobs,
            routed_experts=getattr(generated, "routed_experts", None),
            reward_score=reward,
            num_turns=2,
            metrics=AgentLoopMetrics(
                generate_sequences=perf_counter() - started,
                num_preempted=(
                    generated.num_preempted
                    if getattr(generated, "num_preempted", None) is not None
                    else -1
                ),
            ),
            extra_fields={
                **getattr(generated, "extra_fields", {}),
                "reward_extra_info": details,
            },
        )
