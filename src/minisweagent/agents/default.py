"""Basic agent class. See https://mini-swe-agent.com/latest/advanced/control_flow/ for visual explanation."""

import re
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass

from jinja2 import StrictUndefined, Template, make_logging_undefined

from minisweagent import Environment, Model
from contextlib import contextmanager

import time

import logging
logger = logging.getLogger(__name__)
LoggingUndefined = make_logging_undefined(logger=logger)


@dataclass
class AgentConfig:
    # The default settings are the bare minimum to run the agent. Take a look at the config files for improved settings.
    system_template: str = "You are a helpful assistant that can do anything."
    instance_template: str = (
        "Your task: {{task}}. Please reply with a single shell command in triple backticks. "
        "To finish, the first line of the output of the shell command must be 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'."
    )
    timeout_template: str = (
        "The last command <command>{{action['action']}}</command> timed out and has been killed.\n"
        "The output of the command was:\n <output>\n{{output}}\n</output>\n"
        "Please try another command and make sure to avoid those requiring interactive input."
    )
    format_error_template: str = "Please always provide EXACTLY ONE action in triple backticks."
    action_observation_template: str = "Observation: {{output}}"
    step_limit: int = 0
    cost_limit: float = 3.0


class NonTerminatingException(Exception):
    """Raised for conditions that can be handled by the agent."""


class FormatError(NonTerminatingException):
    """Raised when the LM's output is not in the expected format."""


class ExecutionTimeoutError(NonTerminatingException):
    """Raised when the action execution timed out."""


class TerminatingException(Exception):
    """Raised for conditions that terminate the agent."""


class Submitted(TerminatingException):
    """Raised when the LM declares that the agent has finished its task."""


class LimitsExceeded(TerminatingException):
    """Raised when the agent has reached its cost or step limit."""


class DefaultAgent:
    def __init__(self, model: Model, env: Environment, *, config_class: Callable = AgentConfig, **kwargs):
        self.config = config_class(**kwargs)
        self.messages: list[dict] = []
        self.model = model
        self.env = env
        self.extra_template_vars = {}
        self._filter_func = None

    def render_template(self, template: str, **kwargs) -> str:
        template_vars = asdict(self.config) | self.env.get_template_vars() | self.model.get_template_vars()
        return Template(template, undefined=LoggingUndefined).render(
            **kwargs, **template_vars, **self.extra_template_vars
        )

    def add_message(self, role: str, content: str, **kwargs):
        current_time = time.time()
        elapsed = 0
        if len(self.messages) > 0:
            elapsed = current_time - self.messages[-1]["timestamp"]
        self.messages.append({"role": role, "content": content, "timestamp": current_time, "elapsed": elapsed, **kwargs})

    def run(self, task: str, **kwargs) -> tuple[str, str]:
        """Run step() until agent is finished. Return exit status & message"""
        self.extra_template_vars |= {"task": task, **kwargs}
        while True:
            try:
                self.step()
            except NonTerminatingException as e:
                self.add_message("user", str(e))
            except LimitsExceeded as e:
                self.add_message("user", str(e))
                return type(e).__name__, str(e)
            except TerminatingException as e:
                self.add_message("user", str(e))
                return type(e).__name__, str(e)

    @property
    def api_cost(self) -> float:
        API_COST = {
            'openai/gpt-5-mini': {
                'cached': 0.025 / 1e6,
                'prompt': 0.25 / 1e6,
                'completion': 2.0 / 1e6,
            },
            'openai/gpt-5-codex': {
                'cached': 0.125 / 1e6,
                'prompt': 1.25 / 1e6,
                'completion': 10.0 / 1e6,
            },
            'openai/gpt-5-nano': {
                'cached': 0.0005 / 1e6,
                'prompt': 0.05 / 1e6,
                'completion': 0.40 / 1e6
            }
        }
        return API_COST[self.model.config.model_name]
    def get_cost(self) -> dict[str, float]:
        elapsed_time = 0.
        cached_tokens = 0
        prompt_tokens = 0 
        reasoning_tokens = 0
        completion_tokens = 0
        last_prompt_tokens = 0
        last_generation_tokens = 0
        last_llm_tokens = 0
        non_llm_tokens = 0
        n_calls = 0
        from collections import defaultdict
        elapsed_by_role = defaultdict(float)

        for message in self.messages:
            elapsed_time += message["elapsed"]
            if message['role'] == 'assistant':
                n_calls += 1
                cached_tokens += last_prompt_tokens # message['extra']['response']['usage']['prompt_tokens_details']['cached_tokens']
                last_prompt_tokens = message['extra']['response']['usage']['prompt_tokens']
                last_generation_tokens = message['extra']['response']['usage']['completion_tokens']
                last_reasoning_tokens = message['extra']['response']['usage']['completion_tokens_details'].get('reasoning_tokens', 0)
                reasoning_tokens += last_reasoning_tokens
                prompt_tokens += last_prompt_tokens
                completion_tokens += last_generation_tokens
                non_llm_tokens += last_prompt_tokens - last_llm_tokens
                last_llm_tokens = last_prompt_tokens + last_generation_tokens - last_reasoning_tokens
            elapsed_by_role['elapsed_' + message['role']] += message['elapsed']
        
        cached_cost = self.api_cost['cached'] * cached_tokens
        prompt_cost = self.api_cost['prompt'] * (prompt_tokens - cached_tokens)
        completion_cost = self.api_cost['completion'] * completion_tokens
        reasoning_cost = self.api_cost['completion'] * reasoning_tokens
        total_cost = cached_cost + prompt_cost + completion_cost

        return {"model_name": self.model.config.model_name,
                "model_kwargs": self.model.config.model_kwargs,
                "elapsed_time": elapsed_time,
                "cached_tokens": cached_tokens,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "cached_cost": cached_cost,
                "prompt_cost": prompt_cost,
                "completion_cost": completion_cost,
                "estimated_cost": total_cost,
                "reasoning_cost": reasoning_cost,
                "non_llm_tokens": non_llm_tokens,
                "n_tokens": last_llm_tokens,
                "n_calls": n_calls,
                "cost": self.model.cost} | elapsed_by_role
    
    @contextmanager
    def msgs_filter(self, filter_func: Callable[[list[dict]], list[dict]]):
        self._filter_func = filter_func
        try:
            yield
        finally:
            self._filter_func = None

    def step(self) -> dict:
        """Query the LM, execute the action, return the observation."""
        try: 
            response = self.query()
        except Exception as e: 
            raise NonTerminatingException(f"Error during querying the model: {str(e)}")
        return self.get_observation(self.parse_response(response))

    def parse_response(self, response: dict) -> dict:
        return response

    def query(self) -> dict:
        """Query the model and return the response."""
        if 0 < self.config.step_limit <= self.model.n_calls or 0 < self.config.cost_limit <= self.model.cost:
            raise LimitsExceeded()
        if self._filter_func is not None:
            original_messages = self.messages
            self.messages = self._filter_func(self.messages)
        response = self.model.query(self.messages)
        if self._filter_func is not None:
            self.messages = original_messages
        self.add_message("assistant", **response)
        return response
        

    def get_observation(self, response: dict) -> dict:
        """Execute the action and return the observation."""
        output = self.execute_action(self.parse_action(response))
        observation = self.render_template(self.config.action_observation_template, output=output)
        self.add_message("user", observation)
        return output

    def parse_action(self, response: dict) -> dict:
        """Parse the action from the message. Returns the action."""
        ## we patch response['content'] with missing ```
        if "```bash" in response["content"] and "```" not in response["content"].split("```bash", 1)[1]:
            response["content"] += "\n```"
        actions = re.findall(r"```bash\s*\n?(.*?)\n?```", response["content"], re.DOTALL)
        if len(actions) == 1:
            return {"action": actions[0].strip(), **response}
        raise FormatError(self.render_template(self.config.format_error_template, actions=actions))

    def execute_action(self, action: dict) -> dict:
        try:
            output = self.env.execute(action["action"])
        except subprocess.TimeoutExpired as e:
            output = e.output.decode("utf-8", errors="replace") if e.output else ""
            raise ExecutionTimeoutError(
                self.render_template(self.config.timeout_template, action=action, output=output)
            )
        except TimeoutError:
            raise ExecutionTimeoutError(self.render_template(self.config.timeout_template, action=action, output=""))
        self.has_finished(output)
        return output

    def has_finished(self, output: dict[str, str]):
        """Raises Submitted exception with final output if the agent has finished its task."""
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() in ["MINI_SWE_AGENT_FINAL_OUTPUT", "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]:
            raise Submitted("".join(lines[1:]))
