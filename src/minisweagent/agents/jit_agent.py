from dataclasses import dataclass, field, asdict
from abc import ABC, abstractmethod
import re
from typing import Any, Callable
from pathlib import Path
import json
import tqdm
import logging
import pandas as pd
from contextlib import contextmanager

logger = logging.getLogger(__name__)

from .default import DefaultAgent, AgentConfig, NonTerminatingException, TerminatingException
from .interactive import InteractiveAgent, InteractiveAgentConfig

@dataclass
class JITAgentConfig(InteractiveAgentConfig):
    new_pass_template: str = ("Based on the execution, what are **new** information or passes" 
                              "(e.g. prior knowledge on the codebase, tool calling chain, paralleled workflow, avoid redundant steps, etc.)"
                            " can be used to solve the task faster in the next run and are orthogonal to existing passes?"
                            " These information will be added to the context in the next run and hopefully speed up the execution."
                            " The speedup can come from caching information about the codebase, chaining different tools, or parallelizing different steps."
                            # "Existing passes are available in the system prompt."
                            f"You can list up to {{n_new_passes}} new passes."
                            "The last part of your response should start with `Answer:\n' and list one new pass per line after that. "
                            "You dont need to generate a bash command for this response. ")
    
    pass_refine_template: str = ("Based on the execution, what are some existing passes that can be refined?"
                                "Existing passes: {{passes}}. "
                                "Just make slight changes to passes that really need to be updated for the purpose of generalization."
                                "Prefer keeping the original pass if only a little change is needed."
                                "You can list up to {{n_refined_passes}} refined passes."
                                "In the last part of your response, start a new line with `Answer:\n',"
                                "each line afterwards as THE_PASS_ID: <pass>UPDATED_PASS</pass>,"
                                "the pass id should be a integer and the updated pass should be a string."
                                "Important: you dont need to run any shell command now,  just output the answer.")
    
    pass_usage_template: str = ("When solving this task, what are the existing passes that are applied?"
                                "Existing passes: {{passes}}. "
                                " Please give me a list of passes in your last line of response starting with `Answer:'.\n"
                                "Important: you dont need to run any shell command now,  just output the answer."
                                "an example: your last line can be `Answer: 0,10,20' to indicate that you applied the passes 0, 10, and 20."
                                )
    
    profiling_template: str = ("Okay, now you complete the task, I will ask you several follow-up questions."
            "No need to response in bash anymore.\n"
            "Can u summarize every block (total {len(msgs)}) in the history? Each line outputs the block id and a one-sentence summary (in square brackets), in format Block {id}: [{summary}].\n"
            "Based on the summarization, can u group blocks into processing stages," 
            " and output each stage with the list of block ids it contains and descriptions (in square brackets)," 
            " in format Stage {stage_id}: Blocks [{id1}, {id2}, ...], [Description];.\n")
    

@dataclass 
class Pass(ABC):
    id: int = 0
    type: str = 'none'
    scores: list[float] = field(default_factory=list)
    
    @abstractmethod
    def to_string(self) -> str:
        raise NotImplementedError
    
    def __str__(self) -> str:
        return self.to_string()
    
    @abstractmethod 
    def update(self, _pass: 'Pass'):
        raise NotImplementedError
    
    @property
    def score(self) -> float:
        if not len(self.scores):
            return 0.0
        return sum(self.scores) / len(self.scores)

@dataclass(kw_only=True)
class StrPass(Pass):
    content: str
    
    def __post_init__(self):
        self.type = 'str'

    def to_string(self) -> str:
        return self.content

    def update(self, _pass: 'Pass'):
        assert isinstance(_pass, StrPass), "Only StrPass can be updated"
        self.content = _pass.content

@dataclass
class PassOutput:
    new_passes: list[Pass] = field(default_factory=list)
    refined_passes: dict[int, Pass] = field(default_factory=dict)
    used_passes: list[int] = field(default_factory=list)
    new_pass_response: str = ""
    refined_pass_response: str = ""
    used_pass_response: str = ""
    profiling_response: str = ""
    block_df: dict | None = None
    stage_df: dict | None = None
    

class PassBase:
    def __init__(self):
        self.passes: dict[int, Pass] = {}
        self._whitelist: list[int] | None = None
        self._path: str | None = None
        
    def to_string(self) -> str:
        ret = ""
        for p in self.passes.values():
            if self._whitelist is not None and p.id not in self._whitelist:
                continue
            ret += f"<pass_{p.id}>"
            ret += p.to_string()
            ret += f"</pass_{p.id}>"
            ret += "\n"
        return ret
    
    def __len__(self) -> int:
        return len(self.passes)
    
    @abstractmethod
    def update_pass(self, pass_output: PassOutput, reward: float):
        raise NotImplementedError
    
    def save(self, path: Path, reward: float):
        if path is None: return 
        # meta_path = path.parent / "meta.json"
        # if meta_path.exists():
        #     meta_data = json.loads(meta_path.read_text())
        # else:
        #     meta_data = {}
        # meta_data['latest'] = path.as_posix()
        # if meta_data.get('best', {}).get('reward', float('-inf')) < reward:
        #     meta_data['best'] = {
        #         'reward': reward,
        #         'path': path.as_posix()
        #     }
        #     logger.info(f"Updated best reward to {reward}")
        # meta_path.write_text(json.dumps(meta_data, indent=2))
        
        data = {
            "passes": [asdict(p) for p in self.passes.values()],
            "reward": reward
        }
        
        self._path = path.as_posix()
        
        path.write_text(json.dumps(data, indent=2))
        logger.info(f"Saved {len(self.passes)} passes to {path} with reward {reward}")
        
    def load(self, path: Path) -> float | None:
        # meta_path = dir / "meta.json"
        # if not meta_path.exists():
        #     return None, None
        # meta_data = json.loads(meta_path.read_text())
        # if strategy == "latest":
        #     path = meta_data['latest']
        # elif strategy == "best":
        #     path = meta_data['best']['path']
        # else:
        #     raise ValueError(f"Invalid strategy: {strategy}")
        data = json.loads(open(path).read())
        for i, p in enumerate(data["passes"]):
            if p["type"] == "str":
                cls = StrPass
            else:
                raise ValueError(f"Invalid pass type: {p['type']}")
            p['id'] = p.get('id', i)
            if 'score' in p:
                p['scores'] = [p.pop('score')]
                
            self.passes[p['id']] = cls(**p)
        
        logger.info(f"Loaded {len(self.passes)} passes from {path}")
        self._path = path
        return data["reward"], Path(path)

    @property
    def path(self) -> str | None:
        return self._path

    
    def __getitem__(self, idx: int) -> Pass:
        return self.passes.get(idx, None)

    def get_n_new_passes(self) -> int:
        return 5
    
    def get_n_refined_passes(self) -> int:
        return 5

    @contextmanager
    def whitelist(self, whitelist: list[int] | None = None):
        self._whitelist = whitelist
        try:
            yield
        finally:
            self._whitelist = None
            

class JITAgent(InteractiveAgent):
    def __init__(self, *args, pass_base: PassBase | None = None, config_class=JITAgentConfig, **kwargs):
        self.interactive = kwargs.pop("interactive", False)
        super().__init__(*args, config_class=config_class, **kwargs)
        self.pass_base = pass_base
        assert isinstance(self.config, JITAgentConfig), "JITAgentConfig is required for JITAgent"

    def parse_new_pass(self, response: str) -> list[Pass]:
        pattern = re.compile(r"<pass>(.*?)</pass>", re.DOTALL)
        ret = []
        for match in pattern.finditer(response):
            content = match.group(1).strip()
            ret.append(StrPass(content=content))
        return ret
    
    def parse_profiling(self, content: str) -> Any:
        print('profiling content:')
        print(content)
        block_i = 0
        n_tokens = 0
        tokens_per_block = []
        t = 0
        for i, msg in enumerate(self.messages):
            if 'extra' in msg:
                completion_tokens = msg['extra']['response']['usage']['completion_tokens']
                prompt_tokens = msg['extra']['response']['usage']['prompt_tokens']
                reasoning_tokens = msg['extra']['response']['usage']['completion_tokens_details'].get('reasoning_tokens', 0)
                # print(f'block {i} prompt_tokens={prompt_tokens} completion_tokens={completion_tokens} total_tokens={total_tokens}') 
                tokens_last_block = prompt_tokens - n_tokens
                n_tokens = completion_tokens + prompt_tokens - reasoning_tokens
                tokens_per_block.append((list(range(block_i, i)), tokens_last_block, 'user', 0, t))
                t = 0
                tokens_per_block.append(([i], completion_tokens, 'assistant', reasoning_tokens, msg['elapsed']))
                block_i = i + 1
            else:
                t += msg.get('elapsed', 0.)
        n_api_calls = sum(1 for _, _, role, _, _ in tokens_per_block if role == 'assistant')
        
        block_costs = {}
        for i, (blocks, token_count, role, reasoning_tokens, elapsed) in enumerate(tokens_per_block):
            if role == 'user':
                first_time_cost = self.api_cost['prompt'] * token_count
                cached_cost = self.api_cost['cached'] * token_count * (n_api_calls - 1)
            elif role == 'assistant':
                first_time_cost = self.api_cost['completion'] * token_count
                cached_cost = self.api_cost['cached'] * (token_count - reasoning_tokens) * (n_api_calls - 1)
                
                n_api_calls -= 1
            
            block_costs[tuple(blocks)] = (first_time_cost + cached_cost, first_time_cost, cached_cost, elapsed)
                
        # exit(0)
        
        # parse content
        
        pattern_block = re.compile(r'Block (\d+): \[(.*)\]')
        pattern_stage = re.compile(r'Stage (\d+): Blocks \[(.*)\], \[(.*)\]')
        blocks = pattern_block.findall(content)
        stages = pattern_stage.findall(content)
        # print('parsed blocks:')
        # print(blocks)
        # print('parsed stages:')
        # print(stages)
        
        all_block_costs = []
        for block_id, summary in blocks:
            block_ids = (int(block_id),)
            cost = block_costs.get(block_ids, (0,0,0,0.0))
            cost, first_time_cost, cached_cost, elapsed = cost
            all_block_costs.append((block_id, summary, cost, first_time_cost, cached_cost, elapsed))
        
        block_df = pd.DataFrame(all_block_costs, columns=['block_id', 'summary', 'total_cost', 'first_time_cost', 'cached_cost', 'elapsed_time'])
        block_df['fraction_cost'] = block_df['total_cost'] / block_df['total_cost'].sum()
        block_df['fraction_time'] = block_df['elapsed_time'] / block_df['elapsed_time'].sum()
        block_df = block_df[['block_id', 'summary', 'fraction_cost']]
        block_df.sort_values('fraction_cost', ascending=False, inplace=True)
        cost_by_block_str = ','.join(f'Block {row.block_id}({row.fraction_cost*100:.1f}%)' for _, row in block_df.head(5).iterrows())
        
        print('block costs:')
        print(block_df)
        
        costs = []
        for stage_id, block_ids_str, description in stages:
            block_ids = [int(bid.strip()) for bid in block_ids_str.split(',')]
            
            if tuple(block_ids) in block_costs:
                stage_cost = block_costs[tuple(block_ids)]
            else: 
                stage_cost = list(block_costs.get((bid,), (0,0,0,0.0)) for bid in block_ids)
                stage_cost = (
                    sum(c[0] for c in stage_cost),
                    sum(c[1] for c in stage_cost),
                    sum(c[2] for c in stage_cost),
                    sum(c[3] for c in stage_cost),
                )
            
            cost, first_time_cost, cached_cost, elapsed = stage_cost
            costs.append((f'{block_ids[0]}-{block_ids[-1]}', description, cost, first_time_cost, cached_cost, elapsed))
        
        stage_df = pd.DataFrame(costs, columns=['block_ids', 'description', 'total_cost', 'first_time_cost', 'cached_cost', 'elapsed_time'])
        stage_df['fraction_cost'] = stage_df['total_cost'] / stage_df['total_cost'].sum()
        stage_df['fraction_time'] = stage_df['elapsed_time'] / stage_df['elapsed_time'].sum()
        
        stage_df = stage_df[['block_ids', 'description', 'fraction_cost']]
        stage_df = stage_df.sort_values('fraction_cost', ascending=False)
        cost_by_stage_str = '\n'.join(f'Block {row.block_ids}({row.fraction_cost*100:.1f}%): {row.description}' for _, row in stage_df.head(5).iterrows())
        print(stage_df)
        
        profiling_result = f"""
Here is the profiling summary of the task:
Top costly blocks ($), the format is Block {{id}} (fraction of total cost):
{cost_by_block_str}

Top costly stages ($), the format is Block {{block_ids}} (fraction of total cost): {{description}}:
{cost_by_stage_str}
You should use this information to answer following questions.
"""
        return profiling_result, block_df, stage_df

    def parse_pass_refinement(self, response: str) -> dict[int, Pass]:
        '''
        Example response #1:
        THOUGHT: From the earlier edit and test, the relevant area is the estimator cloning and 
        parameter handling logic in sklearn/base.py, not only mixture modules. I will slightly 
        generalize the passes to emphasize inspecting modules that implement cloning/get_params 
        behavior, encourage targeted file viewing, use small reproducible Python tests (including 
        edge cases like class-type parameters), prefer safe programmatic edits (AST/regex) for 
        nontrivial changes, and keep the finalization step as required. I'll output the refined 
        passes in the requested format.

        ```bash
        printf "Answer:\n0: <pass>Do inspect modules that handle estimator parameter handling 
        (e.g., sklearn/base.py for clone and BaseEstimator.get_params) and related implementations
        (mixture, pipeline, preprocessing) because parameter restoration and cloning logic can 
        affect many estimators.</pass>\n1: <pass>Do view limited portions of long files with nl 
        -ba <file> | sed -n 'START,ENDp' or use targeted grep to locate class/method definitions; 
        prefer focusing on relevant modules (e.g., sklearn/base.py, mixture/gaussian_mixture.py) 
        to avoid overly long dumps.</pass>\n2: <pass>Do run small reproducible Python snippets 
        with python - <<'PY' ... PY using a fixed RandomState and targeted reproducer cases (e.g.,
        cloning with class-type parameters) to verify fixes quickly and 
        deterministically.</pass>\n3: <pass>Do apply focused edits using a small Python script or 
        sed -i for simple substitutions; prefer Python AST or controlled regex-based edits for 
        nontrivial changes to minimize diffs and avoid introducing syntax errors.</pass>\n4: 
        <pass>Do finalize and show staged changes with echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT 
        && git add -A && git diff --cached because the submission workflow requires this exact 
        command.</pass>\n"
        ```
        '''
        ret: dict[int, Pass] = {}
        if "Answer:" not in response:
            return ret

        _, _, answer_block = response.partition("Answer:")
        pattern = re.compile(r"(\d+):\s*<pass>(.*?)</pass>", re.DOTALL)
        for match in pattern.finditer(answer_block):
            idx = int(match.group(1))
            content = match.group(2).strip()
            ret[idx] = StrPass(content=content)
        return ret
    
    def parse_pass_usage(self, response: str) -> list[int]:
        # for line in response.split("\n"):
        #     if "Answer:" in line:
        print('response', response)
        match = re.search(r"Answer:\s*(\d+(?:\s*,\s*\d+)*)", response)
        print('match', match)
        if match is None:
            return []
        ret = [int(num) for num in match.group(1).split(",")]
        print('ret', ret)
        return ret 
    
    def Query(self, template: str, parse_func: Callable[[str], Any]) -> Any:
        n_messages = len(self.messages)
        self.add_message("user", self.render_template(template))
        response = self.query()
        ret = parse_func(response["content"])
        self.messages = self.messages[:n_messages]
        return ret, response['content']
    
    def run(self, task: str, optimize: bool = True, **kwargs) -> tuple[str, str]:
        assert isinstance(self.config, JITAgentConfig), "JITAgentConfig is required for JITAgent"
        self.model.n_calls = 0
        self.extra_template_vars |= {"task": task, **kwargs}
        if optimize:
            self.extra_template_vars |= {"passes": self.pass_base.to_string(), 
                                         "n_new_passes": self.pass_base.get_n_new_passes(), 
                                         "n_refined_passes": self.pass_base.get_n_refined_passes()}
        else: 
            self.extra_template_vars |= {"passes": "", "n_new_passes": 5, "n_refined_passes": 5}
        self.messages = []
        self.add_message("system", self.render_template(self.config.system_template))
        self.add_message("user", self.render_template(self.config.instance_template))
        if not self.interactive:
            pbar = tqdm.tqdm(desc=f"Running")
        while True:
            try:
                self.step()
                if not self.interactive:
                    cost = self.get_cost()
                    pbar.set_description_str(f"Running: {cost['n_calls']}, ${cost['estimated_cost']:.6f}, C/P/G: ${cost['cached_cost']:.6f}/{cost['prompt_cost']:.6f}/{cost['completion_cost']:.6f}; #token: {cost['cached_tokens']}/{cost['prompt_tokens']}/{cost['completion_tokens']}")
            except NonTerminatingException as e:
                self.add_message("user", str(e))
            except TerminatingException as e:
                self.add_message("user", str(e))
                return type(e).__name__, str(e)
        pbar.close()

    def get_pass_output(self) -> PassOutput:
        if self.pass_base.get_n_new_passes() > 0:
            for i, msg in enumerate(self.messages):
                msg['content'] = f'BLOCK {i}:\n' + msg['content']
            (profiling_result, block_df, stage_df), profiling_response = self.Query(self.config.profiling_template, self.parse_profiling)
            assert isinstance(block_df, pd.DataFrame)
            block_df = block_df.to_dict(orient='records')
            assert isinstance(stage_df, pd.DataFrame)
            stage_df = stage_df.to_dict(orient='records')
            new_passes, new_pass_response = self.Query(profiling_result + self.config.new_pass_template, self.parse_new_pass)
            for i, msg in enumerate(self.messages):
                msg['content'] = msg['content'].replace(f'BLOCK {i}:\n', '')
        else:
            new_passes = []
            new_pass_response = ""
            profiling_response = ""
            block_df = None
            stage_df = None
        if len(self.pass_base) > 0:
            if self.pass_base.get_n_refined_passes() > 0:
                refined_passes, refined_pass_response = self.Query(self.config.pass_refine_template, self.parse_pass_refinement)
            else:
                refined_passes = {}
                refined_pass_response = ""
            used_passes, used_pass_response = self.Query(self.config.pass_usage_template, self.parse_pass_usage)
        else:
            refined_passes = {}
            used_passes = []
            refined_pass_response = ""
            used_pass_response = ""
        
        refined_passes = {k: v for k, v in refined_passes.items() if k < len(self.pass_base) and k >= 0}
        used_passes = [k for k in used_passes if k < len(self.pass_base) and k >= 0]
            
        return PassOutput(new_passes=new_passes,
                        refined_passes=refined_passes,
                        used_passes=used_passes,
                        new_pass_response=new_pass_response,
                        refined_pass_response=refined_pass_response,
                        used_pass_response=used_pass_response,
                        profiling_response=profiling_response,
                        block_df=block_df,
                        stage_df=stage_df)
