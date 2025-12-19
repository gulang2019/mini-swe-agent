"""Run on a single SWE-Bench instance."""

import traceback
from pathlib import Path
import threading
import json
import typer
import yaml
import math 
import tqdm
import random 
random.seed(42)
import logging
import os
import numpy as np
import threading
from typing import Optional, List, Dict, Callable, Any
import pprint

import dataclasses
from datasets import load_dataset
from dataclasses import asdict
from swebench import run_evaluation
from dataclasses import dataclass

from minisweagent import global_config_dir
from minisweagent.agents.jit_agent import JITAgent, PassBase, PassOutput, Pass
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import builtin_config_dir, get_config_path
from minisweagent.models import get_model
from minisweagent.agents.workflow import Workflow, ReActWorkflow, Node
from minisweagent.run.extra.swebench_all import (
    DATASET_MAPPING,
    get_sb_environment,
)
# from minisweagent.run.utils.save import save_traj
from minisweagent.utils.log import logger
from minisweagent.models import GLOBAL_MODEL_STATS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# app = typer.Typer(add_completion=False)

# DEFAULT_OUTPUT = global_config_dir / "last_swebench_single_run.traj.json"
DEFAULT_OUTPUT_DIR = 'runs/' 
os.makedirs(DEFAULT_OUTPUT_DIR, exist_ok=True)
_OUTPUT_FILE_LOCK = threading.Lock()

def _get_class_name_with_module(obj: Any) -> str:
    """Get the full class name with module path."""
    return f"{obj.__class__.__module__}.{obj.__class__.__name__}"

def _asdict(obj: Any) -> dict:
    """Convert config objects to dicts."""
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)  # type: ignore[arg-type]
    return obj  # let's try our luck

def save_traj(
    agent: Node | None,
    path: Path,
    *,
    print_path: bool = True,
    exit_status: str | None = None,
    result: str | None = None,
    extra_info: dict | None = None,
    print_fct: Callable = print,
    **kwargs,
):
    """Save the trajectory of the agent to a file.

    Args:
        agent: The agent to save the trajectory of.
        path: The path to save the trajectory to.
        print_path: Whether to print confirmation of path to the terminal.
        exit_status: The exit status of the agent.
        result: The result/submission of the agent.
        extra_info: Extra information to save (will be merged into the info dict).
        **kwargs: Additional information to save (will be merged into top level)

    """
    data = {
        "info": {
            "exit_status": exit_status,
            "submission": result,
            "model_stats": {
                "instance_cost": 0.0,
                "api_calls": 0,
            },
        },
        "messages": [],
        "trajectory_format": "mini-swe-agent-1",
    } | kwargs
    if agent is not None:
        data["info"]["model_stats"]["instance_cost"] = agent.model.cost
        data["info"]["model_stats"]["api_calls"] = agent.model.n_calls
        workflow, prompts, messages = agent.to_dict()
        data["workflow"] = workflow
        data["prompts"] = prompts
        data["messages"] = messages
        data["info"]["config"] = {
            "agent": _asdict(agent.config),
            "model": _asdict(agent.model.config),
            "environment": _asdict(agent.env.config),
            "agent_type": _get_class_name_with_module(agent),
            "model_type": _get_class_name_with_module(agent.model),
            "environment_type": _get_class_name_with_module(agent.env),
        }
    if extra_info:
        data["info"].update(extra_info)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    if print_path:
        print_fct(f"Saved trajectory to '{path}'")

def update_preds_file(output_path: Path, instance_id: str, model_name: str, result: str):
    """Update the output JSON file with results from a single instance."""
    with _OUTPUT_FILE_LOCK:
        output_data = {}
        if output_path.exists():
            output_data = json.loads(output_path.read_text())
        output_data[instance_id] = {
            "model_name_or_path": model_name,
            "instance_id": instance_id,
            "model_patch": result,
        }
        output_path.write_text(json.dumps(output_data, indent=2))

class JitPasses(PassBase):
    def __init__(self, alpha: float = 0.01, limit: int = 12, topk: int = 4, n_initial_passes: int = 8):
        super().__init__()
        self.alpha = alpha
        self.limit = limit          # max number of live passes
        self.topk = topk            # how many to select per round
        self.n_initial_passes = n_initial_passes
        self.pass_id_counter = 0
        self.drop_n_run = 6
        self.passes: Dict[int, Pass] = {}
        logger.info(f"Initialized JitPasses with limit={limit}, topk={topk}, n_initial_passes={n_initial_passes}")

    # Helper: get an average score (you can also store this on the Pass object)
    def _get_score(self, p: Pass) -> float:
        if not p.scores:
            return 0.0
        return sum(p.scores) / len(p.scores)

    def load(self, path: Path) -> float | None:
        ret = super().load(path)
        if len(self.passes):
            self.pass_id_counter = max(self.passes.keys()) + 1
        return ret

    def select_passes(self, t: int, eval: bool = False) -> List[int]:
        """
        Return a list of pass IDs.
        If eval=True, pick top-k by mean score (pure exploitation).
        Otherwise, UCB over existing passes.
        """
        if not self.passes:
            self._whitelist = []
            return []

        if eval:
            # Greedy: top-k by mean score
            sorted_ids = sorted(
                self.passes.keys(),
                key=lambda pid: (self._get_score(self.passes[pid])),
                reverse=True
            )
            # filter out passes with non-positive scores
            chosen_ids = []
            for pid in sorted_ids[:self.topk]:
                if self._get_score(self.passes[pid]) > 0.0:
                    chosen_ids.append(pid)
            self._whitelist = chosen_ids
            return chosen_ids

        # UCB selection
        index = []
        for pid, p in self.passes.items():
            n = len(p.scores)
            if n == 0:
                ucb_value = float("inf")  # force exploration of new passes
            else:
                mean = self._get_score(p)
                ucb_value = mean + math.sqrt(2.0 * math.log(max(t, 1)) / n)
            index.append((pid, ucb_value))

        index.sort(key=lambda x: x[1], reverse=True)
        chosen_ids = [pid for pid, _ in index[:self.topk]]
        self._whitelist = chosen_ids
        return chosen_ids

    def get_n_new_passes(self) -> int:
        n_passes = len(self.passes)

        # Bootstrap phase: grow to n_initial_passes quickly.
        if n_passes < self.n_initial_passes:
            return min(1, self.limit - n_passes)

        # After that, only add 1 at a time until limit is reached.
        if n_passes < self.limit:
            return 1

        # Pool is full: no new passes unless you retire some.
        return 0

    def get_n_refined_passes(self) -> int:
        return 1

    def update_pass(self, pass_output: PassOutput, reward: float):
        """
        Update pass scores after an episode.
        We only update passes that were actually used.
        """
        used = list(pass_output.used_passes or [])
        new_passes = list(pass_output.new_passes or [])
        refined_passes = getattr(pass_output, "refined_passes", {}) or {}

        # If nothing was used, there's no signal.
        if not used and not new_passes:
            return

        # Guard against non-positive rewards.
        eps = 1e-8
        reward_clipped = max(reward, eps)
        log_reward = math.log(reward_clipped)

        if used:
            per_pass_reward = log_reward / len(used)
            for pid in used:
                if pid not in self.passes:
                    # Shouldn't normally happen, but be defensive.
                    continue
                p = self.passes[pid]
                p.scores.append(per_pass_reward)
        for pid in self._whitelist:
            if pid not in used:
                self.passes[pid].scores.append(0.0) # no speedup or slowdown for unused passes.

        # Register new passes with fresh IDs.
        for new_pass in new_passes:
            new_pass.id = self.pass_id_counter
            self.passes[self.pass_id_counter] = new_pass
            self.pass_id_counter += 1

        # Apply refinements only to passes that were used.
        for refined_pass_id, refined_pass in refined_passes.items():
            if refined_pass_id not in used:
                continue
            if refined_pass_id in self.passes:
                self.passes[refined_pass_id].update(refined_pass)

        remove_ids = []
        for pid in self.passes:
            p = self.passes[pid]
            if len(p.scores) >= self.drop_n_run and self._get_score(p) <= 0.0:
                remove_ids.append(pid)
        for pid in remove_ids:
            del self.passes[pid]
        
        # If we exceed the limit, keep the best "limit" passes by mean score.
        if len(self.passes) > self.limit:
            sorted_ids = sorted(
                self.passes.keys(),
                key=lambda pid: self._get_score(self.passes[pid]),
                reverse=True
            )
            keep_ids = set(sorted_ids[:self.limit])
            self.passes = {pid: self.passes[pid] for pid in keep_ids}

        return self.passes

@dataclass
class Checkpoint:
    epoch: int
    iter: int
    global_i: int
    relative_speedup: float | None
    train_order: list[str]
    latest_pass_path: str | None = None
    eval_speedup: float | None = None
    pass_path: str | None = None
    
    @property
    def stage(self) -> str:
        return f"E{self.epoch}I{self.iter}"

class Trainer:
    def __init__(
        self, 
        subset: str,
        split: str,
        instance_spec: str,
        model_name: str | None,
        model_class: str | None,
        config_path: Path,
        environment_class: str | None,
        exit_immediately: bool,
        output: Path,
        interactive: bool,
        train_test_split: float = 1.0,
        n_runs: int = 1,
        cache_dir: str | None = None,
        n_pass_limit: int = 4,
        pass_topk: int = 2,
        workflow: str | None = None,
    ):
        """Run on a single SWE-Bench instance."""
        
        self.dataset_path = DATASET_MAPPING.get(subset, subset)
        logger.info(f"Loading dataset from {self.dataset_path}, split {split}...")
        instances = [inst for inst in load_dataset(self.dataset_path, split=split) if instance_spec in inst["instance_id"]]
        
        random.shuffle(instances)
        self.train_instances = instances[:int(len(instances) * train_test_split)]
        self.test_instances = instances[int(len(instances) * train_test_split):]
        self.instance_map = {inst["instance_id"]: inst for inst in self.train_instances + self.test_instances}
        
        logger.info(f"Train instances: {len(self.train_instances)}, Test instances: {len(self.test_instances)}")

        config_path = get_config_path(config_path)
        logger.info(f"Loading agent config from '{config_path}'")
        self.config = yaml.safe_load(config_path.read_text())
        if environment_class is not None:
            self.config.setdefault("environment", {})["environment_class"] = environment_class
        if model_class is not None:
            self.config.setdefault("model", {})["model_class"] = model_class
        if exit_immediately:
            self.config.setdefault("agent", {})["confirm_exit"] = False
        self.subset = subset
        self.split = split
        self.model_name = model_name
        self.model_class = model_class
        self.config_path = config_path
        self.environment_class = environment_class
        self.exit_immediately = exit_immediately
        self.output = output
        if not self.output.exists():
            self.output.mkdir(parents=True, exist_ok=True)
            if cache_dir is not None: 
                # copy self.output/meta.json from cache_dir/meta.json 
                cache_meta_path = Path(cache_dir) / "meta.json"
                if cache_meta_path.exists():
                    (self.output / "meta.json").write_text(cache_meta_path.read_text())
                if (Path(cache_dir) / "traj").exists():
                    import shutil
                    (self.output / "traj").mkdir(parents=True, exist_ok=True)
                    for f in os.listdir(Path(cache_dir) / "traj"):
                        optimized = f.split('.')[-4] == '1'
                        if not optimized: 
                            shutil.copy((Path(cache_dir) / "traj") / f, self.output / "traj" / f)
            
        # self.model = get_model(model_name, self.config.get("model", {}))
        self.model_name = model_name
        # self.get_model = lambda model_name: get_model(model_name, self.config.get("model", {}))
        
        self.passes = JitPasses(limit=n_pass_limit, topk=pass_topk)
        self.workflow = ReActWorkflow(self.config)
        if workflow is not None:
            self.workflow.load(self.output / "workflow" / f"{workflow}.yaml")
        self.interactive = interactive
        self.n_runs = n_runs
        self.lock = threading.Lock()
        if not self.interactive:
            JITAgent.__bases__ = (DefaultAgent,)

    def _get_checkpoint_path(self, pass_dir: Path) -> Path:
        return pass_dir / "checkpoint.json"

    def _load_checkpoint(self, pass_dir: Path, strategy: str = "best") -> Checkpoint | None:
        ckpt_path = self._get_checkpoint_path(pass_dir)
        if not ckpt_path.exists():
            return None
        # try:
        ckpts = json.loads(ckpt_path.read_text())
        if strategy == "latest":
            data = ckpts[-1]
        elif strategy == "best":
            data = max(ckpts, key=lambda x: x.get("eval_speedup", 0.0) or 0.0)
        else:
            data = next((x for x in ckpts if x.stage == strategy), None)
        if data is None:
            return None
        # data = json.loads(ckpt_path.read_text())
        ckpt = Checkpoint(**data)
        self.passes.load(ckpt.latest_pass_path)
        return Checkpoint(**data)
        # except Exception as e:
        #     logger.warning(f"Failed to load checkpoint from {ckpt_path}: {e}")
        #     return None

    def _save_checkpoint(self, pass_dir: Path, checkpoint: Checkpoint):
        ckpt_path = self._get_checkpoint_path(pass_dir)
        if ckpt_path.exists():
            ckpts = json.loads(ckpt_path.read_text())
        else:
            ckpts = []
        ckpts.append(asdict(checkpoint))
        ckpt_path.write_text(json.dumps(ckpts, indent=2))

    def _order_from_ids(self, instance_ids: list[str]) -> list[dict]:
        return [self.instance_map[i] for i in instance_ids if i in self.instance_map]
        
    def run(self, instance: dict, optimize: bool = False, stage: str = "test", **kwargs):
        env = get_sb_environment(self.config, instance)
        # agent = JITAgent(
        #     self.model,
        #     env,
        #     interactive=self.interactive,
        #     **({"mode": "yolo"} | self.config.get("agent", {})),
        #     pass_base=self.passes,
        # )
        agent = self.workflow.build(default_model = self.model_name, 
                                    env = env,
                            )
        # with agent.msgs_filter(naive_msgs_filter):
        exit_status, result = agent.run(
            information = [('pr_description', instance["problem_statement"])],
            optimize=optimize,
            **kwargs
            )
        
        traj_dir = self.output / "traj"
        traj_dir.mkdir(parents=True, exist_ok=True)
        
        if self.lock is not None:
            with self.lock:
                update_preds_file(self.output / "preds.json", instance['instance_id'], self.model_name, result)
        
        report = run_evaluation(
            dataset_name=self.dataset_path,
            split=self.split,
            instance_ids=[instance['instance_id']],
            predictions_path = (self.output / "preds.json").as_posix(),
            max_workers=4,
            run_id="swebench",
            modal=False,
            clean=False,
            timeout=60,
            cache_level="env",
            force_rebuild=False,
            open_file_limit = 4096,
            namespace = "swebench",
            rewrite_reports=False,
        )
        
        cost = agent.get_cost()
        
        logger.info(f"Instance {instance['instance_id']} run completed. Exit status: {exit_status},  Cost: {pprint.pformat(cost)}")
        
        if optimize and ("test" not in stage) and ('eval' not in stage):
            pass_output = agent.get_pass_output()
        else:
            pass_output = None
        
        with open(report, 'r') as f:
            report_data = json.load(f)
            
        is_correct = instance['instance_id'] in report_data['resolved_ids']
            
        extra_info = {
            "optimize": optimize,
            "cost": cost,
            "pass_output": asdict(pass_output) if pass_output else None,
            "is_correct": is_correct,
        }
        
        if self.lock is not None:
            with self.lock:
                i = 0
                optimized_str = "opt" if optimize else "bl"
                while (traj_dir / f"{stage}.{instance['instance_id']}.{self.workflow.tag}.{optimized_str}.{i}.traj.json").exists():
                    i += 1
                save_traj(agent, traj_dir / f"{stage}.{instance['instance_id']}.{self.workflow.tag}.{optimized_str}.{i}.traj.json", exit_status=exit_status, result=result, extra_info=extra_info)
        
        logger.info(f"Instance {instance['instance_id']} run completed. Exit status: {exit_status},  Cost: {cost}, Is correct: {is_correct}, Optimize: {optimize}")

        del env
        del agent
        
        return exit_status, {
            "result": result,
            "cost": cost,
            "pass_output": pass_output,
            "is_correct": is_correct,
            "optimize": optimize,
            "report": report_data,
        }
    
    def parallel_run(self, instance: dict, optimize: bool = False, stage: str = "test", n_runs: int = 1, **kwargs):
        results = []
        def run_thread(*args, **kwargs):
            try:
                results.append(self.run(*args, **kwargs))
            except Exception as e:  # keep failures visible instead of silently dropping a run
                logger.error(f"parallel_run thread failed: {e}")
                results.append((type(e).__name__, {"result": str(e)}))
                traceback.print_exc()
        
        threads = [
            threading.Thread(target = run_thread, \
                             args = (instance, optimize, stage), kwargs = kwargs.copy()) for _ in range(n_runs)
        ]
        
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        
        return results
        
    def safe_run(self, *args, **kwargs):
        try:
            return self.run(*args, **kwargs)
        except Exception as e:
            exit_status, result = type(e).__name__, str(e)
            logger.error(f"Error running instance: {e}")
            return exit_status, {
                "result": result,
            }
    
    def eval(self, stage: str):
        baseline_only = stage == "E0I0"
        logger.info(f"Evaluating {stage}, baseline_only: {baseline_only}...")
        meta_path = self.output / "meta.json"
        
        
        if meta_path.exists():
            all_meta_data = json.loads(meta_path.read_text())
        else:
            all_meta_data = {}
        
        if self.workflow.tag not in all_meta_data:
            all_meta_data[self.workflow.tag] = {
                'skip': [],
                'baseline_cost': {},
            }
        meta_data = all_meta_data[self.workflow.tag]
        
        results = []
        
        n_total = 0
        n_success = 0
        speedups = []
        
        selected_passes = self.passes.select_passes(0, eval = True)
        
        logger.debug(f"Selected {len(selected_passes)} passes: {selected_passes}")
        
        for instance in tqdm.tqdm(self.test_instances, desc=f"Evaluating {stage}"):
            if instance['instance_id'] in meta_data.get('skip', []): 
                continue
            
            if instance['instance_id'] not in meta_data['baseline_cost']:
                # cleanrun_exit_status, cleanrun_info = self.run(instance, optimize = False, stage = f'eval.{stage}')
                cleanrun_results = self.parallel_run(instance, optimize = False, 
                        stage = f'eval.{stage}', n_runs = self.n_runs)
                
                cleanrun_results = [result for result in cleanrun_results if result[0] == "Submitted" and result[1].get('is_correct', False)]
                if not len(cleanrun_results):                
                    meta_data['skip'].append(instance['instance_id'])
                    continue
                
                estimated_costs = [result[1].get('cost', {}).get('estimated_cost', 0) for result in cleanrun_results]
                
                costs = [result[1].get('cost', {}) for result in cleanrun_results]
                
                meta_data['baseline_cost'][instance['instance_id']] = {
                    'mean': float(np.mean(estimated_costs)),
                    'std': float(np.std(estimated_costs)),
                    'suc_rate': len(cleanrun_results) / self.n_runs,
                    'costs': costs,
                }
            if baseline_only:
                continue 
            # else: 
            baseline_cost = meta_data['baseline_cost'][instance['instance_id']]['mean']
            
            n_total += 1
            
            optimized_results = self.parallel_run(instance, optimize = True, stage = f'eval.{stage}', n_runs = self.n_runs)
            
            optimized_results = [result for result in optimized_results if result[0] == "Submitted" and result[1].get('is_correct', False)]
            
            if not len(optimized_results):
                results.append((instance['instance_id'], 'Incorrect', 0.0))
                continue
            
            average_cost = float(np.mean([result[1].get('cost', {}).get('estimated_cost', 0) for result in optimized_results]))
            
            n_success += 1
            speedup = baseline_cost / average_cost            
            speedups.append(speedup)
            results.append((instance['instance_id'], 'Correct', speedup))
            
        meta_path.write_text(json.dumps(all_meta_data, indent=2))
        
        if baseline_only: 
            return 
        
        suc_rate = n_success / n_total if n_total else 0.0
        speedup_mean = float(np.mean(speedups)) if len(speedups) else 0.0
        
        
        save_dir = self.output / "eval"
        save_dir.mkdir(parents=True, exist_ok=True)
        
        result_file = save_dir / f"{stage}.csv"
        
        result_path = save_dir / "result.json"
        if result_path.exists():
            result_data = json.loads(result_path.read_text())
        else:
            result_data = []
            
        result_data.append({
            'stage': stage,
            'suc_rate': suc_rate,
            'speedup_mean': speedup_mean,
            'speedups': speedups,
            'result_file': result_file.as_posix(),
            'passes': [asdict(self.passes[pid]) for pid in selected_passes],
            'path': self.passes.path,
        })
        
        result_path.write_text(json.dumps(result_data, indent=2))
        
        # Write once to avoid truncating per-row
        result_lines = ["instance_id,result,speedup"]
        results.sort(key=lambda x: x[0])
        for instance_id, result, speedup in results:
            result_lines.append(f"{instance_id},{result},{speedup}")
        result_file.write_text("\n".join(result_lines) + "\n")

        return speedup_mean

    def test(self, instance_id: str, passes: list[int], workflow: str | None = None):
        # pass_dir = self.output / "passes"
        # reward, path = self.passes.load(pass_dir, strategy="latest")
        # workflow_dir = self.output / "workflow"
        
        # self.passes.save(path, reward)
        # logger.info(f"Loaded {len(self.passes)} passes from {path} with reward {reward}")
        
        if workflow is not None: 
            workflow_path = self.output / "workflow" / f"{workflow}.yaml"
            if not workflow_path.exists():
                raise ValueError(f"Workflow file {workflow_path} not found")
            logger.info(f"Loading workflow from {workflow_path}...")
            self.workflow.load(workflow_path)
        
        instance = None
        for i in self.test_instances + self.train_instances:
            if i['instance_id'] == instance_id:
                instance = i
                break
        logger.info(f"Instance {instance_id} found: {instance is not None}")
        # exit(0)
        if instance is None:
            raise ValueError(f"Instance {instance_id} not found")
        
        results = self.parallel_run(instance, optimize = False,
                          stage = "test",
                          n_runs = self.n_runs)
        
        import pprint 
        print(f"Results for {instance_id}:")
        pprint.pprint(results)
        
        # with self.passes.whitelist(passes):
        #     exit_status, result = self.run(instance, optimize = True, stage = "test")
        # from pprint import pprint
        
        # self.workflow.save(self.output / "workflow" / f"{instance_id}.yaml")
        # print(exit_status)
        # print("="*100)
        # print('Correct:', result['is_correct'])
        # print('Cost:')
        # pprint(result['cost'])
        # print("="*100)
        
    def train(self, n_epoch = 1, eval_freq: int = 1, eval_only: bool = False, cache_dir: str | None = None, load_strategy: str = "latest"):
        meta_path = self.output / "meta.json"
        if meta_path.exists():
            meta_data = json.loads(meta_path.read_text())
        else: 
            meta_data = {
                'baseline_cost': {},
                'skip': [],
            }
        pass_dir = self.output / "passes"
        pass_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.output / "log.csv"
        logger.info(f"Logging to {log_path}, save directory: {pass_dir}")
        if not log_path.exists():
            log_path.write_text(f"Epoch,Iter,Instance,Result,ResultOptimized,Cost,CostOptimized,Reward,Speedup,Passes\n")
        
        # relative_speedup, _ = self.passes.load(pass_dir, strategy="latest")
        checkpoint = self._load_checkpoint(pass_dir, 
                                           strategy = load_strategy)
        start_epoch = checkpoint.epoch if checkpoint else 0
        start_iter = checkpoint.iter if checkpoint else 0
        global_i = (checkpoint.global_i + 1) if checkpoint else 0
        # only keep global_i + 1 in the log_path
        log_lines = log_path.read_text().splitlines()[:global_i]
        log_path.write_text("\n".join(log_lines) + "\n")
        relative_speedup = None
        if checkpoint and checkpoint.relative_speedup is not None:
            relative_speedup = checkpoint.relative_speedup
        latest_pass_path: Path | None = Path(checkpoint.latest_pass_path) if checkpoint and checkpoint.latest_pass_path else None
        resume_order = checkpoint.train_order if checkpoint else None
        
        if eval_only:
            self.eval(f"E{start_epoch}I{start_iter}")
            return 
        
        last_eval_i = math.ceil(global_i / eval_freq) * eval_freq
        for epoch in range(start_epoch, n_epoch):
            if checkpoint and epoch == start_epoch and resume_order:
                epoch_instances = self._order_from_ids(resume_order)
            else:
                random.shuffle(self.train_instances)
                epoch_instances = list(self.train_instances)
            epoch_order_ids = [inst["instance_id"] for inst in epoch_instances]
            pbar = tqdm.tqdm(epoch_instances, desc=f"Epoch {epoch}")
            
            for i, instance in enumerate(pbar):
                if checkpoint and epoch == start_epoch and i < start_iter:
                    continue
                
                instance_id = instance['instance_id']
                
                global_i += 1
                
                
                if instance_id in meta_data['skip']:
                    continue

                if instance_id not in meta_data['baseline_cost']:
                    logger.info(f"Running instance {instance_id} in epoch {epoch}, iteration {i}...")
                    cleanrun_results = self.parallel_run(instance, optimize = False, 
                                                         stage = f'train.E{epoch}I{i}', n_runs = self.n_runs)

                    cleanrun_results = [result for result in cleanrun_results if result[0] == "Submitted" and result[1].get('is_correct', False)]
                    if not len(cleanrun_results):
                        with open(log_path, "a") as f:
                            f.write(f"{epoch},{i},{instance_id},Incorrect,none,0.0,0.0,0.0,0.0,none\n")
                        meta_data['skip'].append(instance_id)
                        meta_path.write_text(json.dumps(meta_data, indent=2))
                        continue

                    cleanrun_estimated_costs = [result[1].get('cost', {}).get('estimated_cost', 0) for result in cleanrun_results]
                    cleanrun_costs = [result[1].get('cost', {}) for result in cleanrun_results]
                    baseline_cost = float(np.mean(cleanrun_estimated_costs))

                    meta_data['baseline_cost'][instance_id] = {
                        'mean': baseline_cost,
                        'std': float(np.std(cleanrun_estimated_costs)),
                        'suc_rate': len(cleanrun_results) / self.n_runs,
                        'costs': cleanrun_costs,
                    }
                                 
                baseline_cost = meta_data['baseline_cost'][instance_id]['mean']
                
                meta_path.write_text(json.dumps(meta_data, indent=2))
                
                selected_passes = self.passes.select_passes(global_i, eval = False)
                selected_passes_str = '-'.join(map(str, selected_passes))
                logger.debug(f"Selected {len(selected_passes)} passes: {selected_passes}")
                
                optimized_exit_status, optimized_info = self.run(instance, optimize = True, stage = f'train.E{epoch}I{i}')
                cost_optimized = optimized_info.get('cost', {}).get('estimated_cost', 0)
                if optimized_exit_status != "Submitted":
                    with open(log_path, "a") as f:
                        f.write(f"{epoch},{i},{instance_id},Correct,{optimized_exit_status},{baseline_cost},{cost_optimized},0.0,0.0,{selected_passes_str}\n")
                    continue
                
                if not optimized_info.get('is_correct', False):
                    reward = 0.1 # treat false answer as a slowdown.
                else:
                    reward = baseline_cost / (cost_optimized + 1e-6)
                self.passes.update_pass(optimized_info['pass_output'], reward)
                if relative_speedup is not None:
                    relative_speedup = 0.9 * relative_speedup + 0.1 * reward
                else:
                    relative_speedup = reward
                    
                pass_path = pass_dir / f"E{epoch}I{i}.json"
                latest_pass_path = pass_path
                self.passes.save(pass_path, relative_speedup)
                with open(log_path, "a") as f:
                    f.write(f"{epoch},{i},{instance_id},Correct,Correct,{baseline_cost},{cost_optimized},{reward},{relative_speedup:.2f},{selected_passes_str}\n")
                pbar.set_description(f"Epoch {epoch}, Iter {i} / {len(epoch_instances)} Speedup: {relative_speedup:.2f}")      # type: ignore[arg-type]
                
                
                eval_speedup = None
                if global_i >= last_eval_i:
                    eval_speedup = self.eval(f"E{epoch}I{i}")
                    last_eval_i += eval_freq
                
                ckpt = Checkpoint(
                    epoch=epoch,
                    iter=i + 1,
                    global_i=global_i,
                    relative_speedup=relative_speedup,
                    train_order=epoch_order_ids,
                    latest_pass_path=str(latest_pass_path) if latest_pass_path else None,
                    eval_speedup=eval_speedup,
                )
                self._save_checkpoint(pass_dir, ckpt)
            
            checkpoint = None
            start_iter = 0
            resume_order = None
        
        return self.passes

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=str, default="lite")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("-i", "--instance-spec", type=str, default="scikit-learn__scikit-learn")
    parser.add_argument("-m", "--model-name", type=str, default=None)
    parser.add_argument("--model-class", type=str, default=None)
    parser.add_argument("--config-path", type=Path, default=builtin_config_dir / "extra" / "swebench_jit.yaml")
    parser.add_argument("--environment-class", type=str, default=None)
    parser.add_argument("--exit-immediately", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--experiment-name", type=str, default="experiment")
    parser.add_argument("--cache", type=str, default=None, help="Path to cache directory")
    parser.add_argument("--n-epoch", type=int, default=10)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--eval-freq", type=int, default=10)
    parser.add_argument("--train-test-split", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-runs", type=int, default=3)
    parser.add_argument("--test", action = "store_true")
    parser.add_argument("--test-instance", type=str, default=None)
    parser.add_argument("--test-passes", type=int, nargs = "+", default=None)
    parser.add_argument("--workflow", type=str, default=None)
    parser.add_argument("--eval-only", action = "store_true")
    parser.add_argument("--load-strategy", type=str, default="latest")
    parser.add_argument("--n_pass_limit", type=int, default=4)
    parser.add_argument("--pass_topk", type=int, default=2)
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    
    trainer = Trainer(
        subset=args.subset,
        split=args.split,
        instance_spec=args.instance_spec,
        model_name=args.model_name,
        model_class=args.model_class,
        config_path=args.config_path,
        environment_class=args.environment_class,
        exit_immediately=args.exit_immediately,
        output=args.output / args.experiment_name,
        interactive=args.interactive,
        train_test_split=args.train_test_split,
        n_runs=args.n_runs,
        cache_dir=(args.output / args.cache) if args.cache else None,
        n_pass_limit=args.n_pass_limit,
        pass_topk=args.pass_topk,
        workflow = args.workflow,
    )
    if args.test:
        trainer.test(instance_id=args.test_instance, passes=args.test_passes, workflow = args.workflow)
    else:
        trainer.train(n_epoch=args.n_epoch, 
                      eval_freq=args.eval_freq,
                      eval_only=args.eval_only,
                      cache_dir=args.cache,
                      load_strategy=args.load_strategy)
    
    GLOBAL_MODEL_STATS.save()