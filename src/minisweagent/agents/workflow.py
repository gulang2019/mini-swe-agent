from typing import Any, Callable
from dataclasses import dataclass
import copy
import re
from pathlib import Path
import tqdm
import pprint

from minisweagent.agents.default import (
    NonTerminatingException, 
    TerminatingException,
    LimitsExceeded,
    FormatError, 
    AgentConfig)
from minisweagent.agents.jit_agent import JITAgent, JITAgentConfig
from minisweagent import Model, Environment
from minisweagent.models import get_model


import logging
logger = logging.getLogger(__name__)

class AnswerFound(TerminatingException):
    """Raise when a answer is found in the response."""

@dataclass
class WorkflowConfig(JITAgentConfig):
    subtask_template: str = (
        "<subtask_description>\n"
        "{{task_prompt}}\n"
        "</subtask_description>\n"
        "\nImportant"
        "When you think you are ready to finish the subtask, format your response by a Answer section like this\n"
        "For this specific response, do not include any bash code block.\n"
        "<last_response_format>\n"
        "THOUGHT [Your final thoughts about completing the subtask]\n"
        "<Answer>[(Multi-line) Answer]</Answer>\n"
        "</last_response_format>\n"
    )

@dataclass(kw_only=True)
class Node(JITAgent):
    """
    Base class for all nodes in the workflow tree.
    """
    tag: str = ""
    system_template: str | None = None
    instance_template: str  | None = None
    
    def __init__(self, tag: str, system_template: str, instance_template: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.tag = tag
        if system_template is not None:
            self.system_template = system_template.replace("\n\n", "\n")
        if instance_template is not None:
            self.instance_template = instance_template.replace("\n\n", "\n")
    
    def run(self, information: list[tuple[str, str]],  **kwargs) -> tuple[str, str]:
        self.information = information
        formated_information = "\n".join(
            f'<{key}>{value}</{key}>' for key, value in information
        )
        self.extra_template_vars |= {'information': formated_information, **kwargs}
        if self.system_template is not None:
            self.add_message("system", self.render_template(self.system_template))
        if self.instance_template is not None:
            self.add_message("user", self.render_template(self.instance_template))
        return self._run()

    def _run(self) -> tuple[str, str]:
        raise NotImplementedError("Subclasses must implement the _run method.")
    
    def __str__(self) -> str:
        return self.to_string()
    
    
    def to_string(self) -> str:
        raise NotImplementedError("Subclasses must implement the to_string method.")
    
    def to_dict(self) -> None:
        raise NotImplementedError("Subclasses must implement the to_dict method.")

@dataclass(kw_only=True)
class SequenceNode(Node):
    """
    A node that runs its children in sequence.
    """
    children: list[Node]
    
    def __init__(self, children: list[Node], **kwargs):
        super().__init__(**kwargs)
        self.children = children
    
    def _run(self) -> tuple[str, str]:
        pbar = tqdm.tqdm(desc = f"[Sequence::{self.tag}]")
        for i, child in enumerate(self.children):
            pbar.set_description_str(f"[Sequence::{self.tag}] ({i+1}/{len(self.children)}) {child.tag}")
            exit_code, response = child.run(information = self.information)
            self.add_message("assistant", response)
            if exit_code != "AnswerFound":
                return exit_code, response
            self.information.append((child.tag, response))
        return exit_code, response 

    def to_string(self) -> str: 
        return '[' + ',\n'.join([child.to_string() \
            for child in self.children]) + ']'

    def to_dict(self) -> tuple[list, dict, dict[str, list[dict]]]:
        workflows = {
            'type': 'SequenceNode',
            'tag': self.tag,
            'children': []
        }
        promptss = {self.tag: {
            'system_template': self.system_template,
            'instance_template': self.instance_template
        }}
        messages = {self.tag: self.messages}
        for child in self.children:
            workflow, prompts, msgs = child.to_dict()    
            workflows['children'].append(workflow)
            promptss |= prompts
            messages |= msgs
        return workflows, promptss, messages
    
    def get_cost(self) -> dict[str, Any]:
        costs = {'children': {}}
        for child in self.children:
            child_cost = child.get_cost()
            for k, v in child_cost.items():
                if isinstance(v, (int, float)):
                    costs[k] = costs.get(k, 0) + v
            costs['children'][child.tag] = child_cost
        return costs

@dataclass(kw_only=True)
class ReActNode(Node):
    """
    A node that runs a single ReAct step.
    
    Attributes:
    - tag (str): The current phase of the ReAct step (e.g., "FindingFile", "MakePatch").
    - task_prompt (str): The prompt for the task to be performed. The prompt should have detailed instructions on what the task is, and what the expected output should be.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
    def _run(self) -> tuple[str, str]:
        """Run step() until agent is finished. Return exit status & message"""
        pbar = tqdm.tqdm(desc = f"[ReAct::{self.tag}]")
        while True:
            try:
                self.step()
                cost = self.get_cost()
                pbar.set_description_str(f"[ReAct::{self.tag}]: {cost['n_calls']}, ${cost['estimated_cost']:.6f}" 
                                         f", C/P/G: ${cost['cached_cost']:.6f}/{cost['prompt_cost']:.6f}/{cost['completion_cost']:.6f};"
                                         f" #token: {cost['cached_tokens']}/{cost['prompt_tokens']}/{cost['completion_tokens']}")
            except NonTerminatingException as e:
                self.add_message("user", str(e))
            except LimitsExceeded as e:
                self.add_message("user", str(e))
                return type(e).__name__, str(e)
            except TerminatingException as e:
                self.add_message("user", str(e))
                return type(e).__name__, str(e)

    def parse_response(self, response: dict[str, str]):
        content = response['content']
        pattern = r'<Answer>(.*)</Answer>'
        answers = re.findall(pattern, content, re.DOTALL)
        
        if len(answers) == 1:
            ans = answers[0].strip()
            raise AnswerFound(ans)
        return response 

    def to_string(self) -> str:
        return f"ReActNode(tag={self.tag})"

    def to_dict(self) -> dict:
        return {
            'type': 'ReActNode',
            'tag': self.tag,
        }, {self.tag: {
            'system_template': self.system_template,
            'instance_template': self.instance_template
        }}, {self.tag: self.messages}
        
    def get_msgs(self) -> dict[str, list[dict]]:
        return {self.tag: self.messages}
    
@dataclass 
class Workflow:
    tag: str = "Workflow"
    workflow_template: dict | list | None = None
    prompts: dict[str, str] = None
    
    def load(self, path: str):
        import yaml
        workflow = yaml.safe_load(open(path, 'r'))
        self.tag = workflow.get('tag', 'Workflow')
        self.workflow_template = workflow.get('workflow_template', None)
        self.prompts = workflow.get('prompts', {})
        logger.info(f"Loaded workflow from {path}, content:\n{pprint.pformat(self.workflow_template)}")
        
        
    def save(self, path: Path):
        import yaml
        workflow = {
            'tag': self.tag,
            'workflow_template': self.workflow_template,
            'prompts': self.prompts
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(workflow, f)
        logger.info(f"Saved workflow to {path}, content:\n{pprint.pformat(self.workflow_template)}")
        
    def build(
        self,
        default_model: str, 
        env: Any,
        config_class: Callable = WorkflowConfig) -> Node:
        assert self.workflow_template is not None, "Workflow template is not loaded."
        assert self.prompts is not None, "Prompts are not loaded."
        
        kwargs = {'env': env, 'config_class': config_class, 'system_template': self.prompts.get('system_template', None)}
        
        if self.workflow_template is None:
            raise ValueError("Workflow template not found in configuration.")
        
        def build_node(node_config: dict) -> Node:
            tag = node_config.get('tag', '')
            # system_template = self.prompts.get(tag, {}).get('system_template', None)
            instance_template = self.prompts.get(tag, {}).get('instance_template', None)
            node_type = node_config.get('type')
            model_name = node_config.get('model', default_model)
            reasoning_effort = node_config.get('reasoning_effort', "medium")    
            model = get_model(model_name, {
                'model_kwargs': {
                    'reasoning_effort': reasoning_effort,
                    'drop_params': True,
                    'temperature': 0.0,
                }
            })
            if node_type == 'ReActNode':
                return ReActNode(tag = tag,
                                 instance_template = instance_template,
                                 model = model,
                                 **kwargs
                                )
            elif node_type == "SequenceNode":
                children = [
                    build_node(child_config) 
                    for child_config in node_config.get('children', [])
                ]
                return SequenceNode(
                    tag = tag,
                    instance_template = instance_template,
                    children = children,
                    model = model,
                    **kwargs
                )
            else:
                raise ValueError(f"Unknown node type: {node_type}")
            
        node = build_node(self.workflow_template)
        return node
  
class ReActWorkflow(Workflow):
    def __init__(self, config):
        workflow_template = {
            'type': 'ReActNode',
            'tag': "Global",
        }
        prompts = {
            "Global": {
                "system_template": config.get("agent", {}).get("system_template", None),
                "instance_template": config.get("agent", {}).get("instance_template", None)
            }
        }
        super().__init__(workflow_template=workflow_template, prompts=prompts)
        
if __name__ == "__main__":
    import yaml
    config_file_path = 'src/minisweagent/config/extra/swebench_structure.yaml'
    config = yaml.safe_load(open(config_file_path, 'r'))
    from minisweagent.models import get_model
    from minisweagent.run.extra.swebench_all import get_sb_environment, DATASET_MAPPING
    from datasets import load_dataset
    instance_id = 'scikit-learn__scikit-learn-10297'
    model_name = 'openai/gpt-5-mini'
    dataset_path = DATASET_MAPPING['lite']
    split = 'test'
    instances = {
        inst["instance_id"]: inst  # type: ignore
        for inst in load_dataset(dataset_path, split=split)
    }
    instance = instances[instance_id]
    model_name = 'openai/gpt-5-mini'
    model = get_model(model_name)
    env = get_sb_environment(config, instance)
    workflow = construct_workflow(config, model=model, env = env )
    print(workflow)