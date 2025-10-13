from environment import Environment
from agent import Agent
from promptgen import PromptGenerator
from evaluation import Evaluator
import hydra
from omegaconf import OmegaConf
import json
import wandb
from utils import *
import re
import os
from dataclasses import dataclass


@dataclass
class ExplorationStatus:
    num_actions: int = 0
    num_hyps: int = 0
    explored_vars: str = ''
    fin: bool = False
    num_loop: int = 0
    next_step: str = None
    
    def __post_init__(self):
        if self.next_step not in ['action', 'observation', 'hypothesis', 'thought']:
            raise ValueError(f'Invalid next step: {self.next_step}')

def parse_act(output, agent, env, evaluator, config):
    interact = False
    hyp = False
    compare_models = False
    finish=False

    if output.startswith('finish'):
        output = 'Action: ' + output
    
    if output.startswith('Thought:') and output[-1] != '\n':
        output = output + '\n'
        step = output
    
    elif output.startswith('Action'):
        action = output.split("Action:")[1].split("\n")[0].strip()
        try:
            observation, done, model = env.step(action)
        except Exception as e:
            if 'does not exist' in str(e):
                step = f"{output}\nError: You can only set values to available variables.\n"
                done = False
                observation = None
                
        if done:
            agent.resulting_model = model
            finish = True
            hyp=model
            
            try:
                compare_models = evaluator.compare_models(
                model
            )
            except Exception as e:
                print(e)
                
            step = f"{output}"
        
        if observation:
            json_str = json.dumps(observation)
            json_str = json_str.replace('"', "")
            step = f"{output.strip()}\nObservation: {json_str}\n"

        interact = True
        
    elif output.startswith('Hypothesis:'):
        hypothesis_step_content = output[len('Hypothesis:'):].strip()
        print(hypothesis_step_content)
        
        try:
            compare_models = evaluator.compare_models(
                hypothesis_step_content
            )
            eval_fit = evaluator.evaluate_equation_fit(
                hypothesis_step_content, agent.get_observations()
            )
            
            print(f'Compare models:{compare_models}')
            print(f'Validation of eval_fit:{eval_fit}')
        
            if eval_fit and not compare_models:
                conclusion = config.prompts.eval_fit_conclusion 
            elif eval_fit and compare_models:
                conclusion = config.prompts.correct_hypothesis_conclusion 
            else:
                conclusion = config.prompts.wrong_hypothesis_conclusion.replace('<PREVIOUS_HYPOTHESIS>', hypothesis_step_content)
        except Exception as e:
            print(e)
            conclusion = config.prompts.wrong_hypothesis_format
            
        conclusion = conclusion.replace('<OUTPUT_VARIABLE>', config.env.output_variable)   
        step = f'{output.strip()}\nThought: {conclusion}\n'

    print(step)
    return interact, hyp, compare_models, step, finish

def run_agent(config):
    
    assert not (config.task.guided_instructions and config.task.guided_exploration), "You can not use both guided instructions and guided strategy at the same time."
    assert not (config.task.guided_instructions and config.task.guided_reasoning), "You can not use both guided instructions and guided reasoning at the same time."
    
    env = Environment(config)
    agent = Agent(config)
    evaluator = Evaluator(agent, config)
    p = PromptGenerator(config)
    
    status = ExplorationStatus(next_step='action')
    la1_steps = config.task.la1_steps      
    
    # AOT - initial exploration
    while status.num_actions <= la1_steps + 1:
        p.update_agent_history(agent.history)
        
        if agent.history == '':
            if config.task.guided_exploration:
                prompt = p.current_prompt.replace('<GUIDED_COMMAND>', config.prompts.guidance_prompts['action_guided_start'])
            else:
                prompt = p.current_prompt.replace('<GUIDED_COMMAND>', config.prompts.guidance_prompts['action_start'])
        else:
            prompt = p.append_guided_command(status.next_step)
        
        stop_tokens = ["\nObservation:", '\n\n', '\n']
        
        output = agent.act(prompt, stop=stop_tokens)
        
        print(output)
        interact, hyp, compare_models, step, finish = parse_act(output, agent, env, evaluator, config)  
        
        if interact:
            if finish:
                break
            status.num_actions += 1
            status.next_step = 'thought'
            
        elif status.next_step == 'thought':
            if 'Action:' in step:
                step = step[:step.index('Action:')].strip()

            status.next_step = 'action'
        
        if status.num_actions > la1_steps:
            status.num_actions -= 1
            break
        
        agent.update(step)
        
        if status.num_actions == la1_steps and status.next_step != 'thought':
            break        
        
    # iterative loops of inquiry
    if not finish: 
        status.next_step = 'hypothesis'    
        for ee in range(config.task.exploration_epochs):
            num_seq_hyp = 0
            while status.num_actions <= config.task.la1_steps + config.task.la2_steps * (ee + 1) + 1:
                p.update_agent_history(agent.history)
                prompt = p.append_guided_command(status.next_step)
                
                
                output = agent.act(prompt, stop=stop_tokens)
                interact, hyp, compare_models, step, finish = parse_act(output, agent, env, evaluator, config)
                
                if status.next_step == 'hypothesis' and config.prompts.wrong_hypothesis_format in step and num_seq_hyp < 3:
                    agent.update(step)
                    num_seq_hyp += 1
                    continue

                if hyp and not finish:
                    status.next_step = 'action'

                elif interact:
                    if finish:
                        break

                    status.next_step = 'thought'
                    status.num_actions += 1

                else:
                    status.next_step = 'action'    
                    
                if config.task.la2_steps == 0:
                    agent.update(step)
                
                agent.update(step)

                if status.num_actions == config.task.la1_steps + config.task.la2_steps * (ee + 1) and status.next_step != 'thought':
                    break

                if compare_models:
                    break
                
            if compare_models or finish:
                break
            
            status.next_step = 'hypothesis'
        
        if not finish:
            # finish exploration
            p.update_agent_history(agent.history)
            p.prepare_current_final_prompt()
            prompt = p.get_final_prompt()
            stop_tokens = ["\nObservation:"]
            output = agent.act(prompt, stop=stop_tokens)
            print(output)
            action, output = parse_finish_action(output)
            agent.update(output)

            _, done, model = env.step(action)
            agent.resulting_model = model
            
            try:
                compare_models = evaluator.compare_models(
                    agent.resulting_model
                )
                
                print(f'Compare models:{compare_models}')
            except Exception as e:
                print(e)
    else:
        agent.update(step)
    
    ####################################################################################################################
    
    with open(os.path.join(config.output_dir, "agent_history.txt"), "w") as f:
        f.write(agent.history)
    
    if config.wandb.use_wandb:
        wandb.log(
            {
                "agent_equation": agent.resulting_model,
                "correct_equation": env.getProcessEquation(),
                "compare_models": compare_models,
            }
        )


@hydra.main(config_path="configs", config_name="base", version_base="1.1")
def main(config: OmegaConf):

    # seed everything
    set_seed(21)

    if config.wandb.use_wandb:
        # initialize wandb
        wandb.init(
            project=config.wandb.project_name,
            config=OmegaConf.to_container(config, resolve=True, throw_on_missing=True),
            tags=config.wandb.tags,
        )

    run_agent(config)

    if config.wandb.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
