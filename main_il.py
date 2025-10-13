from environment import Environment
from agent import Agent
from promptgen import PromptGenerator
from evaluation import Evaluator
import hydra
from omegaconf import OmegaConf
import json
import wandb
from utils import *
from utilss import *
import re
import os


def run_agent(config: OmegaConf):
    env = Environment(config)
    agent = Agent(config)
    evaluator = Evaluator(agent, config)
    p = PromptGenerator(config)
    
    num_obs = 0
    num_calls = 0
    max_num_calls = (len(config.env.input_variables) * 6 + 1) * 3 # 200, 60
    agent_max_obs = config.agent.max_num_obs
    final_action = False
    end = False
    
    while num_obs <= agent_max_obs and num_calls <= max_num_calls:
        p.update_agent_history(agent.history)
        
        if not agent.history:
            prompt = p.get_first_prompt()
        
        else:
            prompt = p.get_prompt()
            
        stop_tokens = ["\nObservation:", '\n\n']
        print(num_obs, agent_max_obs)
        if check_steps_termination(agent.history, config):
            end = True
            print('terminating...')
        
        if num_obs == agent_max_obs or end==True:
            p.prepare_current_final_prompt()
            final_action = True
            prompt = p.get_final_prompt()
            print(prompt)
            stop_tokens = ["\nObservation:"]
        
        
        
        output = agent.act(prompt, stop=stop_tokens)
        num_calls += 1
        print(output)
        output = parse_output(output)
        output = find_valid_steps(output)
         
        if config.task.inquiry and config.task.verify:
            output, verified, a_b4_h, correct_hypothesis = check_and_verify_hyps(output, evaluator, agent, config)
            if not a_b4_h and verified:
                output_steps = find_valid_steps(output)
                step = f"{output_steps}\n"
                agent.update(step)
                
                if correct_hypothesis:
                    end = True
                continue 
            
        try:
            action, output_steps = extract_action_and_steps(output)
        except Exception as e:
            print(f"Error parsing output: {e}")
            raise e

        agent.update(f'{output_steps}\n')
        
        if not action:
            continue
            
        try:
            observation, done, model = env.step(action)
        except Exception as e:
            if str(e).startswith("Error: It is not allowed to set variable"):
                agent.update(f"{str(e)}\n")
                continue
            else:
                raise e
        
        if not done:
            num_obs += 1  
            json_str = json.dumps(observation).replace('"', "")
        else:
            break  
        
        agent.update(f'Observation: {json_str}\n')
        
        
    evaluator = Evaluator(agent=agent, config=config)    
    
    compare_models, eval_fit = None, None
    try:
        compare_models = evaluator.compare_models(
            model
        )
        eval_fit = evaluator.evaluate_equation_fit(
            model, agent.get_observations()
        )
    except Exception as e:
        print(e)

    with open(os.path.join(config.output_dir, "agent_history.txt"), "w") as f:
        f.write(agent.history)
        
    if config.wandb.use_wandb:
        wandb.log(
            {
                "agent_equation": model,
                "correct_equation": env.getProcessEquation(),
                "eval_fit": eval_fit,
                "compare_models": compare_models,
                "num_observations": num_obs,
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