import random
import numpy as np
import uuid
from datetime import datetime
import re

def set_seed(seed: int):
    random.seed(seed)           
    np.random.seed(seed)       

def generate_random_folder_name():
    return str(uuid.uuid4())

def generate_timestamped_folder_name():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def parse_finish_action(output):
    action = ''
    if output.startswith('Action:'):
        action = output.split("Action:")[1].split("\n")[0].strip()
    elif output.startswith('finish:'):
        ag_model = output.split('finish:')[1].strip()
        action = f'finish({ag_model})'
        output = f'Action: {action}'
    elif output.startswith('finish('):
        action = f'{output}'
        output = f'Action: {action}'
    else:
        action = 'finish(' + output.split('\n')[0]
        action = action.strip()
        output = 'Action: finish' + output
    return action, output


def find_valid_steps(output: str):
    output_steps = []
    for line in output.split("\n"):
        if (
            line.startswith("Observation:")
            or line.startswith("Action:")
            or line.startswith("Thought:")
            or line.startswith("Hypothesis:")
        ) and line.strip() != 'Observation:':
            output_steps.append(line)
        if line.startswith("Action"):
            break
    return "\n".join(output_steps)

def parse_output(output):
    steps = output.split('\n')
    res = []
    for step in steps:
        if step.startswith('finish:'):
            step = 'Action: finish(' + step[len('finish:'):] + ')'
        
        if step.startswith('set('):
            step = 'Action: ' + step
        if step.startswith('finish('):
            step = 'Action: ' + step
        if step.startswith('Action:'):
            match = re.search(r"(Action:.*\(.*?\))[^\)]*$", step)
            if match:
                step = match.group(1)
        res.append(step)
    return '\n'.join(res)

def check_and_verify_hyps(output, evaluator, agent, config):
    verified = False
    a_b4_h = False
    correct_hypothesis = False
    
    output_steps = []
    for line in output.split('\n'):
        output_steps.append(line)
        if line.startswith('Action:'):
            a_b4_h = True
        elif line.startswith('Hypothesis:'):
            hypothesis_step_content = line[len('Hypothesis:'):].strip()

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
                    conclusion = config.prompts.eval_fit_conclusion # "Although all the previous observations fit hypothesis, I will explore more because hypothesis might not be correct.\n"    

                elif eval_fit and compare_models:
                    conclusion = config.prompts.correct_hypothesis_conclusion 
                    correct_hypothesis = True
                else:
                    conclusion = config.prompts.wrong_hypothesis_conclusion.replace('<PREVIOUS_HYPOTHESIS>', hypothesis_step_content)
        
            except Exception as e:
                conclusion = config.prompts.wrong_hypothesis_format # 'This is wrong hypothesis format. The hypothesis should be written as inline expression with operators in plain text using only following operators: +, -, *, / and (), and existing variables.\n'

            conclusion = conclusion.replace('<OUTPUT_VARIABLE>', config.env.output_variable)   
            output_steps.append(f'Thought: {conclusion}')
            verified = True
            break
        
    output = '\n'.join(output_steps)   
    return output, verified, a_b4_h, correct_hypothesis

def extract_action_and_steps(output: str):
    action = None
    output_steps = []
    for line in output.split("\n"):
        if line.startswith("Action:"):
            action_match = re.search(r"Action:\s*(set\(.*\)|finish\(.*\))", line)
            if action_match:
                action = action_match.group(1).strip()
                output_steps.append(f"Action: {action}")
            break
        elif line.startswith("Observation:") or line.startswith("Thought:") or line.startswith("Hypothesis:"):
            output_steps.append(line)
    return action, "\n".join(output_steps)