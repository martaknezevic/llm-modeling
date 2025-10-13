


class PromptGenerator:
    
    def __init__(self, config):
        self.config = config
        self.think = config.task.think
        self.input_vars_string = ', '.join(config.env.input_variables[:-1]) + ' and ' + config.env.input_variables[-1]
        self.input_vars_string_abbr = self.input_vars_string
        if config.env.input_variables_abbr:
            self.input_vars_string_abbr = ', '.join(config.env.input_variables_abbr[:-1]) + ' and ' + config.env.input_variables_abbr[-1]
        self.few_shot_example_definition = config.prompts.few_shot_example_definition_singular if config.task.num_shots == 1 else config.prompts.few_shot_example_definition_plural
        self.few_shot_example_definition += '\n'
        self.prepare_initial_prompt()
        self.prepare_final_prompt()
        
    def prepare_initial_prompt(self):
        initial_prompt = self.config.prompts.initial_prompt
        initial_prompt = initial_prompt.replace('<FEW_SHOT_EXAMPLE_DEFINITION>', self.few_shot_example_definition if self.config.task.num_shots > 0 else "")
        
        if self.config.task.inquiry:
            examples = self.config.prompts.few_shot_examples_il
        else:
            examples = self.config.prompts.few_shot_examples_reason
        
        if self.config.task.num_shots == 0:
            shot_examples = None
        elif self.config.task.num_shots == 1:
            shot_examples = [examples[0]]
        elif self.config.task.num_shots == 3:
            shot_examples = examples
        else:
            raise ValueError("num_shots must be 0, 1, or 3")
        
        shot_examples = self.prepare_examples(shot_examples)
        initial_prompt = initial_prompt.replace('<FEW_SHOT_EXAMPLES>', shot_examples)
        initial_prompt = initial_prompt.replace('<THOUGHT_COMMAND>', f'\n{self.config.prompts.thought_command}' if self.think else "")
        initial_prompt = initial_prompt.replace('<HYPOTHESIS_COMMAND>', f'\n{self.config.prompts.hypothesis_command}' if self.config.task.inquiry else "")

        if self.config.task.inquiry == False and self.config.task.think == False:
            steps = self.config.prompts.ao_steps
        if self.config.task.inquiry == False and self.config.task.think == True:
            steps = self.config.prompts.aot_steps
        if self.config.task.inquiry:
            steps = self.config.prompts.il_steps

        initial_prompt = initial_prompt.replace('<STEPS>', steps)
        initial_prompt = initial_prompt.replace('<LIST_OF_VARIABLES>', self.input_vars_string)
        initial_prompt = initial_prompt.replace('<LIST_OF_VARIABLES_ABBR>', self.input_vars_string_abbr)
        initial_prompt = initial_prompt.replace('<NUMBER_OF_VARIABLES>', str(len(self.config.env.input_variables)))
        initial_prompt = initial_prompt.replace('<OUTPUT_VARIABLE>', self.config.env.output_variable)
        
        self.initial_prompt = initial_prompt
        
    def prepare_final_prompt(self):
        final_prompt = self.config.prompts.final_prompt
        final_prompt = final_prompt.replace('<FEW_SHOT_EXAMPLE_DEFINITION>', self.few_shot_example_definition if self.config.task.num_shots > 0 else "")

        if self.config.task.inquiry:
            examples = self.config.prompts.few_shot_examples_il
        else:
            examples = self.config.prompts.few_shot_examples_reason
        
        if self.config.task.num_shots == 0:
            shot_examples = None
        elif self.config.task.num_shots == 1:
            shot_examples = [examples[0]]
        elif self.config.task.num_shots == 3:
            shot_examples = examples
        else:
            raise ValueError("num_shots must be 0, 1, or 3")
        
        shot_examples = self.prepare_examples(shot_examples)
        final_prompt = final_prompt.replace('<FEW_SHOT_EXAMPLES>', shot_examples)
        final_prompt = final_prompt.replace('<THOUGHT_COMMAND>', f'\n{self.config.prompts.thought_command}' if self.think else "")
        final_prompt = final_prompt.replace('<HYPOTHESIS_COMMAND>', f'\n{self.config.prompts.hypothesis_command}' if self.config.task.inquiry else "")

        if self.config.task.inquiry == False and self.config.task.think == False:
            steps = self.config.prompts.ao_steps
        if self.config.task.inquiry == False and self.config.task.think == True:
            steps = self.config.prompts.aot_steps
        if self.config.task.inquiry:
            steps = self.config.prompts.il_steps

        final_prompt = final_prompt.replace('<STEPS>', steps)
        final_prompt = final_prompt.replace('<LIST_OF_VARIABLES>', self.input_vars_string)
        final_prompt = final_prompt.replace('<NUMBER_OF_VARIABLES>', str(len(self.config.env.input_variables)))
        final_prompt = final_prompt.replace('<OUTPUT_VARIABLE>', self.config.env.output_variable)
        
        self.final_prompt = final_prompt
        
    def prepare_current_prompt(self):
        self.current_prompt = self.initial_prompt.replace('<AGENT_HISTORY>', '')

    def prepare_current_final_prompt(self):
        if self.agent_history != '':
            tmp_history = '\nThese are the previous steps:\n' + self.agent_history
        else:
            tmp_history =  ''
        self.current_final_prompt = self.final_prompt.replace('<AGENT_HISTORY>', tmp_history)

    def prepare_examples(self, examples):
        if not examples:
            return ""
        
        processed_examples = []
        exclude_steps = []
        if not self.config.task.think:
            exclude_steps.append('Thought:')
        if not self.config.task.inquiry:
            exclude_steps.append('Hypothesis:')

        for ex in examples:
            ex = ex.replace(' Action:', '\nAction:')
            ex = ex.replace(' Thought:', '\nThought:')
            ex = ex.replace(' Observation:', '\nObservation:')
            ex = ex.replace(' Hypothesis:', '\nHypothesis:')
            processed_ex = ''
            for line in ex.split('\n'):
                if any(step in line for step in exclude_steps):
                    continue
                processed_ex += line + '\n'
            processed_examples.append(processed_ex.strip())

        final_examples = "\n".join(f"Example {i + 1}:\n{ex}" for i, ex in enumerate(processed_examples)) if self.config.task.num_shots > 1 else processed_examples[0]
        return final_examples

    def get_first_prompt(self):
        prompt = self.current_prompt.replace('<FINAL_COMMAND>', self.config.prompts.start_exploration_command)
        return prompt

    def get_prompt(self):
        prompt = self.current_prompt.replace('<FINAL_COMMAND>', self.config.prompts.continue_exploration_command)
        return prompt

    def get_final_prompt(self):
        prompt = self.current_final_prompt.replace('<FINAL_COMMAND>', self.config.prompts.finish_exploration_command)
        return prompt

    def update_agent_history(self, history: str):
        self.agent_history = history
        if self.agent_history != '':
            tmp_history = '\nThese are the previous steps:\n' + self.agent_history
        else:
            tmp_history =  ''
        self.current_prompt = self.initial_prompt.replace('<AGENT_HISTORY>', tmp_history)
        
    def append_guided_command(self, next_step):
        if next_step not in ['action', 'thought', 'hypothesis', 'finish']:
            raise ValueError(f"next_step must be one of {self.config.guidance_prompts}, got {next_step}")
        
        if next_step == 'action':
            guidance_command = self.config.prompts.guidance_prompts['action']
            if self.config.task.guided_exploration:
                guidance_command = self.config.prompts.guidance_prompts['action_guided']

        if next_step == 'thought':
            guidance_command = self.config.prompts.guidance_prompts['thought']
            if self.config.task.guided_reasoning:
                guidance_command = self.config.prompts.guidance_prompts['thought_guided']
                
        if next_step == 'hypothesis':
            guidance_command = self.config.prompts.guidance_prompts['hypothesis']
            
        if next_step == 'finish':
            guidance_command = self.config.prompts.finish_exploration_command

        guidance_command = self.add_output_variable_in_prompt(guidance_command)
        prompt = self.current_prompt.replace('<GUIDED_COMMAND>', f'\n{guidance_command}')
        return prompt
    
    def add_output_variable_in_prompt(self, guidance_command):
        return guidance_command.replace('<OUTPUT_VARIABLE>', self.config.env.output_variable)      
    
    