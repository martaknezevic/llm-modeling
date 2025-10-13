from openai import OpenAI
from typing import List, Tuple
import os
import requests
import json
from datetime import datetime


class Agent:
    def __init__(self, config ):
        self.model = config.agent.model_name
        self.temperature = config.agent.temperature
        self.max_tokens = config.agent.max_tokens

        if config.agent.local:
            self.client = OpenAI(base_url="http://0.0.0.0:8000/v1", api_key="unused")
        else:
            gpt_api_key = os.getenv('OPENAI_API_KEY', default=None)
            self.client = OpenAI(api_key=gpt_api_key)

        
        self.thoughts: List[str] = []
        self.interactions: List[str] = []
        self.history = ""
        self.config = config
        self.hypotheses: List[str] = []
        
    def log_response(self, response, output_dir):
        """Append the GPT response as a single line JSON into the log file."""
        log_path = os.path.join(output_dir, 'log.jsonl')
        
        if hasattr(response, 'to_dict'):
            response_data = response.to_dict()
        else:
            response_data = dict(response)
        
        with open(log_path, 'a', encoding='utf-8') as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "response": response_data
            }, f, ensure_ascii=False)
            f.write('\n')

    def act(self, prompt: str, stop: List[str]):
        res = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            stop=stop,
            max_tokens=self.max_tokens,
            top_p=1.0,
            messages=[
                {"role": "user", "content": prompt},
            ],
        )
        
        self.log_response(res, self.config.output_dir)
        return res.choices[0].message.content
    
    def act_debug(self):
        lines = []
        while True:
            line = input()
            if not line:
                break
            lines.append(line)

        text = "\n".join(lines)
        return text 

    def update(self, agent_output: str):
        actions = agent_output.split("\n")
        for action in actions:
            action = action.strip()
            if action.startswith("Thought:"):
                self.thoughts.append(action.split("Thought:")[1].strip())
            elif action.startswith("Action:") or action.startswith("Observation:"):
                self.interactions.append(action)
            elif action.startswith("Hypothesis:"):
                self.hypotheses.append(action)
        self.history = agent_output if self.history == None else self.history + agent_output

    def get_observations(self):
        observations = []
        for interaction in self.interactions:
            if interaction.startswith("Observation:"):
                observations.append(interaction.split("Observation:")[1].strip())
        return observations