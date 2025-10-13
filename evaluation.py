import json
import re
from environment import Environment
from sympy import sympify, simplify




class Evaluator:
    def __init__(self, agent, config) -> None:
        self.env = Environment(config)
        self.agent = agent
        self.abstract_variable = config.env.abstract
    
    
    def prepare_expression(self, expr):
        # First handle ^ -> **
        expr = expr.replace('^', '**')

        # Define all patterns and their replacements
        patterns = [
            (r'(\d)([A-E])', r'\1*\2'),   # number followed by letter → 2a -> 2*a
            (r'([A-E])([A-E])', r'\1*\2'), # letter followed by letter → ab -> a*b
            (r'([A-E])\(', r'\1*('),     # letter followed by ( → a(b+c) -> a*(b+c)
            (r'\)([A-E])', r')*\1'),     # ) followed by letter → (a)b -> (a)*b
            (r'(\d)\(', r'\1*('),           # number followed by ( → 2(a+b) -> 2*(a+b)
            (r'\)(\d)', r')*\1'),   # ) followed by number → (a+b)2 -> (a+b)*2
            (r'\)\(', r'\)*\('),   # )( -> )*(
        ]

        # Keep applying until no pattern matches anymore
        while True:
            changed = False
            for pattern, replacement in patterns:
                if re.search(pattern, expr):
                    expr = re.sub(pattern, replacement, expr)
                    changed = True
            if not changed:
                break

        return expr
    
    def equations_equal(self, eq1: str, eq2: str) -> bool:
        """
        Check if two equations/expressions are mathematically equivalent.
        """
        try:
            expr1 = sympify(eq1)
            expr2 = sympify(eq2)
            return simplify(expr1 - expr2) == 0
        except Exception:
            return False
    
    
    def prepare_gpt_expr(self, expr):
        # Define all patterns and their replacements
        patterns = [
            (r'\\times', r' * '),   
            (r'\\cdot', r' * '), 
            (r"\\frac\{(.*?)\}\{(.*?)\}", r"(\1) / (\2)"),    
            (r'\\\(', r'('), 
            (r'\\\)', r')'),   
            (r'\\left\(', r'('),  
            (r'\\right\)', r')'),     

        ]
        # Keep applying until no pattern matches anymore
        while True:
            changed = False
            for pattern, replacement in patterns:

                if re.search(pattern, expr):
                    expr = re.sub(pattern, replacement, expr)
                    changed = True

            if not changed:
                break
        return expr
           

    def compare_models(self, equation):
        equation = equation.strip().replace('\*', '*')
        
        equation = self.prepare_gpt_expr(equation)

        if self.abstract_variable:
            equation = self.prepare_expression(equation)

        equation = equation.strip()
        if '=' in equation:
            # Split only on the first '='
            equation = equation.split('=', 1)[1].strip()

        return self.equations_equal(equation, self.env.equation)
    
    
    def evaluate_equation_fit(self, equation, observations: list[str]):
        equation = equation.strip().replace('\*', '*')
    
        equation = self.prepare_gpt_expr(equation)

        if self.abstract_variable:
            equation = self.prepare_expression(equation)
        
        equation = equation.strip()
        if '=' in equation:
            # Split only on the first '='
            equation = equation.split('=', 1)[1].strip() 
    
        for obs in observations:
            tmp_eq = equation
            
            obs_formatted = re.sub(r"(\w+):", r'"\1":', obs)
            obs_formatted = re.sub(r"(nan)", r'"\1"', obs_formatted)
            obs = eval(obs_formatted)
            for var in obs:
                if var in self.env.input_variables:
                    tmp_eq = tmp_eq.replace(var, str(obs[var]))

            try:
                res_eq = round(eval(tmp_eq), 3)
            except ZeroDivisionError:
                res_eq = "nan"
            except Exception as e:
                print(e)

            if res_eq != obs[self.env.output_variable]:
                return False

        return True
    
    def validate_equation_format(equation: str) -> bool:
        """
        Validate that an equation uses only allowed variables and basic operators.
        Allowed operators: + - * / ( ) =
        No plain numbers are allowed.
        """
        variables = self.env.input_variables + [self.env.output_variable]
        eq = equation.replace(" ", "")
        
        # Extract tokens: variables, numbers, operators, parens, =
        tokens = re.findall(r"[A-Za-z]+|\d+|[+\-*/=()]", eq)

        allowed_ops = {"+", "-", "*", "/", "(", ")", "="}

        for tok in tokens:
            if tok in allowed_ops:
                continue
            elif tok in variables:  # allowed variable
                continue
            else:
                return False

        # Must have at most one '='
        if tokens.count("=") > 1:
            return False

        return True
    
    def check_hypothesis_format(hypothesis):
        equation = equation.strip().replace('\*', '*')
        equation = self.prepare_gpt_expr(equation)
        if self.abstract_variable:
            equation = self.prepare_expression(equation)

        correct_format = self.validate_equation_format(equation)
        
        return correct_format

    
