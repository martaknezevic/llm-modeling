import re
import warnings

class Environment:
    def __init__(self, config):

        self.config = config
        self.variables = {}
        self.input_variables = []
        self.output_variable = "Y"

        if config.env.input_variables_abbr:
            input_variables = config.env.input_variables_abbr
        else:
            input_variables = config.env.input_variables

        if input_variables:
            for var in input_variables:
                self.variables[var] = 0
                self.input_variables.append(var)
            if config.env.output_variable_abbr:
                self.output_variable = config.env.output_variable_abbr
            else:
                self.output_variable = config.env.output_variable
            print(f"Input variables: {self.input_variables}, Output variable: {self.output_variable}")
        elif "num_vars" in config:
            for i in range(config["num_vars"]):
                var_name = chr(65 + i)  # ASCII value of 'A' is 65
                self.variables[var_name] = 0
                self.input_variables.append(var_name)
                
        else:
            raise ValueError("Invalid configuration: check whether there are num_vars or variable names defined in config.")

        print(config.env.equation)
        self.set_equation(config.env.equation)
        self.done=False

    def set_equation(self, eq):
        """
        Validate self.equation to ensure:
        - It contains ONLY variable names (letters/underscores) and operators + - * / (and whitespace).
        - No numbers (digits) are present anywhere.
        - Any variable tokens not already in self.variables are added to it.
        Raises:
        Warning if illegal characters/operators/numbers are present or if new variables are discovered.
        Returns:
        True if the equation passes the checks (after possibly adding new variables).
        """

        eq = eq.replace('^', '**')

        # Only valid characters
        if re.search(r"[^A-Za-z_\+\-\*/\(\)\sΔπ\.0-9ωαηρℓ]", eq):
            raise ValueError("Equation contains illegal characters.")

        self.equation = eq
        return True
    
    def prepare_eval_equation(self, equation: str):
        """
        Prepares the equation for evaluation by replacing the squared variables.

        Parameters:
        equation (str): The equation provided by the user.

        Returns:
        str: The equation with variables replaced by their keys.
        """
        names = sorted(self.input_variables, key=len, reverse=True)

        # Match whole identifiers (not part of a longer name): \w = [A-Za-z0-9_]
        pattern = r'(?<!\w)(' + '|'.join(map(re.escape, names)) + r')(?!\w)'

        def repl(m: re.Match) -> str:
            name = m.group(1)
            return str(self.variables[name])

        return re.sub(pattern, repl, equation)
    
    def calculate(self):
        """
        Calculates the output variable based on the equation provided.

        Returns:
        dict: The updated variables.
        """
        
        try:
            eq = self.prepare_eval_equation(self.equation)
            output_var = eval(eq)
            self.variables[self.output_variable] = round(output_var, 3)
        except ZeroDivisionError:
            output_var = "nan"
            self.variables[self.output_variable] = output_var
        except Exception as e:
            print(e)
            raise Exception('Error in calculation')

        return self.variables
   

    def set(self, var_name: str, value: float):
        """
        Sets the value of a variable and recalculates the output variable.

        Parameters:
        var_name (str): The name of the variable to set.
        value (float): The value to set the variable to.

        Returns:
        dict: The updated variables after recalculation.
        """
        if var_name in self.input_variables:
            self.variables[var_name] = value
            return self.calculate()
        else:
            error_string = self.config.prompts.wrong_variable_name_format.replace('<VARIABLE_NAME>', var_name)
            raise ValueError(f"Error: {error_string}")

    def getProcessEquation(self):
        """
        Returns the process equation.

        Returns:
        str: The equation as a formatted string.
        """
        return f"{self.output_variable} = {self.equation}"

    def step(self, action: str):
        if action.startswith("set"):
            
            action = action.replace('\_', '_')
            vars = re.search(r"\((.*)\)", action).group(1).split(",")
            
            res = None
            for var in vars:
                # using re extract variable name
                match = re.search(r"(\w+) *= *(-?\d+(\.\d+)?)", var)

                if match:
                    variable = match.group(1)
                    value = float(match.group(2))
                    value = int(value) if value.is_integer() else value

                    if variable not in self.input_variables and str(variable).lower() in self.input_variables:
                        variable = str(variable).lower()
                    
                    function_name = f"set"
                    if hasattr(self, function_name):
                        try: 
                            res = getattr(self, function_name)(variable, value)
                        except Exception as e:
                            raise e
                    
            return res, self.done, None
                
        elif action.startswith("finish"):
            self.done = True
            action = action.split('\n')[0].split('#')[0].strip()
            action = action.replace('Hypothesis:', '')
            match = re.search(r"finish\((.*?)\)[^\)]*$", action)
            if match:
                model = match.group(1)
            else:
                match = re.search(r"finish\((.*?)$", action) 
                if match:
                    model = match.group(1)
            return None, self.done, model

