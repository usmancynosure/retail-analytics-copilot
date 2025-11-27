import dspy
import os

def init_dspy(model_name='phi3.5:3.8b-mini-instruct-q4_K_M', base_url='http://localhost:11434'):
    """
    Initialize DSPy with a local Ollama model.
    """
    print(f"Initializing DSPy with Ollama model: {model_name} at {base_url}")
    
    # Configure Ollama as the LM
    lm = dspy.LM(f"ollama/{model_name}", api_base=base_url, api_key="")
    
    dspy.configure(lm=lm)
    return lm
