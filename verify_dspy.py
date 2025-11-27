import dspy
from agent.dspy_config import init_dspy
from agent.dspy_signatures import BasicQA

def main():
    # Initialize DSPy
    lm = init_dspy()
    
    # Create a predictor
    qa = dspy.Predict(BasicQA)
    
    # Test question
    question = "What is the capital of France?"
    print(f"\nQuestion: {question}")
    
    # Get prediction
    response = qa(question=question)
    print(f"Answer: {response.answer}")
    
    print("\nDSPy setup verification complete!")

if __name__ == "__main__":
    main()
