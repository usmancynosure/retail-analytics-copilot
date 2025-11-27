"""Simple test to debug the agent."""
from agent.graph_hybrid import app

def test_simple():
    inputs = {
        "question": "How many customers are there?",
        "format_hint": "int"
    }
    
    print("Starting test...")
    try:
        result = app.run(inputs["question"], inputs["format_hint"])
        print(f"\nResult: {result}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_simple()
