import json
import click
from typing import List, Dict, Any
from agent.graph_hybrid import app

def run_agent(question: str, format_hint: str) -> Dict[str, Any]:
    """Run the agent for a single question."""
    try:
        result = app.run(question, format_hint)
        return {
            "final_answer": result.get("final_answer"),
            "sql": result.get("sql", ""),
            "citations": result.get("citations", []),
            "confidence": result.get("confidence", 0.5),
            "explanation": result.get("explanation", "Retail Analytics Copilot response."),
        }
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return {
            "final_answer": None,
            "sql": "",
            "citations": [],
            "confidence": 0.0,
            "explanation": f"Error: {str(e)}"
        }

@click.command()
@click.option('--batch', required=True, help='Path to input JSONL file')
@click.option('--out', required=True, help='Path to output JSONL file')
def main(batch, out):
    """Run the agent on a batch of questions."""
    results = []
    
    with open(batch, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            
            print(f"\n{'='*60}")
            print(f"Processing: {item['id']}")
            print(f"{'='*60}")
            
            output = run_agent(item['question'], item['format_hint'])
            
            result = {
                "id": item['id'],
                "final_answer": output["final_answer"],
                "sql": output["sql"],
                "confidence": output["confidence"],
                "explanation": output["explanation"],
                "citations": output["citations"]
            }
            
            results.append(result)
            print(f"Answer: {result['final_answer']}")
            print(f"Citations: {result['citations']}")
            
    with open(out, 'w', encoding='utf-8') as f:
        for res in results:
            f.write(json.dumps(res) + "\n")
            
    print(f"\n{'='*60}")
    print(f"Finished processing. Results written to {out}")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
