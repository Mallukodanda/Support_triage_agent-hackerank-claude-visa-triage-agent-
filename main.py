from triage_agent import SupportTriageAgent
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Domain Support Triage Agent")
    parser.add_argument("--input", default="data/support_tickets.csv", help="Input CSV file")
    parser.add_argument("--output", default="output.csv", help="Output CSV file")
    args = parser.parse_args()

    agent = SupportTriageAgent()
    agent.run(input_path=args.input, output_path=args.output)