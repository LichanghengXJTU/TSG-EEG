"""Run: python examples/retrieval_smoke.py --output /tmp/tsg_eeg-smoke"""
import argparse
import json
from tsgeeg.retrieval.synthetic import smoke

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--grid-size", type=int, choices=(3, 4, 5, 6, 10), default=5)
    args = parser.parse_args()
    print(json.dumps(smoke(args.output, grid_size=args.grid_size), indent=2))
