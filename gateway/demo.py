"""Serve the local dashboard and gateway with a single Uvicorn worker."""
import argparse
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="local HTTP port (default: 8000)")
    generation = parser.add_mutually_exclusive_group()
    generation.add_argument("--live", dest="simulate", action="store_false", default=None,
                            help="use configured LLM providers")
    generation.add_argument("--simulate", dest="simulate", action="store_true",
                            help="use labeled generation placeholders")
    generation.add_argument("--local", action="store_true",
                            help="route among installed local Ollama demo models")
    args = parser.parse_args()
    if args.simulate is not None:
        os.environ["GATEWAY_SIMULATE_GENERATION"] = "1" if args.simulate else "0"
    os.environ["GATEWAY_LOCAL_GENERATION"] = "1" if args.local else "0"

    # Set this before PyTorch or FAISS is imported.
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    import uvicorn

    api_dir = Path(__file__).resolve().parents[1] / "toxicity-detection-api"
    sys.path.insert(0, str(api_dir))
    uvicorn.run("main:app", host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
