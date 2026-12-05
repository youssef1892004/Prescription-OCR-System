import argparse
import os
import sys

from ocr_models import DEFAULT_PRODUCTION_MODEL_ID, MODEL_PROFILES


def main():
    parser = argparse.ArgumentParser(description="Handwritten Prescription OCR System - Unified CLI Controller")
    parser.add_argument("--server", action="store_true", help="Start the Flask web application server")
    parser.add_argument("--evaluate-crnn", action="store_true", help="Evaluate CRNN baseline on BD test set")
    parser.add_argument("--benchmark", action="store_true", help="Run TrOCR evaluation benchmark on BD test set")
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_PRODUCTION_MODEL_ID,
        choices=sorted(MODEL_PROFILES.keys()),
        help="Explicit OCR model profile identifier",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit for benchmark")
    parser.add_argument("--port", type=int, default=5000, help="Port for --server")
    args = parser.parse_args()

    print("=" * 68)
    print("  HANDWRITTEN PRESCRIPTION OCR SYSTEM (DECISION-SUPPORT PROTOTYPE) ")
    print("=" * 68)

    if args.server:
        os.environ["RX_OCR_MODEL_ID"] = args.model_id
        os.environ["PORT"] = str(args.port)
        from app import app
        print(f"\nStarting Flask Web Server with model '{args.model_id}' on http://127.0.0.1:{args.port}\n")
        app.run(host="0.0.0.0", port=args.port, debug=False)

    elif args.evaluate_crnn:
        from evaluate import evaluate_test_set
        evaluate_test_set()

    elif args.benchmark:
        from benchmark_metrics import run_benchmark
        bd_model = args.model_id if args.model_id != DEFAULT_PRODUCTION_MODEL_ID else "trocr_bd_finetuned"
        run_benchmark(sample_limit=args.limit, model_id=bd_model)

    else:
        print("\nAvailable Explicit Model Profiles:")
        for mid, prof in MODEL_PROFILES.items():
            exists_note = (
                f" [Present: {os.path.exists(prof.checkpoint)}]" if prof.is_local_checkpoint else " [HuggingFace Pretrained]"
            )
            print(f"  - {mid:<24} -> {prof.checkpoint}{exists_note}")

        print("\nUsage Commands:")
        print("  - Start Web Server:       python main.py --server")
        print("  - Evaluate CRNN Baseline: python main.py --evaluate-crnn")
        print("  - Benchmark TrOCR (Full): python main.py --benchmark")
        print("=" * 68)


if __name__ == "__main__":
    main()
