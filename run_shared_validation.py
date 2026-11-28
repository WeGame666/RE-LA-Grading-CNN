"""Run five folds, reusing each fold's validation set for evaluation."""
import sys

if __name__ == "__main__":
    from scripts.run_all import main
    print("Running five folds with shared validation/evaluation: each fold's validation "
          "set selects the checkpoint and is evaluated afterward. Metrics are not "
          "independent test metrics.", flush=True)
    if not any(arg == "--config" or arg.startswith("--config=") for arg in sys.argv[1:]):
        sys.argv.extend(["--config", "configs/train40_shared_validation_5fold.yaml"])
    if not any(arg == option or arg.startswith(option + "=") for arg in sys.argv[1:]
               for option in ("--parallel", "--gpus")):
        sys.argv.extend(["--parallel", "2"])
    main()
