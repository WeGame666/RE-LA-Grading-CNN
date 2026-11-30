from __future__ import annotations
import argparse, json, secrets, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.folds import configure_fold

MODEL_NAMES = (
    "efficientnet_b0",
    "densenet121",
    "mobilenet_v3_large",
    "resnet18",
    "resnet34",
    "resnet50",
)

def main() -> None:
    p=argparse.ArgumentParser(description="Run five-fold experiments sequentially")
    p.add_argument("--config",default="configs/train40_test10_5fold.yaml")
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, help="Defaults to the models enabled in the config")
    p.add_argument("--tasks",nargs="+",choices=["classification","regression"],default=["classification","regression"])
    p.add_argument("--batch-size",type=int); p.add_argument("--device")
    gpu_args=p.add_mutually_exclusive_group()
    gpu_args.add_argument("--gpu",type=int)
    gpu_args.add_argument("--gpus",nargs="+",type=int,help="GPU indices available to parallel jobs")
    p.add_argument("--jobs-per-gpu",type=int,default=1,help="Maximum concurrent jobs per GPU when using --gpus")
    p.add_argument("--seed",type=int,help="Use one explicit seed for every experiment")
    p.add_argument("--seeds",nargs="+",type=int,help="Run every fold for each listed seed")
    p.add_argument("--random-seed",action="store_true",help="Generate one seed per fold, shared by all models and tasks in that fold")
    p.add_argument("--parallel",type=int,default=None,help="Maximum number of concurrent training/evaluation jobs")
    p.add_argument("--resume-existing",action="store_true",help="Resume each run with an existing last.pt; start other runs normally")
    a=p.parse_args()
    if a.jobs_per_gpu < 1:
        p.error("--jobs-per-gpu must be at least 1")
    if a.gpus is not None and (any(gpu < 0 for gpu in a.gpus) or len(a.gpus) != len(set(a.gpus))):
        p.error("--gpus must contain distinct nonnegative indices")
    if a.gpus is not None and a.device == "cpu":
        p.error("--gpus cannot be used with --device cpu")
    if a.parallel is None:
        a.parallel=len(a.gpus)*a.jobs_per_gpu if a.gpus else 1
    if a.parallel < 1:
        p.error("--parallel must be at least 1")
    if sum((a.seed is not None, a.seeds is not None, a.random_seed)) > 1:
        p.error("--seed, --seeds and --random-seed are mutually exclusive")
    cfg=yaml.safe_load((ROOT/a.config).read_text(encoding="utf-8")); output=ROOT/cfg["output_dir"]; rows=[]
    if a.models is None:
        configured_models = cfg.get("models", {})
        a.models = [name for name in MODEL_NAMES if name in configured_models]
    if not a.models:
        p.error("The config must enable at least one supported model")
    if len(a.models) != len(set(a.models)) or len(a.tasks) != len(set(a.tasks)):
        p.error("--models and --tasks must not contain duplicates")
    if a.seed is None and a.seeds is None and not a.random_seed:
        a.seeds = cfg.get("seeds")
    if a.seeds is not None and (not a.seeds or len(a.seeds) != len(set(a.seeds))):
        p.error("Provide at least one seed and no duplicates")
    random_run_seed=secrets.randbelow(2_000_000_000)+1 if a.random_seed else None
    strategy=cfg.get("data",{}).get("split_strategy")
    single_split=strategy in ("holdout_82","train40_test10")
    holdout=strategy=="holdout_82"
    shared_validation=strategy in ("holdout_82","holdout_82_5fold","train40_shared_validation_5fold")
    if shared_validation:
        from src.utils import setup_logger
        summary_logger=setup_logger(output/"validation_summary.log")
        summary_logger.info("Validation is used for checkpoint selection and final evaluation; there is no independent test set.")
    folds=list([1] if single_split else range(1,6))
    # Calculate each fold's statistics before starting workers, avoiding concurrent writes.
    for fold in folds:
        fold_cfg=configure_fold(yaml.safe_load((ROOT/a.config).read_text(encoding="utf-8")),fold)
        if not (ROOT/fold_cfg["data"]["stats_file"]).is_file():
            subprocess.run([sys.executable,str(ROOT/"scripts/compute_stats.py"),"--config",a.config,"--fold",str(fold)],cwd=ROOT,check=True)
    import pandas as pd
    keys=("accuracy","precision_macro","recall_macro","specificity_macro","macro_f1","weighted_f1","auc_ovo_macro","pr_auc_macro","mse","mae","rmse","qwk")
    jobs=[]
    for model in a.models:
        for fold in folds:
            if a.random_seed:
                seeds=[random_run_seed + fold - 1]
            elif a.seeds is not None:
                seeds=a.seeds
            else:
                seeds=[a.seed if a.seed is not None else int(cfg["training"].get("seed",42))]
            for task in a.tasks:
                for seed in seeds:
                    jobs.append((model,fold,task,seed))

    gpu_slots=Queue()
    if a.gpus is not None:
        for gpu in a.gpus:
            for _ in range(a.jobs_per_gpu): gpu_slots.put(gpu)
    terminal_lock = threading.Lock()

    def run_job(job):
        gpu=gpu_slots.get() if a.gpus is not None else a.gpu
        try:
            return run_job_on_gpu(job,gpu)
        finally:
            if a.gpus is not None: gpu_slots.put(gpu)

    def run_job_on_gpu(job,gpu):
        model,fold,task,seed=job
        common=["--config",a.config,"--model",model,"--task-type",task,"--fold",str(fold),"--seed",str(seed)]
        if a.batch_size is not None: common += ["--batch-size",str(a.batch_size)]
        if a.device is not None: common += ["--device",a.device]
        if gpu is not None: common += ["--gpu",str(gpu)]
        run_dir=output/model/task/f"fold_{fold}"/f"seed_{seed}"
        run_dir.mkdir(parents=True,exist_ok=True)
        train_cmd=[sys.executable,str(ROOT/"scripts/train.py"),*common]
        if a.resume_existing and (run_dir/"last.pt").is_file(): train_cmd.append("--resume")
        print(f"Starting fold={fold} model={model} task={task} seed={seed} gpu={gpu}",flush=True)
        def run_and_stream(command, log):
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
            )
            def forward_output():
                while True:
                    chunk = process.stdout.read(4096)
                    if not chunk:
                        break
                    log.write(chunk)
                    log.flush()
                    text = chunk.decode("utf-8", errors="replace")
                    with terminal_lock:
                        sys.stdout.write(text)
                        sys.stdout.flush()
            reader = threading.Thread(target=forward_output)
            reader.start()
            return_code = process.wait()
            reader.join()
            if return_code:
                raise subprocess.CalledProcessError(return_code, command)
        try:
            with (run_dir/"process.log").open("ab") as log:
                run_and_stream(train_cmd, log)
                run_and_stream([sys.executable,str(ROOT/"scripts/test.py"),*common], log)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Job {job} failed; see {run_dir / 'process.log'}") from exc
        file=run_dir/("validation_eval" if shared_validation else "test_eval")/"metrics.json"
        metric=json.loads(file.read_text(encoding="utf-8"))
        print(f"Finished fold={fold} model={model} task={task} seed={seed}",flush=True)
        return {"model":model,"task":task,"fold":fold,"seed":seed,**{k:metric.get(k) for k in keys}}

    executor=ThreadPoolExecutor(max_workers=a.parallel)
    futures=[executor.submit(run_job,job) for job in jobs]
    try:
        for future in as_completed(futures):
            row=future.result()
            rows.append(row)
            if shared_validation:
                summary_logger.info("Validation results | model=%s task=%s fold=%d seed=%d | %s", row["model"], row["task"], row["fold"], row["seed"], ", ".join(f"{k}={row[k]:.4f}" for k in keys if isinstance(row.get(k), (int, float))))
    except BaseException:
        for future in futures: future.cancel()
        raise
    finally:
        executor.shutdown(wait=True)
    rows.sort(key=lambda row: (row["model"],row["task"],row["seed"],row["fold"]))
    output.mkdir(parents=True,exist_ok=True); frame=pd.DataFrame(rows)
    for key in keys: frame[key]=pd.to_numeric(frame[key],errors="coerce")
    if holdout:
        frame.to_csv(output/"holdout_validation_results.csv",index=False)
        print("Results are validation metrics; validation was also used for checkpoint selection.",flush=True)
        print(frame.to_string(index=False),flush=True)
        return
    if strategy == "train40_test10":
        frame.to_csv(output/"test_results.csv",index=False)
        print("Results are final test metrics; no validation set was used.",flush=True)
        print(frame.to_string(index=False),flush=True)
        return
    if shared_validation: print("Results are validation metrics; validation was also used for checkpoint selection. No independent test set.",flush=True)
    frame.to_csv(output/("fold_validation_results.csv" if shared_validation else "fold_results.csv"),index=False)
    summary=frame.groupby(["model","task"] + (["seed"] if a.seeds is not None else []))[[k for k in keys if k in frame]].agg(["mean","std"]); summary.to_csv(output/("fold_validation_mean_std.csv" if shared_validation else "fold_mean_std_results.csv"))
    if shared_validation: summary_logger.info("Five-fold validation results (mean and standard deviation):\n%s", summary.to_string())
    else: print(summary.to_string(),flush=True)
if __name__=="__main__": main()
