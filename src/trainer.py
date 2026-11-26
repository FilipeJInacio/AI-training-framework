import csv
import json
import logging
import os
import re
import shutil
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from matplotlib.figure import Figure

import importlib
import math
import random
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from itertools import islice
from time import perf_counter

import numpy as np
import torch
from filelock import FileLock
from torch import nn


def resolve_path(path, *parts, base=None, strict=True, pattern=None, relative_to=None, relative_from=None):
    # path: File or directory to resolve (str or Path). Expands "~".
    #       Example: "assets", "/project/assets/target.xml", "~/models".

    # parts: Optional path components appended to path.
    #        Example: resolve_path("assets", "models", "target.xml").

    # base: Directory used when path is relative. Ignored when path is absolute.
    #       Example: path="assets", base="/project" -> "/project/assets".

    # strict: Require the constructed path to exist; otherwise raise
    #         FileNotFoundError. Set False to allow paths not yet created.
    #         Example: resolve_path("/project/new.xml", strict=False).

    # pattern: Glob pattern searched within the constructed directory.
    #          Requires exactly one matching file; otherwise raises ValueError.
    #          Example: path="/project/assets", pattern="*.xml".
    #          Use "**/*.xml" to also search subdirectories.

    # relative_to: Return the result relative to this directory.
    #              Example: path="/project/assets/target.xml",
    #              relative_to="/project" -> "assets/target.xml".

    # relative_from: Return the result relative to this file's parent directory.
    #                Example: path="/project/assets/target.xml",
    #                relative_from="/project/config/scene.xml"
    #                -> "../assets/target.xml".

    # relative_to and relative_from are mutually exclusive.
    # Without either option, returns an absolute Path.
    # Examples above use POSIX paths; output follows the operating system.

    if relative_to is not None and relative_from is not None:
        raise ValueError("Use either relative_to or relative_from")

    path = Path(path).expanduser()

    if not path.is_absolute():
        if base is not None:
            path = Path(base).expanduser()/path
        else:
            raise ValueError("Relative path requires a base directory")

    path = path.joinpath(*parts).resolve(strict=strict)

    if pattern is not None:
        matches = sorted(match for match in path.glob(pattern) if match.is_file())
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one file matching {pattern!r} in {path}, found {len(matches)}')
        path = matches[0].resolve(strict=strict)

    if relative_from is not None:
        root = Path(relative_from).expanduser().resolve().parent
    elif relative_to is not None:
        root = Path(relative_to).expanduser().resolve()
    else:
        return path

    return Path(os.path.relpath(path, root))

ROOT = Path(__file__).resolve().parents[1]

@contextmanager
def run_logger(directory):
    log = logging.Logger("training", logging.DEBUG)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    file_handler = logging.FileHandler(directory / "train.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    handlers = [console_handler, file_handler]
    try:
        for handler in handlers:
            handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            log.addHandler(handler)
        yield log
    except Exception:
        log.exception("Run failed")
        raise
    finally:
        for handler in handlers:
            handler.close()

@contextmanager
def atomic_file(path):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        yield temp_path
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)

def write_json(path, data):
    with atomic_file(path) as temp:
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def random_state(experiment, device):
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (algorithm, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "loaders": {k: g.get_state() for k, g in loader_generators(experiment)},
    }

def restore_random_state(state, experiment, device):
    random.setstate(state["python"])
    np.random.set_state(tuple(state["numpy"]))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    for name, generator in loader_generators(experiment):
        generator.set_state(state["loaders"][name])

def loader_generators(experiment):
    # Yield (checkpoint key, generator) pairs for saving and restoring loader randomness.
    loaders = {"train": experiment.train, "validation": experiment.validation, "test": experiment.test}
    for split_name, loader in loaders.items():
        # The loader can seed workers, while samplers can randomize samples or batches.
        components = {"loader": loader, "sampler": loader.sampler, "batch_sampler": loader.batch_sampler}
        for component_name, component in components.items():
            # Only explicit generators have their own state to checkpoint.
            generator = getattr(component, "generator", None)
            if isinstance(generator, torch.Generator):
                checkpoint_key = f"{split_name}.{component_name}"
                yield checkpoint_key, generator

def save_checkpoint(directory, name, state):
    with atomic_file(directory / f"{name}.pt") as temp:
        state["name"] = name
        torch.save(state, temp)

def write_history(directory, history):
    with atomic_file(directory / "history.csv") as temp:
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)

def get_model_name(model_dir, model_version_name):
    # if "1", "01" or "00000001" ... -> epoch_1.pt is the model name
    # if "2", "02" or "00000002" ... -> epoch_2.pt is the model name
    # ...
    # if "10", "010" or "00000010" ... -> epoch_10.pt is the model name
    # ...
    # if "last" -> search for the last epoch checkpoint in model_dir and return its name
    # if "best" -> best.pt is the model name

    if model_version_name == "last":
        checkpoints = []
        for path in model_dir.iterdir():
            match = re.fullmatch(r"epoch_([0-9]+)\.pt", path.name)
            if match and path.is_file():
                checkpoints.append((int(match.group(1)), path.name))

        if not checkpoints:
            raise FileNotFoundError(f"No epoch checkpoints found in {model_dir}")

        _, model_name = max(checkpoints)
        return model_name

    if model_version_name == "best":
        model_name = "best.pt"
    elif re.fullmatch(r"[0-9]+", model_version_name):
        model_name = f"epoch_{int(model_version_name)}.pt"
        print("TEST TO BE REMOVED: model_name = ", model_name) #! TO REMOVE
    else:
        raise ValueError(f"Invalid model version: {model_version_name!r}")

    if not (model_dir / model_name).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {model_dir / model_name}")

    return model_name

def validate_batch_mean(value, name, location):
    if isinstance(value, torch.Tensor) and value.ndim != 0:
        raise ValueError(f"{location}: {name} must return a scalar batch mean")
    number = float(value.detach() if isinstance(value, torch.Tensor) else value)
    if not math.isfinite(number):
        raise FloatingPointError(f"{location}: non-finite {name} ({number})")
    return number

def describe(tensor):
    return f"{tuple(tensor.shape)} {tensor.dtype} {tensor.device}"

def plot_history(directory, history):
    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    for split in ("train", "validation"):
        ax.plot([r["epoch"] for r in history], [r[f"{split}_loss"] for r in history], label=split)
    ax.set(xlabel="Epoch", ylabel="Loss", title="Training and validation loss")
    ax.legend()
    with atomic_file(directory / "loss.png") as temp:
        fig.savefig(temp, format="png")




def build(config_dir):
    module_name = ".".join((*resolve_path(config_dir, relative_to=ROOT).parts, "config"))
    config = importlib.import_module(module_name) # Import the config.py file
    settings = config.SETTINGS

    if settings.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, but the configuration specifies device='cuda'.")
    if settings.device == "cpu" and not torch.cpu.is_available():
        raise RuntimeError("CPU is not available, but the configuration specifies device='cpu'.")
    device = torch.device(settings.device)

    # Validate settings
    #! Not feeling like it

    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)

    experiment = config.build_experiment(ROOT / "data", settings) # Get input data

    # Validate experiment
    #! Not feeling like it

    if "loss" in experiment.metrics:
        raise ValueError("The metric name 'loss' is reserved for the optimization loss")
    for fn in (experiment.loss, *experiment.metrics.values()):
        if isinstance(fn, nn.Module):
            fn.to(device)
    for split in ("train", "validation", "test"):
        if not len(getattr(experiment, split)):
            raise ValueError(f"The {split} loader has no batches")

    return experiment, settings, device

def epoch_pass(experiment, task_name, device, epoch, debug, log, detect_training_anomalies=False):
    task_is_train = True if task_name == "train" else False
    experiment.model.train(task_is_train)
    dataset = getattr(experiment, task_name) # Get the DataLoader (already built dataset)
    totals = dict.fromkeys(("loss", *experiment.metrics), 0.0) # Create a dictionary with loss (used for optimization) and all requested metrics
    count = 0
    with torch.enable_grad() if task_is_train else torch.inference_mode():
        for index, batch in enumerate(dataset, 1):
            location = f"{task_name} epoch {epoch} batch {index}"

            inputs, target = experiment.prepare_batch(batch) if experiment.prepare_batch else batch # Pre-processing function (avoid using)

            if isinstance(inputs, torch.Tensor): # Without this wrapper, model(*inputs) passes 32 separate arguments, one tensor of shape [20] per sample.
                inputs = (inputs,)
            inputs = tuple(x.to(device) for x in inputs)
            target = target.to(device)

            # Validation checks
            if target.ndim == 0 or not len(target):
                raise ValueError(f"{location}: targets need a nonempty batch dimension")
            #! Not feeling like doing all others
            
            if task_is_train:
                experiment.optimizer.zero_grad(set_to_none=True) # Put the gradients to None instead of 0 (why? because it is faster and uses less memory, apparently)

            # With a security manager, execute the model, loss function and calculate the gradients.
            anomaly = torch.autograd.detect_anomaly() if task_is_train and detect_training_anomalies else nullcontext()
            with anomaly:
                predicted = experiment.model(*inputs)
                loss = experiment.loss(predicted, target)
                values = {"loss": validate_batch_mean(loss, "loss", location)}
                if task_is_train:
                    loss.backward()

            if debug:
                log.debug("%s inputs=%s target=%s prediction=%s loss=%.8g", location, [describe(x) for x in inputs], describe(target), describe(predicted), values["loss"])
                if task_is_train:
                    grads = [p.grad for p in experiment.model.parameters() if p.grad is not None]
                    if not grads or not all(g.isfinite().all() for g in grads):
                        raise FloatingPointError(f"{location}: gradients are missing or non-finite")
                    log.debug("Finite gradients on %d parameter tensors", len(grads))

            # Step that changes the weights of the model
            if task_is_train:
                experiment.optimizer.step()

            # Calculate the other metrics
            with torch.no_grad():
                for name, metric in experiment.metrics.items():
                    values[name] = validate_batch_mean(metric(predicted.detach(), target), name, location)
            for name, value in values.items():
                totals[name] += value * len(target)

            # Update the count of samples processed
            count += len(target)


    if not count:
        raise ValueError(f"The {task_name} loader yielded no samples")
    return {name: total / count for name, total in totals.items()}

def train(experiment, settings, device, output_dir, model_dir, checkpoint, debug, log):
    history, stale = [], 0

    if checkpoint is not None:
        experiment.model.load_state_dict(checkpoint["model"])
        experiment.optimizer.load_state_dict(deepcopy(checkpoint["optimizer"]))
        if experiment.scheduler is not None:
            experiment.scheduler.load_state_dict(checkpoint["scheduler"])
        restore_random_state(checkpoint["rng"], experiment, device)
        history, stale = list(checkpoint["history"]), checkpoint["stale_epochs"]
        log.info("Restored epoch %d; total epoch limit %d", checkpoint["epoch"], settings.epochs)

        # Do a simple validation to verify correctness of the restored model. Not sure if this works, but it is a good sanity check.
        arg_min = min(range(len(history)), key=lambda i: history[i]["validation_loss"])
        if stale != len(history) - 1 - arg_min:
            raise ValueError(f"Stale counter {stale} does not match the arg_min of validation_loss {arg_min}")
    best_loss = min([h["validation_loss"] for h in history]) if history else math.inf

    for epoch in range(len(history) + 1, settings.epochs + 1):

        # Early exit
        if settings.patience is not None and stale >= settings.patience:
            log.info("Early stopping after %d epochs without validation improvement", stale)
            break

        start = perf_counter() # Timer

        # Training + Validation epoch step
        training_values = epoch_pass(experiment, "train", device, epoch, debug, log, detect_training_anomalies=settings.detect_training_anomalies)
        validation_values = epoch_pass(experiment, "validation", device, epoch, debug, log, detect_training_anomalies=settings.detect_training_anomalies)
        
        row = {"epoch": epoch, "learning_rate": experiment.optimizer.param_groups[0]["lr"]}
        row.update({f"train_{name}": value for name, value in training_values.items()})
        row.update({f"validation_{name}": value for name, value in validation_values.items()})
        row["seconds"] = perf_counter() - start # End time
        history.append(row)

        if experiment.scheduler is not None:
            experiment.scheduler.step()

        # Early stopping and checkpointing
        improved = row["validation_loss"] < best_loss
        stale = 0 if improved else stale + 1
        state = {"epoch": epoch, "model": experiment.model.state_dict(), "optimizer": experiment.optimizer.state_dict(), "scheduler": experiment.scheduler.state_dict() if experiment.scheduler is not None else None, "history": history, "stale_epochs": stale, "rng": random_state(experiment, device)}

        # Save the current and possible best model checkpoints
        save_checkpoint(model_dir, f"epoch_{epoch:08d}", state)
        if improved:
            best_loss = row["validation_loss"]
            save_checkpoint(model_dir, "best", state)

        # Logging
        write_history(output_dir, history)
        log.info("Epoch %d/%d %s", epoch, settings.epochs, " ".join(f"{k}={v:.6g}" for k, v in row.items() if k != "epoch"))

    write_history(output_dir, history)
    plot_history(output_dir, history) #! Should it stay?

def evaluate(experiment, settings, device, output_dir, model_dir, checkpoint, debug, log):
    experiment.model.load_state_dict(checkpoint["model"])
    restore_random_state(checkpoint["rng"], experiment, device)
    epoch = checkpoint["epoch"]
    values = epoch_pass(experiment, "test", device, epoch, debug, log, detect_training_anomalies=False)
    result = {"checkpoint": checkpoint["name"], "epoch": epoch, "metrics": values}
    write_json(output_dir / f"test_{checkpoint['name']}_epoch_{epoch:04d}.json", result)
    log.info("Test %s, epoch %d: %s", checkpoint["name"], epoch, values)





def run(experiment_name, action="train", model_version_name=None, debug=False):
    # Possible actions:
    # Train - model_version is None
    # Train - model_version is not None
    # Test - model_version is not None

    # Input validation
    if action not in {"train", "test"}:
        raise ValueError("ACTION must be train or test")

    if action == "test" and model_version_name is None:
        raise ValueError("Test action requires a model version")

    config_dir = resolve_path(ROOT, "configs", experiment_name, strict=True)    # Get the experiment configuration directory
    output_dir = resolve_path(ROOT, "output", experiment_name, strict=False)    # Get the expected to be output directory for the experiment
    model_dir = resolve_path(output_dir, "model", strict=False)                 # Folder where all the model checkpoints are stored

    # If a model version is specified, we need to load the checkpoint. If not, we are starting a new training run.
    if model_version_name is None:
        # Means that this is starting from 0.
        # Meaning, we need to create the output directory for the run.
        output_dir.mkdir(parents=True, exist_ok=False)
        model_dir.mkdir(parents=True, exist_ok=False)
        model_path = None
        checkpoint = None
    else:
        # Verify that the model exists.
        if not output_dir.is_dir():
            raise FileNotFoundError(f"Output directory for experiment {experiment_name} does not exist.")
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Model directory for experiment {experiment_name} does not exist.")
        model_path = resolve_path(model_dir, get_model_name(model_dir, model_version_name), strict=True)
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)

    # Cancel a run if another process is already running in the same directory.
    # This prevents multiple processes from writing to the same output files in case of a mistake.
    lock = FileLock(output_dir / ".run.lock", timeout=0) if output_dir else nullcontext()

    with lock, run_logger(output_dir) as log:
        log.info("%s %s | %s", action, experiment_name, output_dir)

        experiment, settings, device = build(config_dir)

        log.info("Device %s | samples %s | trainable parameters %d", device, {key: len(getattr(experiment, key).dataset) for key in ("train", "validation", "test")}, sum(p.numel() for p in experiment.model.parameters() if p.requires_grad))

        if action == "train":
            train(experiment, settings, device, output_dir, model_dir, checkpoint, debug, log)
        elif action == "test":
            evaluate(experiment, settings, device, output_dir, model_dir, checkpoint, debug, log)





