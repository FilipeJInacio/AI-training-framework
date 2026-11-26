from src.trainer import run

# EXPERIMENT: Name of the folder in configs/ that contains the experiment configuration.
# ACTION: train (resume by giving MODEL_VERSION), test (requires a MODEL_VERSION).
# MODEL_VERSION: None, "<number>", "last" or "best".
# DEBUG: If True, debugging information will be printed.

EXPERIMENT = "sim_collision"
ACTION = "train"
MODEL_VERSION = None
DEBUG = True

if __name__ == "__main__":
    run(EXPERIMENT, ACTION, MODEL_VERSION, DEBUG)