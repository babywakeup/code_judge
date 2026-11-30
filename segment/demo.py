"""Training entry point: ``python -m segment.demo`` (or add ``--smoke``)."""

from .training.config import parse_args
from .training.runner import train


def main(argv=None):
    model_args, data_args, training_args = parse_args(argv)
    if model_args.smoke:
        from .tools.smoke import run_smoke

        return run_smoke(model_args, data_args, training_args)
    return train(model_args, data_args, training_args)


if __name__ == "__main__":
    main()
