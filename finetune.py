from core.args import parse_args
from core.trainer import Trainer


if __name__ == "__main__":
    Trainer(parse_args()).fit()
