from mlops_phase1.config import load_config
from mlops_phase1.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    cfg = load_config()
    logger.info("Config loaded successfully. ")
    logger.info(
        "Training %s (max_depth=%s, lr=%s) on %s",
        cfg["model"]["name"],
        cfg["model"]["max_depth"],
        cfg["model"]["learning_rate"],
        cfg["data"]["raw_path"],
    )


if __name__ == "__main__":
    main()
