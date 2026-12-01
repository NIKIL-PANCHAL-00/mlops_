from pathlib import Path
from mlops_phase1.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    raw_file = Path("data/raw/housing.csv")
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    content = raw_file.read_text(encoding="utf-8")
    (out_dir / "train.csv").write_text(content, encoding="utf-8")
    logger.info("Data prepared and saved to data/processed/train.csv")


if __name__ == "__main__":
    main()
