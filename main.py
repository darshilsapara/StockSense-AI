import argparse

from src.data.preprocessing import clean_stock_data
from src.train import train_all_models


def main():
    parser = argparse.ArgumentParser(description="StockSense AI pipeline")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clean the raw CSV before feature engineering and training."
    )
    args = parser.parse_args()

    print("Starting StockSense AI")

    if args.clean:
        clean_stock_data()

    train_all_models()


if __name__ == "__main__":
    main()
