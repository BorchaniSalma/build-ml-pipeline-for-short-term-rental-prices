"""
This module perform basic cleaning

Date: 09/15/2023
Author: Salma Borchani

"""

import argparse
import logging
import wandb
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)-15s %(message)s"
)

logger = logging.getLogger()


def clean_data(data, min_price, max_price):
    """
    Keep the rows with a price in [min_price, max_price] and a location
    inside the NYC bounding box, and parse last_review as a date.

    Args:
        data (pd.DataFrame): raw listings.
        min_price (float): minimum accepted price.
        max_price (float): maximum accepted price.

    Returns:
        pd.DataFrame: the cleaned listings (the input is not modified).
    """
    idx = data["price"].between(min_price, max_price) & data['longitude'].between(
        -74.25, -73.50) & data['latitude'].between(40.5, 41.2)

    new_data = data[idx].copy()
    new_data["last_review"] = pd.to_datetime(new_data["last_review"])
    return new_data


def go(args):
    """
    Perform basic data cleaning on the input dataset.

    Args:
        args (argparse.Namespace): Command-line arguments.

    Returns:
        None
    """
  

    logger.info("Initializing a run")
    # Initializing the run
    run = wandb.init(job_type="clean_data")
    run.config.update(args)

    logger.info(f"Using artifact {args.input_artifact}")
    # fetching artifact path
    artifact_path = run.use_artifact(args.input_artifact).file()

    logger.info("Reading the file using pd.read_csv() method")
    # reading the data
    data = pd.read_csv(artifact_path)

    logger.info(
        f"Keeping prices between {args.min_price} and {args.max_price} "
        "and locations inside NYC")
    new_data = clean_data(data, args.min_price, args.max_price)

    logger.info(
        f"previously data shape was {data.shape} and after filter it become {new_data.shape}")
    # saving the csv file
    new_data.to_csv("clean_sample.csv", index=False)

    logger.info(f"Creating artifact name {args.output_artifact}")
    # Creating artifact
    artifact = wandb.Artifact(
        args.output_artifact,
        args.artifact_type,
        args.artifact_description
    )

    logger.info("Adding clean_sample.csv to the artifact")
    # adding our saved file
    artifact.add_file("clean_sample.csv")

    # uploading the artifact
    run.log_artifact(artifact)
    logger.info("Artifact uploaded")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Cleaning dataset python file"
    )

    parser.add_argument(
        "--input_artifact",
        type=str,
        help="our input artifact",
        required=True
    )

    parser.add_argument(
        "--output_artifact",
        type=str,
        help="name of the output artifact",
        required=True
    )

    parser.add_argument(
        "--artifact_type",
        type=str,
        help="type of the artifact",
        required=True
    )

    parser.add_argument(
        "--artifact_description",
        type=str,
        help="description of the artifact",
        required=True
    )

    parser.add_argument(
        "--min_price",
        type=int,
        help="minimum price",
        required=True
    )

    parser.add_argument(
        "--max_price",
        type=int,
        help="maximum price",
        required=True
    )

    args = parser.parse_args()
    go(args)
