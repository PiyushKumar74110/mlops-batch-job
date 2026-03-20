import argparse
import time
import yaml
import pandas as pd
import numpy as np
import os
import sys
import json
import logging
import random


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def setup_logger(level: str, log_file: str):
    logger = logging.getLogger("mlops_batch")
    logger.setLevel(getattr(logging, level))

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    fh = logging.FileHandler(log_file)
    fh.setFormatter(formatter)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)

    logger.handlers = []
    logger.addHandler(fh)
    logger.addHandler(sh)

    return logger


def save_metrics(metrics: dict, output_path: str):
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)



REQUIRED_CONFIG_FIELDS = {"seed", "window", "version"}


def load_config(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")

    try:
        with open(path, "r") as f:
            config = yaml.safe_load(f)
    except Exception as e:
        raise ValueError(f"Invalid YAML format: {e}")

    if not isinstance(config, dict):
        raise ValueError("Config must be a valid YAML mapping")

    missing = REQUIRED_CONFIG_FIELDS - set(config.keys())
    if missing:
        raise ValueError(f"Missing config fields: {missing}")

    return config


def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Invalid CSV format: {e}")

    if df is None or df.empty:
        raise ValueError("Input CSV is empty")

    if "close" not in df.columns:
        raise ValueError("Missing required column: close")

    return df


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-file", required=True)

    return parser.parse_args()


def main():
    args = parse_args()

    start_time = time.time()
    version = "unknown"
    seed = None
    logger = None

    try:
        
        config = load_config(args.config)
        version = config["version"]
        seed = config["seed"]

        
        logger = setup_logger(config.get("log_level", "INFO"), args.log_file)
        logger.info(f"Job started at {time.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(
            f"Config loaded and validated: seed={seed}, window={config['window']}, version={version}"
        )

        
        set_seed(seed)
        np.random.seed(seed)

        
        df = load_data(args.input)
        logger.info(f"Rows loaded: {len(df)}")

        
        window = config["window"]
        logger.info("Processing step: rolling mean computation")
        df["rolling_mean"] = df["close"].rolling(window=window).mean()

        
        logger.info("Processing step: signal generation")
        df["signal"] = (df["close"] > df["rolling_mean"]).astype(int)

        
        valid_df = df.dropna(subset=["rolling_mean"])

        
        rows_processed = len(df)
        signal_rate = float(valid_df["signal"].mean()) if len(valid_df) > 0 else 0.0
        latency_ms = int((time.time() - start_time) * 1000)

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success"
        }

        save_metrics(metrics, args.output)

        logger.info(f"Metrics summary: {metrics}")
        logger.info(f"Job completed successfully in {latency_ms} ms")

        print(metrics)  

    except Exception as e:
        latency_ms = int((time.time() - start_time) * 1000)

        error_metrics = {
            "version": version if version != "unknown" else "v1",
            "status": "error",
            "error_message": str(e)
        }

        try:
            save_metrics(error_metrics, args.output)
        except Exception:
            pass

        if logger:
            logger.error(f"Job failed with error: {e}")

        print(error_metrics)
        sys.exit(1)


if __name__ == "__main__":
    main()