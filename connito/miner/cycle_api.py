"""
cycle_api.py — fetch current phase and blocks-until-next-phase from the
cycle owner API and persist the combined result to cycle.json in the same
directory as this script.

Usage:
    python connito/miner/cycle_api.py
    python connito/miner/cycle_api.py --interval 30
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from connito.shared.app_logging import configure_logging, structlog
from connito.shared.config import MinerConfig
from connito.shared.cycle import get_blocks_until_next_phase_from_api, get_phase_from_api

configure_logging()
logger = structlog.get_logger(__name__)

OUTPUT_PATH = Path(__file__).parent / "cycle.json"


def fetch_and_save(config: MinerConfig) -> dict:
    """Call both API endpoints, merge results, write cycle.json, return dict."""
    logger.info("fetching phase and blocks until next phase")
    phase = get_phase_from_api(config)
    blocks_until = get_blocks_until_next_phase_from_api(config)

    if phase is None:
        logger.warning("get_phase_from_api returned None — API may be unavailable")
    if blocks_until is None:
        logger.warning("get_blocks_until_next_phase_from_api returned None — API may be unavailable")

    payload: dict = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "phase": phase.model_dump() if phase is not None else None,
        "blocks_until_next_phase": blocks_until,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    logger.info(
        "cycle.json written",
        path=str(OUTPUT_PATH),
        phase=phase.phase_name if phase else None,
        blocks_remaining=phase.blocks_remaining_in_phase if phase else None,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch cycle phase info and save to cycle.json")
    parser.add_argument(
        "--interval",
        type=int,
        default=10,
        help="Seconds between each fetch (default: 10)",
    )
    args = parser.parse_args()

    config = MinerConfig()

    logger.info("cycle_api starting", interval=args.interval, output=str(OUTPUT_PATH))
    while True:
        try:
            fetch_and_save(config)
        except KeyboardInterrupt:
            logger.info("cycle_api stopped by user.")
            break
        except Exception as e:
            logger.error("cycle_api fetch error", error=str(e), exc_info=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
