from dataclasses import dataclass, field
from enum import Enum, auto
import os
from pathlib import Path
from queue import Queue
from threading import Lock, Thread

import time

from dotenv import load_dotenv

load_dotenv(dotenv_path="miner4.env")

import bittensor
from huggingface_hub import HfApi

from connito.shared.app_logging import configure_logging, structlog
from connito.shared.chain import (
    CHAIN_COMMIT_MAX_HF_REPO_ID_CHARS,
    MinerChainCommit,
    SignedModelHashChainCommit,
    commit_status,  
)
from connito.shared.checkpoints import (
    ModelCheckpoint,
    select_best_checkpoint,
)
from connito.shared.expert_manager import ExpertManager
from connito.shared.config import MinerConfig, parse_args
from connito.shared.chain import setup_chain_worker
from connito.shared.cycle import PhaseResponse, check_phase_expired, wait_till
from connito.shared.hf_distribute import (
    download_checkpoint_from_hf,
    get_hf_upload_readiness,
    resolve_hf_repo_ids,
    resolve_hf_token,
    upload_checkpoint_to_hf,
)
from connito.shared.model import fetch_model_from_chain_validator
from connito.shared.telemetry import inc_error
from connito.sn_owner.cycle import PhaseNames

# Short SHA prefix written to the chain. Matches the validator convention so
# HF short-SHA resolution behaves the same on both sides.
HF_CHAIN_REVISION_LENGTH = 7

configure_logging()
logger = structlog.get_logger(__name__)


def _classify_upload_error(exc: BaseException) -> str:
    """Map an upload exception to a small set of `inc_error` kind labels.

    Keeps cardinality bounded; refine the buckets here as we learn what
    actually surfaces in production logs. Returns one of:
      - "timeout" — TimeoutError or any exception whose name/message mentions a timeout
      - "rpc" — HF / requests / urllib HTTP transport failures
      - "unknown" — anything else (config, filesystem, programmer error)
    """
    if isinstance(exc, TimeoutError):
        return "timeout"
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "timeout" in name or "timed out" in msg or "timeout" in msg:
        return "timeout"
    if any(k in name for k in ("http", "connection", "request", "hub", "hf")):
        return "rpc"
    if any(k in msg for k in ("connection", "network", "503", "502", "504", "reset", "unreachable", "dns")):
        return "rpc"
    return "unknown"


# --- Job definitions ---


class JobType(Enum):
    DOWNLOAD = auto()
    COMMIT = auto()


@dataclass
class Job:
    job_type: JobType
    payload: dict | None = None
    phase_response: PhaseResponse | None = None


@dataclass
class SharedState:
    current_model_version: int | None = None
    current_model_hash: str | None = None
    latest_checkpoint_path: str | None = None
    lock: Lock = field(default_factory=Lock, repr=False)


class FileNotReadyError(RuntimeError):
    pass


# --- Scheduler service ---
def scheduler_service(
    config,
    download_queue: Queue,
    commit_queue: Queue,
    poll_fallback_block: int = 3,
):
    """
    Periodically checks whether to start download/commit phases and enqueues jobs.
    """
    while True:
        # --------- DOWNLOAD SCHEDULING ---------
        # phase_response = wait_till(config, phase_name=PhaseNames.distribute, poll_fallback_block=poll_fallback_block)
        # download_queue.put(Job(job_type=JobType.DOWNLOAD, phase_response=phase_response))

        # --------- COMISSION SCHEDULING ---------
        phase_response = wait_till(
            config, phase_name=PhaseNames.miner_commit_1, poll_fallback_block=poll_fallback_block
        )
        commit_queue.put(
            Job(
                job_type=JobType.COMMIT,
                phase_response=phase_response,
            )
        )

        time.sleep(12*50) # 12 seconds * 50 blocks = 600 seconds = 10 minutes


# --- Workers ---
def download_worker(
    config,
    wallet,
    expert_manager,
    download_queue: Queue,
    current_model_meta,
    current_model_hash,
    shared_state: SharedState,
    subtensor=None,
):
    """
    Consumes DOWNLOAD jobs and runs the download phase logic.
    """
    if subtensor is None:
        subtensor = bittensor.Subtensor(config.chain.network)
    while True:
        job = download_queue.get()
        logger.info("Entering download_worker")
        
        if job is None:  # poison pill — clean shutdown
            download_queue.task_done()
            logger.info(f"<{PhaseNames.distribute}> shutdown signal received.")
            return
        try:
            # Read current version/hash snapshot
            current_model_meta = select_best_checkpoint(
                primary_dir=config.ckpt.validator_checkpoint_path,
                secondary_dir=config.ckpt.checkpoint_path,
                resume=config.ckpt.resume_from_ckpt,
            )

            if current_model_meta is not None:
                current_model_meta.model_hash = current_model_hash

            chain_checkpoint = fetch_model_from_chain_validator(
                current_model_meta,
                config,
                subtensor,
                wallet,
                expert_group_ids=[config.task.exp.group_id],
                expert_group_assignment = expert_manager.expert_group_assignment
            )

            if (
                chain_checkpoint is None
                or chain_checkpoint.global_ver is None
                or chain_checkpoint.model_hash is None
            ):
                raise FileNotReadyError(f"No required download job: {chain_checkpoint}")

            logger.info(f"<{PhaseNames.distribute}> downloaded model metadata from chain: {chain_checkpoint}.")

            # Update shared state with new version/hash
            current_model_meta = select_best_checkpoint(
                primary_dir=config.ckpt.validator_checkpoint_path,
                secondary_dir=config.ckpt.checkpoint_path,
                resume=config.ckpt.resume_from_ckpt,
            )

            with shared_state.lock:
                shared_state.current_model_version = current_model_meta.global_ver
                shared_state.current_model_hash = current_model_meta.model_hash

        except FileNotReadyError as e:
            logger.info(f"<{PhaseNames.distribute}>: {e}")

        except Exception as e:
            logger.error(f"<{PhaseNames.distribute}> Error while handling job", error=str(e), exc_info=True)

        finally:
            if job.phase_response is not None:
                check_phase_expired(subtensor, job.phase_response)
            download_queue.task_done()
            logger.info(f"<{PhaseNames.distribute}> task completed.")


def _prepare_checkpoint_for_commit(
    config,
    wallet,
    shared_state: SharedState,
) -> ModelCheckpoint:
    """Pick the latest local checkpoint, sign it, and publish the path to
    shared state.
    """
    latest_checkpoint = select_best_checkpoint(
        primary_dir=config.ckpt.checkpoint_path, resume=config.ckpt.resume_from_ckpt
    )
    if latest_checkpoint is None or latest_checkpoint.path is None:
        raise FileNotReadyError("Not checkpoint found, skip commit.")

    latest_checkpoint.expert_group = config.task.exp.group_id
    latest_checkpoint.sign_hash(wallet=wallet)

    with shared_state.lock:
        shared_state.latest_checkpoint_path = latest_checkpoint.path

    return latest_checkpoint


def _commit_signed_model_hash(
    config,
    wallet,
    subtensor,
    latest_checkpoint: ModelCheckpoint,
) -> None:
    logger.info(
        f"<{PhaseNames.miner_commit_1}> committing",
        model_version=latest_checkpoint.global_ver,
        hash=latest_checkpoint.model_hash,
        path=latest_checkpoint.path,
    )
    commit_status(
        config,
        wallet,
        subtensor,
        SignedModelHashChainCommit(
            signed_model_hash=latest_checkpoint.signed_model_hash,
        ),
    )


def _upload_checkpoint_to_hf_safe(
    config,
    latest_checkpoint: ModelCheckpoint,
) -> tuple[str | None, str | None]:
    """Resolve the miner's HF repo and upload the checkpoint directory.

    Returns ``(chain_repo_id, revision)`` — both ``None`` if the HF transport
    isn't configured or the upload fails. HF is the only submission path:
    a failure here means the miner will be missing for this round.
    """
    try:
        hf_upload_repo_id, hf_chain_repo_id = resolve_hf_repo_ids(
            config.hf,
            max_chain_repo_chars=CHAIN_COMMIT_MAX_HF_REPO_ID_CHARS,
        )
    except Exception as e:
        inc_error("checkpoint_upload", _classify_upload_error(e))
        logger.error(
            f"<{PhaseNames.miner_commit_1}> HF repo id resolution failed; miner will be missing for this round",
            error=str(e),
            exc_info=True,
        )
        return None, None

    hf_ready, hf_reason = get_hf_upload_readiness(
        repo_id=hf_upload_repo_id,
        token_env_var=config.hf.token_env_var,
    )
    if not (hf_ready and latest_checkpoint.path is not None):
        logger.error(
            f"<{PhaseNames.miner_commit_1}> HF upload unavailable; miner will be missing for this round",
            reason=hf_reason,
            upload_checkpoint_repo=hf_upload_repo_id,
            has_ckpt_path=latest_checkpoint.path is not None,
        )
        return None, None

    try:
        hf_revision = upload_checkpoint_to_hf(
            ckpt_dir=latest_checkpoint.path,
            repo_id=hf_upload_repo_id,
            token_env_var=config.hf.token_env_var,
            commit_message=(
                f"miner submission global_ver={latest_checkpoint.global_ver} "
                f"expert_group={config.task.exp.group_id}"
            ),
            # Validators only fetch model_expgroup_{group_id}.pt from miner
            # submissions, so skip model_shared.pt to keep uploads small.
            allow_patterns=[f"model_expgroup_{config.task.exp.group_id}.pt"],
        )
    except Exception as e:
        inc_error("checkpoint_upload", _classify_upload_error(e))
        logger.error(
            f"<{PhaseNames.miner_commit_1}> HF upload failed; miner will be missing for this round",
            upload_checkpoint_repo=hf_upload_repo_id,
            error=str(e),
            exc_info=True,
        )
        return None, None

    return hf_chain_repo_id, hf_revision


def _commit_model_hash(
    config,
    wallet,
    subtensor,
    latest_checkpoint: ModelCheckpoint,
    hf_chain_repo_id: str | None,
    hf_revision: str | None,
) -> None:
    """Emit the miner_commit_2 payload. Omits block and inner_opt so the
    serialized JSON stays within the 128-byte chain budget shared with the
    validator commit.
    """
    short_revision = hf_revision[:HF_CHAIN_REVISION_LENGTH] if hf_revision else None
    logger.info(
        f"<{PhaseNames.miner_commit_2}> committing",
        model_version=latest_checkpoint.global_ver,
        hash=latest_checkpoint.model_hash,
        path=latest_checkpoint.path,
        hf_repo_id=hf_chain_repo_id if hf_revision else None,
        hf_revision=short_revision,
    )
    commit_status(
        config,
        wallet,
        subtensor,
        MinerChainCommit(
            expert_group=config.task.exp.group_id,
            model_hash=latest_checkpoint.model_hash,
            global_ver=latest_checkpoint.global_ver,
            hf_repo_id=hf_chain_repo_id if hf_revision else None,
            hf_revision=short_revision,
        ),
    )


_HF_POLL_INTERVAL_SECONDS = 12


def _poll_and_download_hf(
    config,
    wallet,
    shared_state: SharedState,
    download_repo_id: str,
    last_seen_commit: str | None,
    should_download_new_commit: bool = True,
    poll_interval: int = _HF_POLL_INTERVAL_SECONDS,
) -> tuple[ModelCheckpoint, str]:
    """Block until a new commit appears on download_repo_id, then download
    model_expgroup_{group_id}.pt into a versioned subdirectory of
    config.ckpt.checkpoint_path, compute + sign its hash, and return
    (checkpoint, new_commit_id).

    The destination directory is derived as:
        <checkpoint_path>/globalver_{current_model_version}_inneropt_0

    Polls every poll_interval seconds until a commit SHA different from
    last_seen_commit is found.
    """

    resolved_token = resolve_hf_token(token_env_var=config.hf.token_env_var)
    api = HfApi(token=resolved_token)

    commit_id_1st: str | None = None
    commit_id_2nd: str | None = None
    download_commit_id: str | None = None
    attempt = 0
    while True:
        attempt += 1
        logger.info(
            f"<{PhaseNames.miner_commit_1}> polling HF repo for new commit",
            repo=download_repo_id,
            last_seen=last_seen_commit[:7] if last_seen_commit else None,
            attempt=attempt,
        )
        try:
            commits = list(api.list_repo_commits(repo_id=download_repo_id))
            commit_id_1st = commits[0].commit_id if commits else None
            commit_id_2nd = commits[1].commit_id if len(commits) > 1 else None
            download_commit_id = commit_id_1st
        except Exception as e:
            logger.warning(
                f"<{PhaseNames.miner_commit_1}> failed to list HF commits, retrying",
                repo=download_repo_id,
                error=str(e),
                retry_in=poll_interval,
            )
            time.sleep(poll_interval)
            continue

        if commit_id_1st and commit_id_1st != last_seen_commit:
            last_seen_commit = commit_id_1st
            if not should_download_new_commit:
                download_commit_id = commit_id_2nd

            _NEW_COMMIT_SETTLE_SECONDS = 12
            logger.info(
                f"<{PhaseNames.miner_commit_1}> new commit detected, waiting for upload to settle 12 seconds",
                repo=download_repo_id,
                commit=commit_id_1st[:7],
                settle_seconds=_NEW_COMMIT_SETTLE_SECONDS,
            )

            time.sleep(_NEW_COMMIT_SETTLE_SECONDS)

            logger.info(
                f"<{PhaseNames.miner_commit_1}> new commit detected, downloading",
                repo=download_repo_id,
                commit=commit_id_1st[:7],
            )
            break
        elif attempt >= 8:
            last_seen_commit = commit_id_1st
            if not should_download_new_commit:
                download_commit_id = commit_id_2nd
            logger.info(f"<{PhaseNames.miner_commit_1}> no new commit yet, but too many attempts {attempt}, downloading with current version")
            break

        logger.info(
            f"<{PhaseNames.miner_commit_1}> no new commit yet, waiting",
            repo=download_repo_id,
            current=last_seen_commit[:7] if last_seen_commit else None,
            retry_in=poll_interval,
        )
        time.sleep(poll_interval)

    with shared_state.lock:
        current_ver = shared_state.current_model_version or 0

    dest_dir = Path(config.ckpt.checkpoint_path) / f"globalver_{current_ver}_inneropt_0"
    dest_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        f"<{PhaseNames.miner_commit_1}> resolved dest_dir",
        dest_dir=str(dest_dir),
        global_ver=current_ver,
    )

    filename = f"model_expgroup_{config.task.exp.group_id}.pt"
    download_checkpoint_from_hf(
        repo_id=download_repo_id,
        revision=download_commit_id,
        filenames=[filename],
        dest_dir=dest_dir,
        token_env_var=config.hf.token_env_var,
    )

    latest_checkpoint = ModelCheckpoint(
        path=dest_dir,
        expert_group=config.task.exp.group_id,
        global_ver=current_ver,
        place="local",
        role="miner",
    )
    latest_checkpoint.hash_model()

    logger.info(
        f"<{PhaseNames.miner_commit_1}> computed hash from downloaded file",
        repo=download_repo_id,
        commit=download_commit_id[:7],
        model_hash=latest_checkpoint.model_hash,
    )

    latest_checkpoint.sign_hash(wallet=wallet)

    with shared_state.lock:
        shared_state.latest_checkpoint_path = latest_checkpoint.path

    return latest_checkpoint, last_seen_commit


def commit_worker(
    config,
    commit_queue: Queue,
    wallet,
    shared_state: SharedState,
    subtensor=None,
    download_repo_id: str | None = None,
    should_download_new_commit: bool = True,
):
    """Consume COMMIT jobs. For each cycle: sign+publish the checkpoint hash
    (miner_commit_1), upload to HF, then commit the hash+HF coords
    (miner_commit_2). Each step lives in its own helper for readability.

    If download_repo_id is provided, the commit hash is derived from the
    latest commit on that HF repo rather than from a locally trained
    checkpoint. The destination directory is auto-derived as
    globalver_{current_model_version}_inneropt_0 inside checkpoint_path.
    """
    if subtensor is None:
        subtensor = bittensor.Subtensor(config.chain.network)

    _last_seen_commit: str | None = None
    if download_repo_id is not None:
        try:
            _resolved_token = resolve_hf_token(token_env_var=config.hf.token_env_var)
            _api = HfApi(token=_resolved_token)
            _commits = list(_api.list_repo_commits(repo_id=download_repo_id))
            _last_seen_commit = _commits[0].commit_id if _commits else None
            logger.info(
                "commit_worker: initialised last_seen_commit from HF",
                repo=download_repo_id,
                commit=_last_seen_commit[:7] if _last_seen_commit else None,
            )
        except Exception as e:
            logger.warning(
                "commit_worker: failed to fetch initial commit from HF, starting from None",
                repo=download_repo_id,
                error=str(e),
            )

    while True:
        job = commit_queue.get()
        logger.info("Entering commit_worker")

        if job is None:  # poison pill — clean shutdown
            commit_queue.task_done()
            logger.info(f"<{PhaseNames.miner_commit_1}> shutdown signal received.")
            return
        try:
            start_time = time.time()

            if download_repo_id is not None:
                latest_checkpoint, _last_seen_commit = _poll_and_download_hf(
                    config=config,
                    wallet=wallet,
                    shared_state=shared_state,
                    download_repo_id=download_repo_id,
                    should_download_new_commit=should_download_new_commit,
                    last_seen_commit=_last_seen_commit,
                )
            else:
                latest_checkpoint = _prepare_checkpoint_for_commit(config, wallet, shared_state)
            logger.info(latest_checkpoint=latest_checkpoint)
            middle_time_1 = time.time()
            logger.info(f"poll and download time taken: {middle_time_1 - start_time} seconds")

            _commit_signed_model_hash(config, wallet, subtensor, latest_checkpoint)
            check_phase_expired(subtensor, job.phase_response)
            middle_time_2 = time.time()
            logger.info(f"commit signed model hash time taken: {middle_time_2 - middle_time_1} seconds")

            # HF upload runs between the two commits so the revision is known by the time we write miner_commit_2. Failure returns (None, None) and the chain commit goes out without r/rv — the miner is then missing for this round and gets the zero-score penalty.
            hf_chain_repo_id, hf_revision = _upload_checkpoint_to_hf_safe(config, latest_checkpoint)
            logger.info(hf_chain_repo_id=hf_chain_repo_id, hf_revision=hf_revision)

            middle_time_3 = time.time()
            logger.info(f"upload checkpoint to hf time taken: {middle_time_3 - middle_time_2} seconds")

            phase_response = wait_till(config, PhaseNames.miner_commit_2)

            middle_time_4 = time.time()

            _commit_model_hash(
                config, wallet, subtensor, latest_checkpoint,
                hf_chain_repo_id, hf_revision,
            )
            check_phase_expired(subtensor, phase_response)
            end_time = time.time()
            logger.info(f"commit model hash time taken: {end_time - middle_time_4} seconds")
            logger.info(f"total time taken: {end_time - start_time} seconds")

        except FileNotReadyError as e:
            logger.warning(f"<{PhaseNames.miner_commit_1}> File not ready error: {e}")

        except Exception as e:
            logger.error(f"<{PhaseNames.miner_commit_1}> Error while handling job", error=str(e), exc_info=True)

        finally:
            commit_queue.task_done()


# --- Wiring it all together ---
def run_system(
    config,
    wallet,
    expert_manager,
    current_model_version: int = 0,
    current_model_hash: str = "xxx",
    subtensor=None,
    download_repo_id: str | None = None,
    should_download_new_commit: bool = True,
):
    if subtensor is None:
        subtensor = bittensor.Subtensor(config.chain.network)

    download_queue = Queue()
    commit_queue = Queue()
    shared_state = SharedState(current_model_version, current_model_hash)

    # Non-daemon threads so they can be joined cleanly on shutdown.
    download_thread = Thread(
        target=download_worker,
        args=(config, wallet, expert_manager, download_queue, current_model_version, current_model_hash, shared_state, subtensor),
        daemon=False,
    )
    commit_thread = Thread(
        target=commit_worker,
        kwargs=dict(
            config=config,
            commit_queue=commit_queue,
            wallet=wallet,
            shared_state=shared_state,
            subtensor=subtensor,
            download_repo_id=download_repo_id,
            should_download_new_commit=should_download_new_commit,
        ),
        daemon=False,
    )

    download_thread.start()
    commit_thread.start()

    try:
        # Scheduler runs in the foreground; blocks until interrupted or it errors.
        scheduler_service(
            config=config,
            download_queue=download_queue,
            commit_queue=commit_queue,
        )
    finally:
        # Send poison pills so each worker loop exits cleanly.
        download_queue.put(None)
        commit_queue.put(None)

        _JOIN_TIMEOUT_S = 30
        download_thread.join(timeout=_JOIN_TIMEOUT_S)
        commit_thread.join(timeout=_JOIN_TIMEOUT_S)

        logger.info("run_system: all worker threads have exited.")


if __name__ == "__main__":
    args = parse_args()

    if args.debug:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Verbose debug logging enabled!")

    if args.path:
        config = MinerConfig.from_path(args.path, auto_update_config=args.auto_update_config)
    else:
        config = MinerConfig()

    config.write()

    wallet, subtensor, _lite_subtensor = setup_chain_worker(config)

    expert_manager = ExpertManager(config)

    _download_repo_id = os.environ.get("DOWNLOAD_REPO_ID") or None
    _should_download_new_commit = os.environ.get("SHOULD_DOWNLOAD_NEW_COMMIT", "true").strip().lower() not in ("0", "false", "no")

    run_system(
        config,
        wallet,
        expert_manager,
        subtensor=subtensor,
        download_repo_id=_download_repo_id,
        should_download_new_commit=_should_download_new_commit,
    )
