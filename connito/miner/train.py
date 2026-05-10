import datetime
import gc
import math
import os
from dotenv import load_dotenv

load_dotenv()

import time

import bittensor
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.utils import clip_grad_norm_
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import (
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
)

from connito.miner.checkpoint_events import ModelUpdateEventWatcher, model_update_event_path
from connito.miner.train_helper import free_cuda_models, get_status
from connito.shared.app_logging import configure_logging, structlog
from connito.shared.chain import setup_chain_worker
from connito.shared.cycle import (
    PhaseNames,
    clamp_global_ver_to_allowed_range,
    get_allowed_version_range,
    get_phase_from_api,
    next_phase_window_blocks_until,
    wait_till,
)
from connito.shared.checkpoint_helper import (
    load_checkpoint,
    save_checkpoint,
)
from connito.shared.checkpoints import (
    ModelCheckpoint,
    delete_old_checkpoints,
    select_best_checkpoint,
)
from connito.shared.config import MinerConfig, parse_args
from connito.shared.dataloader import get_dataloader
from connito.shared.evaluate import evaluate_model
from connito.shared.expert_manager import ExpertManager
from connito.shared.helper import get_nested_attr, resolve_lr_schedule_steps
from connito.shared.metrics import MetricLogger
from connito.shared.model import freeze_parameters, load_model
from connito.shared.modeling.mycelia import get_base_tokenizer

configure_logging()
logger = structlog.get_logger(__name__)
# Autograd anomaly mode is extremely slow; enable only when debugging NaNs.
torch.autograd.set_detect_anomaly(os.environ.get("CONNITO_DETECT_ANOMALY", "").lower() in ("1", "true", "yes"))


def save_miner_training_checkpoint_bundle(
    config: MinerConfig,
    *,
    rank: int,
    model: torch.nn.Module,
    inner_optimizer: torch.optim.Optimizer,
    scheduler,
    inner_scaler: torch.amp.GradScaler | None,
    train_dataloader: StatefulDataLoader,
    expert_manager: ExpertManager,
    current_model_meta: ModelCheckpoint | None,
    inner_opt_step: int,
    loss_batch_val: float,
    reason: str,
) -> ModelCheckpoint | None:
    """Save miner shards + optimizer state; clamp ``global_ver`` dirname like periodic checkpoints."""
    assert config.ckpt.checkpoint_path is not None
    current_ver = current_model_meta.global_ver if current_model_meta else 0
    min_v, max_v = get_allowed_version_range(config)
    save_ver, ver_clamped = clamp_global_ver_to_allowed_range(current_ver, min_v, max_v)
    if ver_clamped:
        logger.warning(
            "checkpoint save: global_ver clamped into allowed validator window "
            "(checkpoint dirname / chain commit use save_ver)",
            raw_global_ver=current_ver,
            save_global_ver=save_ver,
            min_allowed_version=min_v,
            max_allowed_version=max_v,
            reason=reason,
        )

    ckpt_path = os.path.join(
        config.ckpt.checkpoint_path,
        f"globalver_{save_ver}_inneropt_{inner_opt_step}",
    )
    logger.info("Saving checkpoint", reason=reason, path=ckpt_path, inner_opt_step=inner_opt_step)

    save_checkpoint(
        checkpoint_path=ckpt_path,
        model=model,
        inner_optimizer=inner_optimizer,
        scheduler=scheduler,
        loss=loss_batch_val,
        inner_scaler=inner_scaler,
        data_loader=train_dataloader,
        save_global_state=rank == 0,
        rank=rank,
        save_model_by_expert_group=True,
        expert_manager=expert_manager,
        strict_sharding=get_nested_attr(config, "ckpt.strict_sharding", False),
        active_expert_group_id=config.task.exp.group_id,
    )

    if current_model_meta is not None:
        current_model_meta.global_ver = save_ver

    if config.ckpt.checkpoint_topk is not None:
        ckpt_deleted = delete_old_checkpoints(config.ckpt.checkpoint_path, config.ckpt.checkpoint_topk)
        if ckpt_deleted:
            logger.info(f"Deleted old checkpoints: {ckpt_deleted}")

    return current_model_meta


def _pre_commit_checkpoint_flush_mc1_start_block(
    *,
    cached_phase,
    threshold_blocks: int,
    config: MinerConfig,
) -> int | None:
    """Which MinerCommit1 ``phase_start_block`` we should flush for, if any."""
    if cached_phase is not None and cached_phase.phase_name == PhaseNames.miner_commit_1:
        return int(cached_phase.phase_start_block)

    if cached_phase is not None and threshold_blocks >= 0:
        row = next_phase_window_blocks_until(
            cached_phase.block, PhaseNames.miner_commit_1, config
        )
        if row is not None:
            start_abs, blocks_until = row
            if 0 <= blocks_until <= threshold_blocks:
                return int(start_abs)
    return None


def _is_streaming_timeout_error(error: Exception) -> bool:
    error_msg = str(error).lower()
    timeout_markers = (
        "readtimeout",
        "httpcore.readtimeout",
        "the read operation timed out",
        "caught readtimeout in dataloader worker process",
        "dataloader worker process",
        "hfhubhttperror",
        "server error",
        "503",
        "connectionerror",
    )
    return any(marker in error_msg for marker in timeout_markers)


# this is for local DP only
def init_process(local_rank: int, config: MinerConfig, world_size: int, fn: callable, backend: str = "nccl") -> None:
    """
    Initializes the process for distributed training.

    Args:
        rank (int): The rank of the process.
        world_size (int): The total number of processes.
        fn (callable): The function to run for the process.
        backend (str): The backend to use for distributed training.

    Returns:
        None
    """
    if local_rank == 0:
        print(config)

    if world_size > 1:
        os.environ["MASTER_ADDR"] = config.local_par.ip_address
        os.environ["MASTER_PORT"] = str(config.local_par.port)

        dist.init_process_group(
            backend,
            rank=local_rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=3600),
            device_id=(
                torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
                if local_rank < world_size
                else None
            ),
        )

    fn(local_rank, world_size, config)


def setup_training(
    config,
    rank: int,
    device: torch.device,
    tokenizer: PreTrainedTokenizerBase,
    subtensor: bittensor.Subtensor,
    wallet: bittensor.Wallet,
    current_model_meta: ModelCheckpoint | None = None,
) -> tuple[
    torch.nn.Module,  # model
    torch.optim.Optimizer,  # inner_optimizer
    torch.amp.GradScaler,  # inner_scaler
    torch.optim.lr_scheduler.LRScheduler,  # scheduler
    "ExpertManager",  # em
    StatefulDataLoader,
    ModelCheckpoint | None,  # model checkpoint metadata from loader
]:
    """
    Build model(s), experts layout, optimizers, scheduler, scaler, and optionally resume from a checkpoint.

    Args:
        config: Training/config object with attributes used here (e.g., lr, outer_lr, warmup_steps, etc.).
        rank (int): Process rank.
        device (str | torch.device): Device for the local model (e.g., "cuda:0").

    Returns:
        model (nn.Module): Local (possibly partial) MoE model placed on `device`.
        global_model (nn.Module): Deep-copied global model on CPU, kept in sync with `model`.
        inner_optimizer (Optimizer): Optimizer for `model`.
        outer_optimizer (Optimizer): Optimizer for `global_model`.
        scaler (torch.cuda.amp.GradScaler): GradScaler (enabled iff `config.model.precision == "fp16-mixed"`).
        scheduler (LRScheduler): LR scheduler attached to `inner_optimizer`.
        start_step (int): Step to resume from (0 if starting fresh).
        expert_groups (Sequence[Sequence[int]]): Grouping returned by `create_expert_groups`; typically a list
            (or other sequence) of groups where each group lists the ranks/experts belonging to it.
        group_ids (int): This rank’s group id from `create_expert_groups`.
        expert_manager (ExpertManager): The instantiated ExpertManager for this model/rank.

    Notes:
        - Param group layouts are taken from the *target* optimizers created here.
        - If `resume_from_ckpt` is set and a checkpoint is found, model/opt/scheduler/scaler states are restored
          before syncing `global_model` from `model`.
    """
    logger.info("(0) Setup training")

    # === model & Experts manager ===
    logger.debug("init - model and expert manager")
    expert_manager = ExpertManager(config)
    model, model_checkpoint = load_model(rank, config, expert_manager, subtensor, wallet, partial=True)
    model = model.to(device)
    model = freeze_parameters(
        model=model,
        expert_manager=expert_manager,
        expert_group_id=config.task.exp.group_id,
        upcast_trainable=True,
    )

    non_finite_param_names = []
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not torch.isfinite(param).all():
                non_finite_param_names.append(name)
                if len(non_finite_param_names) >= 10:
                    break
    if non_finite_param_names:
        logger.error(
            "Model contains non-finite parameters after setup",
            sample_param_names=non_finite_param_names,
            count=len(non_finite_param_names),
        )
        raise FloatingPointError("Model contains non-finite parameters after setup")

    # === optimizers ===
    logger.debug("init - optimizer")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    logger.info(f"trainable params: {len(trainable_params)} / total: {sum(1 for _ in model.parameters())}")
    if len(trainable_params) == 0:
        sample_names = [name for name, _ in list(model.named_parameters())[:8]]
        logger.warning(
            "No trainable parameters found; check expert_group_id and get_layer_expert_id() matching.",
            expert_group_id=config.task.exp.group_id,
            sample_param_names=sample_names,
        )
    inner_optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.opt.lr,
        weight_decay=float(config.opt.inner_weight_decay),
        betas=(float(config.opt.inner_adamw_beta1), float(config.opt.inner_adamw_beta2)),
    )

    # === scheduler === (for inner optimizer)
    logger.debug("init - scheduler")
    num_warmup, num_cosine = resolve_lr_schedule_steps(config.sched)
    if bool(getattr(config.sched, "warmup_auto", True)) and int(getattr(config.sched, "warmup_steps", 0)) != 0:
        logger.warning(
            "sched.warmup_steps is ignored while warmup_auto is true; "
            "set warmup_auto: false and warmup_steps (e.g. 0 or 10) for a fixed manual warmup, "
            "or tune warmup_ratio / warmup_steps_floor / warmup_steps_cap instead.",
            warmup_steps=config.sched.warmup_steps,
            resolved_warmup=num_warmup,
        )
    logger.info(
        "LR cosine schedule",
        num_warmup_steps=num_warmup,
        num_training_steps=num_cosine,
        warmup_auto=bool(getattr(config.sched, "warmup_auto", True)),
        cosine_total_steps_cfg=config.sched.cosine_total_steps,
    )
    scheduler = get_cosine_schedule_with_warmup(
        inner_optimizer,
        num_warmup_steps=num_warmup,
        num_training_steps=num_cosine,
    )

    # === scaler ===
    logger.debug("init - inner scaler")
    precision = get_nested_attr(config, "model.precision", "fp16-mixed")
    if precision == "bf16-mixed" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        logger.warning("BF16 not supported on this device; falling back to fp16-mixed")
        precision = "fp16-mixed"
    scaler_enabled = precision == "fp16-mixed" and device.type == "cuda"
    inner_scaler = torch.amp.GradScaler(
        "cuda",
        enabled=scaler_enabled,
    )
    logger.info("inner scaler configured", enabled=scaler_enabled, precision=precision, device=device.type)

    # === dataloader ===
    logger.debug("init - train dataloader")
    train_dataloader = get_dataloader(
        config, rank=rank, world_size=config.task.exp.data.world_size, tokenizer=tokenizer
    )

    # === load miner-local checkpoint (optimizer / scaler / scheduler / dataloader state) ===
    logger.debug("init - load miner checkpoint state")
    if get_nested_attr(config, "ckpt.resume_from_ckpt", False):
        latest_miner_checkpoint = select_best_checkpoint(
            primary_dir=config.ckpt.checkpoint_path,
            resume=config.ckpt.resume_from_ckpt,
        )
        if latest_miner_checkpoint is not None and latest_miner_checkpoint.path is not None:
            _ = load_checkpoint(
                config=config,
                checkpoint_path=latest_miner_checkpoint.path,
                model=model,
                load_model_weights=False,
                inner_optimizer=inner_optimizer,
                scheduler=scheduler,
                inner_scaler=inner_scaler,
                rank=rank,
                device=device,
                data_loader=train_dataloader,
            )

    logger.info("setup_training: success!")
    return (
        model,
        inner_optimizer,
        inner_scaler,
        scheduler,
        expert_manager,
        train_dataloader,
        model_checkpoint,
    )


from connito.shared.telemetry import TelemetryManager, SystemStatePoller
from connito.sn_owner.cycle import PhaseManager


def _maybe_torch_compile_graph_warmup(
    *,
    config: MinerConfig,
    model: torch.nn.Module,
    device: torch.device,
    inner_optimizer: torch.optim.Optimizer,
    inner_scaler: torch.amp.GradScaler,
    amp_enabled: bool,
    autocast_dtype: torch.dtype,
    autocast_device: str,
    precision: str,
    gradient_accumulation_steps: int,
    router_aux_coef: float,
) -> None:
    """Run a few synthetic steps so ``torch.compile`` traces before LR warmup consumes real optimizer steps."""
    if not bool(get_nested_attr(config, "model.torch_compile", False)):
        return
    n = int(get_nested_attr(config, "model.torch_compile_warmup_iters", 3))
    if n <= 0 or device.type != "cuda":
        return

    scaler_enabled = precision == "fp16-mixed" and device.type == "cuda"
    bs = int(config.task.exp.data.per_device_train_batch_size)
    seq = int(config.task.exp.data.sequence_length)
    cfg = getattr(model, "config", None)
    vocab = int(getattr(cfg, "vocab_size", 32000) if cfg is not None else 32000)
    vocab = max(vocab, 1)

    input_ids = torch.randint(0, vocab, (bs, seq), device=device, dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    batch_device = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    logger.info(
        "torch.compile graph warmup (synthetic batch; LR scheduler not stepped)",
        iterations=n,
        per_device_batch_size=bs,
        sequence_length=seq,
    )
    model.train()
    t0 = time.perf_counter()
    for _ in range(n):
        inner_optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(autocast_device, enabled=amp_enabled, dtype=autocast_dtype):
            outputs = model(**batch_device)
        ce_loss = outputs.loss
        aux_raw = getattr(outputs, "aux_loss", None)
        if aux_raw is not None and router_aux_coef != 0.0:
            total_lm_loss = (ce_loss + router_aux_coef * aux_raw) / float(gradient_accumulation_steps)
        else:
            total_lm_loss = ce_loss / float(gradient_accumulation_steps)
        inner_scaler.scale(total_lm_loss).backward()
        del outputs, ce_loss, total_lm_loss

    if scaler_enabled:
        inner_scaler.unscale_(inner_optimizer)
    inner_optimizer.zero_grad(set_to_none=True)
    if scaler_enabled:
        inner_scaler.update()

    torch.cuda.synchronize()
    logger.info("torch.compile graph warmup finished", elapsed_sec=round(time.perf_counter() - t0, 3))

    del batch_device, input_ids, attention_mask, labels


def train_worker(rank: int, world_size: int, config: MinerConfig) -> None:
    """
    The worker function for training in a distributed setting.

    Args:
        rank (int): The rank of the process.
        world_size (int): The total number of processes.
        config (Config): The configuration object for the training.

    Returns:
        None
    """
    # Start the integrated Prometheus telemetry server
    telemetry_port = 8100 + rank
    TelemetryManager().start_server(port=telemetry_port)

    eval_rref = None
    if rank == 0:
        config.write()

    # === set logging ===
    metric_logger = MetricLogger(config, rank)

    # === set up chain worker ===
    # subtensor is the archive connection (needed for historical chain-commit
    # queries during load_model). lite_subtensor is unused here for now — miner
    # call sites can migrate onto it in a follow-up without breaking this one.
    wallet, subtensor, _lite_subtensor = setup_chain_worker(config)

    # Start telemetry sidecar poller
    poller = SystemStatePoller(
        subtensor=subtensor, 
        phase_manager=PhaseManager(config, subtensor),
        interval_sec=12.0
    )
    poller.start()

    # === mis ===
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        if bool(get_nested_attr(config, "model.cuda_allow_tf32", True)):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if bool(get_nested_attr(config, "model.cuda_cudnn_benchmark", False)):
            torch.backends.cudnn.benchmark = True

    tokenizer = get_base_tokenizer(config)

    # === set up training ===
    (
        model,
        inner_optimizer,
        inner_scaler,
        scheduler,
        expert_manager,
        train_dataloader,
        current_model_meta,
    ) = setup_training(config, rank, device, tokenizer, subtensor, wallet, current_model_meta=None)

    # === training ===
    precision = get_nested_attr(config, "model.precision", "fp16-mixed")
    if precision == "bf16-mixed" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        logger.warning("BF16 not supported on this device; falling back to fp16-mixed")
        precision = "fp16-mixed"
    amp_enabled = precision in ("fp16-mixed", "bf16-mixed")
    autocast_dtype = torch.float16 if precision == "fp16-mixed" else torch.bfloat16
    autocast_device = "cuda" if device.type == "cuda" else "cpu"
    loss_batch = torch.tensor(0, dtype=torch.float32, device=device)
    aux_loss_batch = torch.tensor(0, dtype=torch.float32, device=device)
    training_time = 0
    total_training_time = 0
    training_start_time = None
    consecutive_non_finite_batches = 0
    max_consecutive_non_finite_batches = int(
        get_nested_attr(config, "train.max_consecutive_non_finite_batches", 50)
    )

    inner_optimizer.zero_grad()
    reload_fallback_every = int(get_nested_attr(config, "local_par.reload_check_interval", 1))
    reload_via_event = bool(get_nested_attr(config, "local_par.reload_on_model_io_event", True))
    event_watcher = ModelUpdateEventWatcher(model_update_event_path(config))
    gc_throttle_every = max(1, reload_fallback_every if reload_fallback_every > 0 else 256)
    batch_loss_every = max(1, int(get_nested_attr(config, "log.batch_loss_log_interval", 25)))
    local_eval_max_batches = get_nested_attr(config, "log.local_eval_max_batches", 12)
    router_aux_coef = float(get_nested_attr(config, "moe.router_aux_loss_coef", 0.0))
    router_aux_warned = [False]
    last_pre_commit_flush_mc1_start: int | None = None
    last_pre_commit_phase_poll_mono = 0.0
    cached_commit_phase = None

    _maybe_torch_compile_graph_warmup(
        config=config,
        model=model,
        device=device,
        inner_optimizer=inner_optimizer,
        inner_scaler=inner_scaler,
        amp_enabled=amp_enabled,
        autocast_dtype=autocast_dtype,
        autocast_device=autocast_device,
        precision=precision,
        gradient_accumulation_steps=int(config.local_par.gradient_accumulation_steps),
        router_aux_coef=router_aux_coef,
    )

    try:
        start_inner_opt = (
            int(current_model_meta.inner_opt)  # type: ignore[arg-type]
            if current_model_meta is not None and current_model_meta.inner_opt is not None
            else 0
        )
        for step, batch in enumerate(
            iterable=train_dataloader,
            # start=max(0, current_model_meta.inner_opt) * config.local_par.gradient_accumulation_steps,
            start=max(0, start_inner_opt) * config.local_par.gradient_accumulation_steps,
        ):
            # for each step, we run 1 backward
            # for each inner_opt_step, we run local optimization; gradient_accumulation_steps = 1 real step
            # for each global_opt_interval number of inner_opt_step, we synchronise weight from different ddp worker, and then run global optimization

            inner_opt_step = step // config.local_par.gradient_accumulation_steps
            is_inner_optimizer_step = (step + 1) % config.local_par.gradient_accumulation_steps == 0
            
            # is_start_step = step == current_model_meta.inner_opt * config.local_par.gradient_accumulation_steps
            # current_model_meta.inner_opt = inner_opt_step
            
            if current_model_meta:
                is_start_step = step == current_model_meta.inner_opt * config.local_par.gradient_accumulation_steps
                current_model_meta.inner_opt = inner_opt_step
            else:
        	    is_start_step = False # Default for new runs

            # === Training and inner optimization ===
            if (
                not is_start_step
            ):  # skip training when it is the start step, so that we can benchamrk the original model first
                model.train()
                if training_start_time is None:
                    training_start_time = time.time()
                batch_device = {}
                for key in batch.keys():
                    batch_device[key] = batch[key].to(device)
                labels = batch_device.get("labels")
                if labels is not None:
                    valid_labels = labels.ne(-100)
                    num_valid = int(valid_labels.sum().item())
                    if num_valid == 0:
                        logger.warning("Skipping batch with no valid labels", step=step)
                        continue

                with torch.amp.autocast(autocast_device, enabled=amp_enabled, dtype=autocast_dtype):
                    outputs = model(**batch_device)

                ce_loss = outputs.loss
                aux_raw = getattr(outputs, "aux_loss", None)
                if (
                    router_aux_coef != 0.0
                    and aux_raw is None
                    and not router_aux_warned[0]
                ):
                    logger.warning(
                        "moe.router_aux_loss_coef > 0 but model outputs.aux_loss is missing; "
                        "router load-balancing auxiliary loss is not applied."
                    )
                    router_aux_warned[0] = True
                if aux_raw is not None and router_aux_coef != 0.0:
                    total_lm_loss = (ce_loss + router_aux_coef * aux_raw) / config.local_par.gradient_accumulation_steps
                    aux_scaled = (router_aux_coef * aux_raw) / config.local_par.gradient_accumulation_steps
                else:
                    total_lm_loss = ce_loss / config.local_par.gradient_accumulation_steps
                    aux_scaled = torch.tensor(0.0, dtype=torch.float32, device=device)

                loss = total_lm_loss
                aux_loss = aux_scaled

                if not torch.isfinite(loss):
                    consecutive_non_finite_batches += 1
                    logits = outputs.logits
                    logits_finite = torch.isfinite(logits)
                    logits_finite_ratio = float(logits_finite.float().mean().item())
                    logits_min = float(logits.min().item())
                    logits_max = float(logits.max().item())
                    label_min = None
                    label_max = None
                    if labels is not None and num_valid > 0:
                        label_min = int(labels[valid_labels].min().item())
                        label_max = int(labels[valid_labels].max().item())
                    logger.warning(
                        "Non-finite loss detected, skipping batch",
                        loss=float(outputs.loss.item()) if outputs.loss.numel() == 1 else None,
                        logits_min=logits_min,
                        logits_max=logits_max,
                        logits_finite_ratio=logits_finite_ratio,
                        label_min=label_min,
                        label_max=label_max,
                        num_valid_labels=num_valid if labels is not None else None,
                        precision=precision,
                        step=step,
                        consecutive_non_finite_batches=consecutive_non_finite_batches,
                        max_consecutive_non_finite_batches=max_consecutive_non_finite_batches,
                    )
                    if consecutive_non_finite_batches >= max_consecutive_non_finite_batches:
                        raise FloatingPointError(
                            "Non-finite loss persisted for "
                            f"{consecutive_non_finite_batches} consecutive batches"
                        )
                    del loss, aux_loss, batch_device, outputs
                    gc.collect()
                    continue
                consecutive_non_finite_batches = 0
                if step % batch_loss_every == 0:
                    logger.info("batch loss", loss=float(outputs.loss.detach().item()), inner_opt_step=inner_opt_step)

                loss_batch += loss.item()
                aux_loss_batch += float(aux_loss.detach().item())

                inner_scaler.scale(loss).backward()

                # === Free intermediate tensors ===
                del loss, aux_loss, batch_device, outputs

            # === inner optimizer ===
            if not is_start_step and is_inner_optimizer_step:
                logger.info(
                    "(1) Start epoch training",
                    step=step,
                    inner_opt_step=inner_opt_step,
                    is_inner_optimizer_step=is_inner_optimizer_step,
                    gradient_accumulation_steps=config.local_par.gradient_accumulation_steps,
                    current_model_meta=current_model_meta,
                )

                non_finite_grad_params = []
                for n, p in model.named_parameters():
                    if p.grad is None:
                        continue
                    if not torch.isfinite(p.grad).all():
                        non_finite_grad_params.append(n)
                        p.grad = None
                        continue
                    # dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(world_size)

                if non_finite_grad_params:
                    logger.warning(
                        "Non-finite gradients detected; dropping affected gradients",
                        count=len(non_finite_grad_params),
                        sample_param_names=non_finite_grad_params[:5],
                    )

                inner_scaler.unscale_(optimizer=inner_optimizer)

                grad_params = [p for p in model.parameters() if p.grad is not None]
                if len(grad_params) == 0:
                    logger.warning("No finite gradients available; skipping optimizer step", step=step)
                    inner_optimizer.zero_grad()
                    inner_scaler.update()
                    continue

                grad_norm = clip_grad_norm_(
                    grad_params,
                    float(config.opt.inner_clip_grad_norm),
                    error_if_nonfinite=False,
                )
                grad_norm_value = float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
                if not math.isfinite(grad_norm_value):
                    logger.warning("Non-finite grad norm detected; skipping optimizer step", step=step)
                    inner_optimizer.zero_grad()
                    inner_scaler.update()
                    continue

                scale_before = inner_scaler.get_scale() if inner_scaler.is_enabled() else None
                scale_after = None
                if inner_scaler.is_enabled():
                    inner_scaler.step(inner_optimizer)
                    inner_scaler.update()
                    scale_after = inner_scaler.get_scale()
                    # GradScaler skip is indicated by a scale drop after update.
                    step_skipped = scale_after < scale_before
                else:
                    inner_optimizer.step()
                    step_skipped = False

                logger.info(
                    "GradScaler for optimizer step",
                    grad_norm=grad_norm_value,
                    scale_before=scale_before,
                    scale_after=scale_after,
                    skipped=step_skipped,
                )

                if inner_scaler.is_enabled():
                    logger.info("Scaler updated", scale_after=scale_after)

                if step_skipped:
                    logger.warning("GradScaler skipped optimizer step due to non-finite gradients", step=step)

                if not step_skipped:
                    scheduler.step()
                    logger.info("scheduler step", lr=inner_optimizer.param_groups[0]["lr"])
                else:
                    logger.warning("Skipping scheduler step because optimizer step was skipped", step=step)

                inner_optimizer.zero_grad()

                non_finite_params = []
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        continue
                    if not torch.isfinite(param).all():
                        non_finite_params.append(name)
                        if len(non_finite_params) >= 5:
                            break
                if non_finite_params:
                    logger.error(
                        "Non-finite trainable parameters detected after optimizer step",
                        sample_param_names=non_finite_params,
                        step=step,
                    )
                    raise FloatingPointError("Non-finite trainable parameters detected after optimizer step")

                training_time = time.time() - training_start_time
                total_training_time += training_time
                training_start_time = None

                # === Clear memory after optimizer step (throttled — empty_cache syncs the device) ===
                if inner_opt_step % gc_throttle_every == 0:
                    gc.collect()
                    torch.cuda.empty_cache()

                logger.debug(
                    "inner optimizer step complete",
                    inner_opt_step=inner_opt_step,
                    grad_norm=grad_norm_value,
                )

            # === Log metric ===
            if (
                is_inner_optimizer_step
                and inner_opt_step % max(round(config.local_par.global_opt_interval * 0.02), 1) == 0
            ):
                logger.info("(2) Logging step", loss_batch=loss_batch, aux_loss_batch=aux_loss_batch)
                metrics = get_status(
                    config=config,
                    step=step,
                    inner_opt_step=inner_opt_step,
                    training_time=training_time,
                    total_training_time=total_training_time,
                    inner_optimizer=inner_optimizer,
                    loss_batch=loss_batch,
                    aux_loss_batch=aux_loss_batch,
                )
                metric_logger.log(metrics, print_log=False)

            # === local validation and log metric ===
            if is_inner_optimizer_step and inner_opt_step % config.log.metric_interval == 0:
                logger.info("(3) Local evaluation")

                try:
                    _eval_cap = 12 if local_eval_max_batches is None else int(local_eval_max_batches)
                    val_metric = evaluate_model(
                        inner_opt_step,
                        model,
                        train_dataloader,
                        device,
                        _eval_cap,
                        rank,
                    )

                except (FileNotFoundError, ConnectionError, TimeoutError, RuntimeError) as e:
                    error_msg = str(e).lower()
                    
                    # Make sure a RuntimeError is actually an HTTP/Network error before sleeping
                    is_network_error = (
                        _is_streaming_timeout_error(e)
                        or not isinstance(e, RuntimeError)
                        or "50" in error_msg
                    )
                    
                    if is_network_error:
                        logger.error(f"Dataloader network streaming error: {e}. Skipping remaining steps until next distribution phase.", exc_info=True)
                        logger.info("Sleeping until PhaseNames.distribute starts...")
                        wait_till(config, phase_name=PhaseNames.distribute)
                    
                        time.sleep(15)
                    
                        # Rebuild ONLY the dataloader to recover the network stream
                        logger.info("Rebuilding dataloader after network timeout...")
                        train_dataloader = get_dataloader(
                            config, rank=rank, world_size=config.task.exp.data.world_size, tokenizer=tokenizer
                        )
                        break
                    else:
                        # If it's a CUDA Out of Memory or shape mismatch, crash normally
                        raise
                except Exception as e:
                    if "server error" in str(e).lower() or "503" in str(e).lower():
                        logger.error(f"Dataloader HF server streaming error: {e}. Skipping remaining steps until next distribution phase.", exc_info=True)
                        logger.info("Sleeping until PhaseNames.distribute starts...")
                        wait_till(config, phase_name=PhaseNames.distribute)
                    
                        time.sleep(15)
                    
                        # Rebuild ONLY the dataloader to recover the network stream
                        logger.info("Rebuilding dataloader after network timeout...")
                        train_dataloader = get_dataloader(
                            config, rank=rank, world_size=config.task.exp.data.world_size, tokenizer=tokenizer
                        )
                        break
                    raise
                
                metrics = (
                    get_status(
                        config=config,
                        step=step,
                        inner_opt_step=inner_opt_step,
                        training_time=training_time,
                        total_training_time=total_training_time,
                        inner_optimizer=inner_optimizer,
                        loss_batch=loss_batch,
                        aux_loss_batch=aux_loss_batch,
                    )
                    | val_metric
                )

                metric_logger.log(metrics)

                logger.info("reached barrier, waiting for partial validation and metric logging to complete")
                # dist.barrier(device_ids=[rank])

            # === save checkpoint (periodic + pre-commit flush before MinerCommit1) ===
            pre_commit_flush_for: int | None = None
            if is_inner_optimizer_step and bool(
                get_nested_attr(config, "ckpt.pre_commit_checkpoint_enabled", True)
            ):
                poll_iv = float(
                    get_nested_attr(config, "ckpt.pre_commit_checkpoint_poll_interval_sec", 45.0)
                )
                now_mono = time.monotonic()
                if now_mono - last_pre_commit_phase_poll_mono >= poll_iv:
                    last_pre_commit_phase_poll_mono = now_mono
                    cached_commit_phase = get_phase_from_api(config)
                threshold_b = int(
                    get_nested_attr(config, "ckpt.pre_commit_checkpoint_blocks_before", 10)
                )
                pre_commit_flush_for = _pre_commit_checkpoint_flush_mc1_start_block(
                    cached_phase=cached_commit_phase,
                    threshold_blocks=threshold_b,
                    config=config,
                )

            periodic_ckpt_hit = (
                is_inner_optimizer_step
                and config.ckpt.checkpoint_interval is not None
                and inner_opt_step % config.ckpt.checkpoint_interval == 0
            )
            pre_commit_ckpt_hit = (
                is_inner_optimizer_step
                and pre_commit_flush_for is not None
                and last_pre_commit_flush_mc1_start != pre_commit_flush_for
            )

            if periodic_ckpt_hit:
                logger.info("(4) Saving checkpoint (interval)")
                current_model_meta = save_miner_training_checkpoint_bundle(
                    config,
                    rank=rank,
                    model=model,
                    inner_optimizer=inner_optimizer,
                    scheduler=scheduler,
                    inner_scaler=inner_scaler,
                    train_dataloader=train_dataloader,
                    expert_manager=expert_manager,
                    current_model_meta=current_model_meta,
                    inner_opt_step=inner_opt_step,
                    loss_batch_val=loss_batch.item(),
                    reason="checkpoint_interval",
                )
                if pre_commit_flush_for is not None:
                    last_pre_commit_flush_mc1_start = pre_commit_flush_for
                logger.info("reached barrier, waiting for complete checkpoint saving")
            elif pre_commit_ckpt_hit:
                logger.warning(
                    "(4b) Saving checkpoint — MinerCommit1 imminent or active (pre-commit window)",
                    miner_commit1_phase_start_block=pre_commit_flush_for,
                    inner_opt_step=inner_opt_step,
                )
                current_model_meta = save_miner_training_checkpoint_bundle(
                    config,
                    rank=rank,
                    model=model,
                    inner_optimizer=inner_optimizer,
                    scheduler=scheduler,
                    inner_scaler=inner_scaler,
                    train_dataloader=train_dataloader,
                    expert_manager=expert_manager,
                    current_model_meta=current_model_meta,
                    inner_opt_step=inner_opt_step,
                    loss_batch_val=loss_batch.item(),
                    reason="pre_commit_miner_commit_1",
                )
                last_pre_commit_flush_mc1_start = pre_commit_flush_for
                logger.info("reached barrier, waiting for complete checkpoint saving")

            # === reload model: model_io event (preferred) + optional periodic fallback poll ===
            event_hit = reload_via_event and event_watcher.new_update_pending()
            fallback_hit = reload_fallback_every > 0 and (
                reload_fallback_every == 1 or inner_opt_step % reload_fallback_every == 0
            )
            if is_inner_optimizer_step and (event_hit or fallback_hit):
                logger.debug(
                    "(5) Reload checkpoint check",
                    inner_opt_step=inner_opt_step,
                    event_hit=event_hit,
                    fallback_hit=fallback_hit,
                )

                newest_checkpoint = select_best_checkpoint(
                    primary_dir=config.ckpt.validator_checkpoint_path,
                    secondary_dir=config.ckpt.checkpoint_path,
                )

                if newest_checkpoint is not None and (
                    current_model_meta is None or newest_checkpoint > current_model_meta
                ):
                    logger.info(
                        "Reloading model from newer checkpoint",
                        newest_checkpoint=newest_checkpoint,
                        current_model_meta=current_model_meta,
                    )
                    logger.info("freeing cuda memory")
                    free_cuda_models(models=[model], optimizers=[inner_optimizer], devices=[device])
                    logger.info(
                        "restarting model",
                        current_model_meta=current_model_meta,
                        largest_avail_model=newest_checkpoint,
                    )
                    (
                        model,
                        inner_optimizer,
                        inner_scaler,
                        scheduler,
                        expert_manager,
                        train_dataloader,
                        current_model_meta,
                    ) = setup_training(
                        config,
                        rank,
                        device,
                        tokenizer,
                        subtensor,
                        wallet,
                        newest_checkpoint,
                    )
                else:
                    logger.debug(
                        "No validator checkpoint reload needed",
                        newest_checkpoint=newest_checkpoint,
                        current_model_meta=current_model_meta,
                    )

            # === Clean up running loss accumulators ===
            if is_inner_optimizer_step:
                loss_batch = torch.tensor(0, dtype=torch.float32, device=device)
                aux_loss_batch = torch.tensor(0, dtype=torch.float32, device=device)

        logger.info("used up train dataloader, rebuilding for next epoch")
        train_dataloader = get_dataloader(
            config, rank=rank, world_size=config.task.exp.data.world_size, tokenizer=tokenizer
        )

    except KeyboardInterrupt:
        logger.warning("KeyboardInterrupt received, shutting down miner loop")
        poller.stop()
        metric_logger.close()
        free_cuda_models([model, eval_rref])
        torch.cuda.empty_cache()
        raise
    except Exception as e:
        if isinstance(e, FloatingPointError) and "non-finite loss persisted" in str(e).lower():
            logger.error(
                "Consecutive non-finite losses exceeded threshold. "
                "Waiting for distribute phase and restarting miner loop.",
                error=str(e),
                threshold=max_consecutive_non_finite_batches,
                exc_info=True,
            )
            poller.stop()
            metric_logger.close()
            free_cuda_models([model, eval_rref])
            torch.cuda.empty_cache()
            gc.collect()
            wait_till(config, phase_name=PhaseNames.distribute)
            time.sleep(15)
            return train_worker(rank, world_size, config)

        if _is_streaming_timeout_error(e):
            logger.error(
                "Dataloader network streaming error during batch fetch. "
                "Waiting for distribute phase and restarting miner loop.",
                error=str(e),
                exc_info=True,
            )
            poller.stop()
            metric_logger.close()
            free_cuda_models([model, eval_rref])
            torch.cuda.empty_cache()
            gc.collect()
            wait_till(config, phase_name=PhaseNames.distribute)
            time.sleep(15)
            return train_worker(rank, world_size, config)

        logger.error("Quit training", exc_info=True)
        poller.stop()
        # dist.destroy_process_group()
        torch.cuda.synchronize()
        metric_logger.close()

        if rank == 0:
            torch.save(model.state_dict(), "mycelia_final.pt")


def run_distributed_training() -> None:
    """
    Runs the distributed training process.

    Returns:
        None
    """
    args = parse_args()

    if args.debug:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Verbose debug logging enabled!")

    if args.path:
        config = MinerConfig.from_path(args.path, auto_update_config=args.auto_update_config)
    else:
        config = MinerConfig()

    if config.local_par.world_size > 1:
        mp.spawn(
            init_process,
            args=(config, config.local_par.world_size, train_worker),
            nprocs=config.local_par.world_size,
        )
    else:
        init_process(0, config, config.local_par.world_size, train_worker)


if __name__ == "__main__":
    run_distributed_training()
