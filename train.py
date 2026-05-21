
import argparse
import os
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoTokenizer
from model import MedVLP_PhoBERT
from med_cxr_dataset import (
    build_datasets,
    collate_fn,
    get_patient_ids,
    UniquePatientBatchSampler,
)

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SigLIP Loss
# ---------------------------------------------------------------------------

def siglip_loss(logits: torch.Tensor) -> torch.Tensor:
    """
    SigLIP sigmoid loss.
    logits: (N, N) - logits_per_image từ model.forward()
    """
    n = logits.size(0)
    # label: +1 trên đường chéo, -1 còn lại
    labels = 2 * torch.eye(n, device=logits.device) - 1  # {-1, +1}
    loss = -F.logsigmoid(labels * logits).mean()
    return loss


# ---------------------------------------------------------------------------
# Parse Arguments
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train MedVLP_PhoBERT (MedSigLIP / MedImageInsight + PhoBERT)")

    # Model
    parser.add_argument("--embed_dim",   type=int,   default=768)
    parser.add_argument("--vision_encoder", type=str, default="medsiglip",
                        choices=["medsiglip", "medimageinsight"],
                        help="Image encoder backend: 'medsiglip' (google/medsiglip-448) "
                             "hoặc 'medimageinsight' (lion-ai/MedImageInsights)")
    parser.add_argument("--medimageinsight_dir", type=str, default=None,
                        help="Đường dẫn đến thư mục model MedImageInsight "
                             "(ví dụ: /path/to/MedImageInsights/2024.09.27). "
                             "Bắt buộc khi dùng --vision_encoder medimageinsight.")

    # Freeze encoders (chỉ train projection heads + logit_scale/bias)
    parser.add_argument("--freeze_vision", action="store_true", default=False,
                        help="Freeze toàn bộ vision_encoder, chỉ train vision_proj")
    parser.add_argument("--unfreeze_vision_layers", type=int, default=0,
                        help="Số block cuối của vision_encoder được unfreeze "
                             "(tính từ cuối lên). Chỉ có hiệu lực khi --freeze_vision được bật. "
                             "Ví dụ: --unfreeze_vision_layers 4 → unfreeze 4 block cuối + head.")
    parser.add_argument("--freeze_text",   action="store_true", default=False,
                        help="Freeze toàn bộ text_encoder (PhoBERT), chỉ train text_proj")

    # Data
    parser.add_argument("--max_text_length", type=int, default=256)
    parser.add_argument("--val_ratio",       type=float, default=0.1)
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--use_indiana",   action="store_true", default=True)
    parser.add_argument("--use_vnmedical", action="store_true", default=True)
    parser.add_argument("--use_mimic",     action="store_true", default=True)
    parser.add_argument("--use_xray175",   action="store_true", default=True,
                        help="Bật Xray175Dataset (BV175) vào quá trình train/val/test")
    parser.add_argument("--no_indiana",    dest="use_indiana",   action="store_false")
    parser.add_argument("--no_vnmedical",  dest="use_vnmedical", action="store_false")
    parser.add_argument("--no_mimic",      dest="use_mimic",     action="store_false")
    parser.add_argument("--no_xray175",    dest="use_xray175",   action="store_false",
                        help="Tắt Xray175Dataset")
    parser.add_argument("--xray175_ket_luan_only", action="store_true", default=False,
                        help="Chỉ dùng KET_LUAN làm caption cho Xray175 (bỏ qua MO_TA)")
    parser.add_argument("--xray175_no_ten_dich_vu", dest="xray175_use_ten_dich_vu",
                        action="store_false", default=True,
                        help="Bỏ TenDichVu khỏi caption Xray175")

    # Training
    parser.add_argument("--epochs",       type=int,   default=5)
    parser.add_argument("--batch_size",   type=int,   default=16)
    parser.add_argument("--lr",           type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers",  type=int,   default=4)
    parser.add_argument("--grad_accum",   type=int,   default=1,
                        help="Gradient accumulation steps")

    # Checkpoint
    parser.add_argument("--output_dir",   type=str,   default="./checkpoints")
    parser.add_argument("--save_every",   type=int,   default=1,
                        help="Lưu checkpoint sau mỗi N epoch")
    parser.add_argument("--resume",       type=str,   default=None,
                        help="Đường dẫn checkpoint để resume training")

    # Misc
    parser.add_argument("--fp16",         action="store_true", default=False)
    parser.add_argument("--log_steps",    type=int,   default=1)

    # W&B
    parser.add_argument("--wandb_project", type=str,  default="MedSigLIP-PhoBERT",
                        help="Tên project trên Weights & Biases")
    parser.add_argument("--wandb_name",    type=str,  default=None,
                        help="Tên run (None = auto-generate)")
    parser.add_argument("--wandb_entity",  type=str,  default=None,
                        help="Team/org trên W&B (None = dùng default của account)")
    parser.add_argument("--no_wandb",      action="store_true", default=False,
                        help="Tắt W&B logging")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Freeze helpers
# ---------------------------------------------------------------------------

def apply_freeze(model: nn.Module, freeze_vision: bool, freeze_text: bool,
                 unfreeze_vision_layers: int = 0):
    """
    Freeze vision_encoder và/hoặc text_encoder.
    Các lớp projection (vision_proj, text_proj) và
    logit_scale/logit_bias luôn được train.

    Logic unfreeze vision (chỉ có hiệu lực khi freeze_vision=True):
        - unfreeze_vision_layers = 0  → freeze toàn bộ encoder
        - unfreeze_vision_layers = N  → freeze toàn bộ, rồi unfreeze N block cuối + head
        - unfreeze_vision_layers < 0 hoặc >= tổng block → unfreeze toàn bộ encoder

    Hỗ trợ cả MedSigLIPVisionEncoder và MedImageInsightVisionEncoder
    thông qua interface get_encoder_layers() / get_post_head().
    """
    vision_enc = model.vision_encoder   # wrapper (MedSigLIP... hoặc MedImageInsight...)

    if freeze_vision:
        # Bước 1: Freeze toàn bộ vision_encoder wrapper
        for param in vision_enc.parameters():
            param.requires_grad = False

        if unfreeze_vision_layers == 0:
            logger.info("[Freeze] vision_encoder: FROZEN  |  vision_proj: trainable")
        else:
            # Lấy danh sách các block/stage thông qua interface chuẩn
            enc_layers = vision_enc.get_encoder_layers()
            n_total_layers = len(enc_layers)

            if unfreeze_vision_layers < 0 or unfreeze_vision_layers >= n_total_layers:
                # Unfreeze toàn bộ
                for param in vision_enc.parameters():
                    param.requires_grad = True
                logger.info(
                    f"[Freeze] vision_encoder: fully UNFROZEN "
                    f"(unfreeze_vision_layers={unfreeze_vision_layers} >= total {n_total_layers} blocks)"
                )
            else:
                # Unfreeze N block cuối
                for layer in enc_layers[-unfreeze_vision_layers:]:
                    for param in layer.parameters():
                        param.requires_grad = True

                # Unfreeze head (post_layernorm / norm layer) nếu có
                head = vision_enc.get_post_head()
                if head is not None:
                    for param in head.parameters():
                        param.requires_grad = True

                first_idx = n_total_layers - unfreeze_vision_layers
                logger.info(
                    f"[Freeze] vision_encoder: frozen except last {unfreeze_vision_layers} blocks "
                    f"(blocks {first_idx}–{n_total_layers - 1}) + head  "
                    f"|  vision_proj: trainable"
                )
    else:
        logger.info("[Freeze] vision_encoder: trainable (all layers)")

    if freeze_text:
        for param in model.text_encoder.parameters():
            param.requires_grad = False
        logger.info("[Freeze] text_encoder: FROZEN  |  text_proj: trainable")
    else:
        logger.info("[Freeze] text_encoder: trainable")

    # Log tổng số param trainable
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total     = sum(p.numel() for p in model.parameters())
    logger.info(
        f"[Freeze] Trainable params: {n_trainable:,} / {n_total:,} "
        f"({100.*n_trainable/n_total:.1f}%)"
    )


# ---------------------------------------------------------------------------
# Train / Eval một epoch
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, scaler, device, args, epoch):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        pixel_values   = batch["pixel_values"].to(device)
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        with torch.amp.autocast('cuda', dtype=torch.float16 if args.fp16 else torch.float32):
            logits = model(pixel_values, input_ids, attention_mask)
            loss   = siglip_loss(logits)
            loss   = loss / args.grad_accum

        if args.fp16:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % args.grad_accum == 0:
            if args.fp16:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * args.grad_accum

        if (step + 1) % args.log_steps == 0:
            # avg = total_loss / (step + 1)
            logger.info(f"  Epoch {epoch} | Step {step+1}/{len(loader)} | loss={loss.item():.4f}")
            # --- W&B step log ---
            if WANDB_AVAILABLE and not args.no_wandb:
                global_step = (epoch - 1) * len(loader) + step + 1
                wandb.log({"train/step_loss": loss.item()})

    return total_loss / len(loader)


@torch.no_grad()
def eval_one_epoch(model, loader, device, args):
    model.eval()
    total_loss = 0.0
    for batch in loader:
        pixel_values   = batch["pixel_values"].to(device)
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        with torch.amp.autocast('cuda', dtype=torch.float16 if args.fp16 else torch.float32):
            logits = model(pixel_values, input_ids, attention_mask)
            loss   = siglip_loss(logits)

        total_loss += loss.item()

    return total_loss / len(loader)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    wandb.login(key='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')
    args = parse_args()

    # ---- Device ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    logger.info(f"Args: {vars(args)}")

    # ---- W&B init ----
    use_wandb = WANDB_AVAILABLE and not args.no_wandb
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name,
            entity=args.wandb_entity,
            config=vars(args),
        )
        logger.info(f"[W&B] Run: {wandb.run.url}")
    elif not WANDB_AVAILABLE and not args.no_wandb:
        logger.warning("[W&B] wandb chưa được cài. Dùng: pip install wandb")

    # ---- Processors ----
    logger.info("Loading image_processor and text_tokenizer...")
    image_processor = AutoImageProcessor.from_pretrained("google/medsiglip-448")
    text_tokenizer  = AutoTokenizer.from_pretrained("vinai/phobert-base-v2")

    # ---- Datasets ----
    logger.info("Building datasets...")
    train_ds, val_ds, test_ds = build_datasets(
        image_processor=image_processor,
        text_tokenizer=text_tokenizer,
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_text_length=args.max_text_length,
        use_indiana=args.use_indiana,
        use_vnmedical=args.use_vnmedical,
        use_mimic=args.use_mimic,
        use_xray175=args.use_xray175,
        xray175_use_ket_luan_only=args.xray175_ket_luan_only,
        xray175_use_ten_dich_vu=args.xray175_use_ten_dich_vu,
    )

    # ---- UniquePatientBatchSampler ----
    # Đảm bảo mỗi batch không có 2 ảnh của cùng 1 bệnh nhân
    logger.info("Building UniquePatientBatchSampler for train set...")
    train_patient_ids = get_patient_ids(train_ds)
    logger.info("Building UniquePatientBatchSampler for val set...")
    val_patient_ids = get_patient_ids(val_ds)
    train_sampler = UniquePatientBatchSampler(
        patient_ids=train_patient_ids,
        batch_size=args.batch_size,
        drop_last=True,
        seed=args.seed,
    )
    val_sampler = UniquePatientBatchSampler(
        patient_ids=val_patient_ids,
        batch_size=args.batch_size,
        drop_last=True,
        seed=args.seed,
    )
    logger.info(
        f"  Unique patients (train): {len(set(train_patient_ids)):,} | "
        f"Est. batches/epoch: {len(train_sampler)}"
    )
    logger.info(
        f"  Unique patients (val): {len(set(val_patient_ids)):,} | "
        f"Est. batches/epoch: {len(val_sampler)}"
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,   # dùng batch_sampler thay cho batch_size + shuffle
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,     # dùng batch_sampler thay cho batch_size + shuffle
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # Test DataLoader (chỉ có khi test_ds không None)
    test_loader = None
    if test_ds is not None and len(test_ds) > 0:
        test_patient_ids = get_patient_ids(test_ds)
        test_sampler = UniquePatientBatchSampler(
            patient_ids=test_patient_ids,
            batch_size=args.batch_size,
            drop_last=False,
            seed=args.seed,
        )
        test_loader = DataLoader(
            test_ds,
            batch_sampler=test_sampler,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        )
        logger.info(
            f"  Unique patients (test): {len(set(test_patient_ids)):,} | "
            f"Est. batches: {len(test_sampler)}"
        )
    else:
        logger.info("  Không có test set (test_loader = None).")

    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # ---- Model ----
    logger.info(f"Loading model (vision_encoder={args.vision_encoder})...")
    model = MedVLP_PhoBERT(
        embed_dim=args.embed_dim,
        vision_encoder=args.vision_encoder,
        medimageinsight_dir=args.medimageinsight_dir,
    ).to(device)

    # ---- Freeze encoders (nếu có) ----
    apply_freeze(
        model,
        freeze_vision=args.freeze_vision,
        freeze_text=args.freeze_text,
        unfreeze_vision_layers=args.unfreeze_vision_layers,
    )

    # ---- Optimizer (chỉ optimize các param có requires_grad=True) ----
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Scheduler: cosine decay
    total_steps = len(train_loader) * args.epochs // args.grad_accum
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-6
    )

    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)

    # ---- Resume ----
    start_epoch = 1
    best_val_loss = float("inf")

    if args.resume and os.path.isfile(args.resume):
        logger.info(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])

        # --- Safe optimizer resume ---
        ckpt_opt = ckpt.get("optimizer")
        if ckpt_opt is not None:
            ckpt_n_groups = len(ckpt_opt.get("param_groups", []))
            cur_n_groups  = len(optimizer.param_groups)
            if ckpt_n_groups == cur_n_groups:
                try:
                    optimizer.load_state_dict(ckpt_opt)
                    logger.info("Optimizer state loaded successfully.")
                except ValueError as e:
                    logger.warning(
                        f"Could not load optimizer state (param size mismatch): {e}. "
                        "Optimizer will start fresh."
                    )
            else:
                logger.warning(
                    f"Optimizer param_groups mismatch: checkpoint has {ckpt_n_groups} group(s), "
                    f"current optimizer has {cur_n_groups} group(s). "
                    "Optimizer state skipped — starting optimizer from scratch."
                )

        # --- Safe scheduler resume ---
        if "scheduler" in ckpt:
            try:
                scheduler.load_state_dict(ckpt["scheduler"])
                logger.info("Scheduler state loaded successfully.")
            except Exception as e:
                logger.warning(f"Could not load scheduler state: {e}. Scheduler will start fresh.")

        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", best_val_loss)
        logger.info(f"Resumed at epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    # ---- Output dir ----
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Training loop ----
    logger.info("=== Start Training ===")
    for epoch in range(start_epoch, args.epochs + 1):
        logger.info(f"--- Epoch {epoch}/{args.epochs} ---")

        # Cập nhật epoch cho sampler để shuffle khác nhau mỗi epoch
        train_sampler.set_epoch(epoch)

        train_loss = train_one_epoch(
            model, train_loader, optimizer, scaler, device, args, epoch
        )
        scheduler.step()

        val_loss = eval_one_epoch(model, val_loader, device, args)

        # --- Eval trên test set (nếu có) ---
        test_loss = None
        if test_loader is not None:
            test_loss = eval_one_epoch(model, test_loader, device, args)

        current_lr = scheduler.get_last_lr()[0]
        log_msg = (
            f"Epoch {epoch} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
        )
        if test_loss is not None:
            log_msg += f" | test_loss={test_loss:.4f}"
        log_msg += f" | lr={current_lr:.2e}"
        logger.info(log_msg)

        # --- W&B epoch log ---
        if use_wandb:
            log_dict = {
                "train/epoch_loss": train_loss,
                "val/epoch_loss":   val_loss,
                "train/lr":         current_lr,
                "epoch":            epoch,
            }
            if test_loss is not None:
                log_dict["test/epoch_loss"] = test_loss
            wandb.log(log_dict)

        # Save checkpoint
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        if epoch % args.save_every == 0 or is_best:



            ckpt = {
                "epoch":          epoch,
                "model":          model.state_dict(),
                "optimizer":      optimizer.state_dict(),
                "scheduler":      scheduler.state_dict(),
                "train_loss":     train_loss,
                "val_loss":       val_loss,
                "best_val_loss":  best_val_loss,
                "args":           vars(args),
            }
            ckpt_path = output_dir / f"epoch_{epoch:03d}.pt"
            torch.save(ckpt, ckpt_path)
            logger.info(f"  Saved checkpoint: {ckpt_path}")

            if is_best:
                best_path = output_dir / "best.pt"
                torch.save(ckpt, best_path)
                logger.info(f"  *** New best model saved: {best_path} (val_loss={val_loss:.4f}) ***")
                if use_wandb:
                    wandb.run.summary["best_val_loss"] = best_val_loss
                    wandb.run.summary["best_epoch"]    = epoch

    logger.info(f"Training done! Best val_loss={best_val_loss:.4f}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
