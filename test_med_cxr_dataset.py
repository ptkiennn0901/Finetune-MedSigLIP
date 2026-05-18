"""
Test script cho med_cxr_dataset.py
Chạy:  python test_med_cxr_dataset.py [--skip-mimic] [--skip-vnmedical] [--skip-indiana]

Mỗi dataset sẽ được kiểm tra:
  1. Khởi tạo thành công & số lượng sample
  2. __getitem__ trả về đúng keys + shape
  3. collate_fn trên batch nhỏ

Dùng một mock processor đơn giản để không cần load model thật.
"""

import argparse
import sys
import traceback

import torch
from PIL import Image


# ---------------------------------------------------------------------------
# Mock Processor (không cần load model thật)
# ---------------------------------------------------------------------------

class _FakeImageProcessor:
    size = {"height": 224}
    image_mean = [0.5, 0.5, 0.5]
    image_std  = [0.5, 0.5, 0.5]

class _FakeTokenizer:
    def __call__(self, text, max_length=64, padding="max_length",
                 truncation=True, return_attention_mask=True):
        ids  = list(range(1, max_length + 1))          # dummy token ids
        mask = [1] * max_length
        return {"input_ids": ids, "attention_mask": mask}

class FakeProcessor:
    image_processor = _FakeImageProcessor()
    tokenizer       = _FakeTokenizer()


# ---------------------------------------------------------------------------
# Đường dẫn mặc định (khớp với build_datasets defaults)
# ---------------------------------------------------------------------------

INDIANA_JSON    = "/home/user01/aiotlab/kienpt/chest-xrays-indiana-university/indiana_dataset_vietnamese.json"
INDIANA_IMG_DIR = "/home/user01/aiotlab/kienpt/chest-xrays-indiana-university/versions/2/images/images_normalized"

VNMEDICAL_DIR   = "/home/user01/aiotlab/kienpt/VNMedical_bv175/data"

MIMIC_JSON      = "/home/user01/aiotlab/thaind/mimic_cxr_data.json"
MIMIC_IMG_ROOT  = "/home/user01/aiotlab/thaind/MIMIC-CXR-JPG/mimic-cxr-jpg-2.1.0.physionet.org/files"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
SKIP = "\033[93m[SKIP]\033[0m"
INFO = "\033[94m[INFO]\033[0m"


def check_sample(sample, expected_img_shape=(3, 224, 224), max_len=64):
    """Kiểm tra output của __getitem__."""
    assert "pixel_values"  in sample, "Thiếu key 'pixel_values'"
    assert "input_ids"     in sample, "Thiếu key 'input_ids'"
    assert "attention_mask" in sample, "Thiếu key 'attention_mask'"

    pv = sample["pixel_values"]
    if isinstance(pv, torch.Tensor):
        assert pv.shape == torch.Size(expected_img_shape), \
            f"pixel_values shape sai: {pv.shape} (expected {expected_img_shape})"
    else:
        raise AssertionError(f"pixel_values không phải Tensor: {type(pv)}")

    assert len(sample["input_ids"]) == max_len, \
        f"input_ids length sai: {len(sample['input_ids'])} (expected {max_len})"
    assert len(sample["attention_mask"]) == max_len, \
        f"attention_mask length sai: {len(sample['attention_mask'])} (expected {max_len})"


def test_collate(samples):
    """Chạy collate_fn trên list samples."""
    from med_cxr_dataset import collate_fn
    batch = collate_fn(samples)
    assert "pixel_values"   in batch
    assert "input_ids"      in batch
    assert "attention_mask" in batch
    assert "return_loss"    in batch
    assert batch["return_loss"] is True
    B = len(samples)
    assert batch["pixel_values"].shape[0]   == B
    assert batch["input_ids"].shape[0]      == B
    assert batch["attention_mask"].shape[0] == B
    return batch


def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# Test Indiana
# ---------------------------------------------------------------------------

def test_indiana(processor, skip=False):
    section("1. IndianaDataset")
    if skip:
        print(f"{SKIP} Bỏ qua theo --skip-indiana")
        return True

    from med_cxr_dataset import IndianaDataset
    import os

    if not os.path.exists(INDIANA_JSON):
        print(f"{SKIP} File JSON không tồn tại: {INDIANA_JSON}")
        return True

    ok = True
    try:
        ds_train = IndianaDataset(
            INDIANA_JSON, INDIANA_IMG_DIR, processor,
            use_frontal_only=True, split="train", val_ratio=0.1, seed=42,
        )
        ds_val = IndianaDataset(
            INDIANA_JSON, INDIANA_IMG_DIR, processor,
            use_frontal_only=True, split="val", val_ratio=0.1, seed=42,
        )
        print(f"{INFO} Train: {len(ds_train)} samples | Val: {len(ds_val)} samples")
        assert len(ds_train) > 0, "Train dataset rỗng!"
        assert len(ds_val)   > 0, "Val dataset rỗng!"
        print(f"{PASS} Khởi tạo & split OK")

        # Test __getitem__
        sample = ds_train[0]
        check_sample(sample)
        print(f"{PASS} __getitem__[0] OK  | pixel_values: {sample['pixel_values'].shape}")

        # Test cuối list
        sample_last = ds_train[len(ds_train) - 1]
        check_sample(sample_last)
        print(f"{PASS} __getitem__[last] OK")

        # Test collate
        batch = test_collate([ds_train[i] for i in range(min(4, len(ds_train)))])
        print(f"{PASS} collate_fn OK  | batch pixel_values: {batch['pixel_values'].shape}")

    except Exception as e:
        print(f"{FAIL} Indiana: {e}")
        traceback.print_exc()
        ok = False

    return ok


# ---------------------------------------------------------------------------
# Test VNMedical
# ---------------------------------------------------------------------------

def test_vnmedical(processor, skip=False):
    section("2. VNMedicalDataset")
    if skip:
        print(f"{SKIP} Bỏ qua theo --skip-vnmedical")
        return True

    import os
    if not os.path.exists(VNMEDICAL_DIR):
        print(f"{SKIP} Thư mục không tồn tại: {VNMEDICAL_DIR}")
        return True

    try:
        import pyarrow  # noqa
    except ImportError:
        print(f"{FAIL} pyarrow chưa được cài (pip install pyarrow)")
        return False

    from med_cxr_dataset import VNMedicalDataset

    ok = True
    try:
        ds_train = VNMedicalDataset(VNMEDICAL_DIR, processor, split="train")
        ds_val   = VNMedicalDataset(VNMEDICAL_DIR, processor, split="val")
        print(f"{INFO} Train: {len(ds_train)} samples | Val: {len(ds_val)} samples")
        assert len(ds_train) > 0, "Train dataset rỗng!"
        print(f"{PASS} Khởi tạo OK")

        sample = ds_train[0]
        check_sample(sample)
        print(f"{PASS} __getitem__[0] OK  | pixel_values: {sample['pixel_values'].shape}")

        sample_last = ds_train[len(ds_train) - 1]
        check_sample(sample_last)
        print(f"{PASS} __getitem__[last] OK")

        batch = test_collate([ds_train[i] for i in range(min(4, len(ds_train)))])
        print(f"{PASS} collate_fn OK  | batch pixel_values: {batch['pixel_values'].shape}")

    except Exception as e:
        print(f"{FAIL} VNMedical: {e}")
        traceback.print_exc()
        ok = False

    return ok


# ---------------------------------------------------------------------------
# Test MIMIC-CXR
# ---------------------------------------------------------------------------

def test_mimic(processor, skip=False):
    section("3. MIMICCXRDataset")
    if skip:
        print(f"{SKIP} Bỏ qua theo --skip-mimic")
        return True

    import os
    if not os.path.exists(MIMIC_JSON):
        print(f"{SKIP} File JSON không tồn tại: {MIMIC_JSON}")
        return True

    from med_cxr_dataset import MIMICCXRDataset

    ok = True
    try:
        ds_train = MIMICCXRDataset(
            MIMIC_JSON, MIMIC_IMG_ROOT, processor,
            reports_root=None, split="train",
        )
        ds_val = MIMICCXRDataset(
            MIMIC_JSON, MIMIC_IMG_ROOT, processor,
            reports_root=None, split="validate",
        )
        print(f"{INFO} Train: {len(ds_train)} samples | Val: {len(ds_val)} samples")
        print(f"{PASS} Khởi tạo OK")

        if len(ds_train) == 0:
            print(f"{SKIP} Train dataset rỗng – kiểm tra lại images_root và cấu trúc thư mục")
        else:
            sample = ds_train[0]
            check_sample(sample)
            print(f"{PASS} __getitem__[0] OK  | pixel_values: {sample['pixel_values'].shape}")

            sample_last = ds_train[len(ds_train) - 1]
            check_sample(sample_last)
            print(f"{PASS} __getitem__[last] OK")

            batch = test_collate([ds_train[i] for i in range(min(4, len(ds_train)))])
            print(f"{PASS} collate_fn OK  | batch pixel_values: {batch['pixel_values'].shape}")

    except Exception as e:
        print(f"{FAIL} MIMIC-CXR: {e}")
        traceback.print_exc()
        ok = False

    return ok


# ---------------------------------------------------------------------------
# Test build_datasets()
# ---------------------------------------------------------------------------

def test_build_datasets(processor, skip_indiana, skip_vnmedical, skip_mimic):
    section("4. build_datasets() tổng hợp")
    from med_cxr_dataset import build_datasets

    ok = True
    try:
        train_ds, val_ds = build_datasets(
            processor,
            use_indiana=not skip_indiana,
            use_vnmedical=not skip_vnmedical,
            use_mimic=not skip_mimic,
        )
        print(f"{INFO} Total train: {len(train_ds)} | Total val: {len(val_ds)}")
        assert len(train_ds) > 0
        print(f"{PASS} build_datasets() OK")

        # Lấy 1 sample từ train và val để đảm bảo không lỗi
        check_sample(train_ds[0])
        check_sample(val_ds[0])
        print(f"{PASS} Sample từ ConcatDataset OK")

    except RuntimeError as e:
        # RuntimeError "Không có dataset nào" → chấp nhận nếu tất cả bị skip
        print(f"{SKIP} build_datasets() raise RuntimeError (có thể do tất cả dataset bị bỏ qua): {e}")
    except Exception as e:
        print(f"{FAIL} build_datasets(): {e}")
        traceback.print_exc()
        ok = False

    return ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Test med_cxr_dataset.py")
    parser.add_argument("--skip-indiana",   action="store_true", help="Bỏ qua test Indiana")
    parser.add_argument("--skip-vnmedical", action="store_true", help="Bỏ qua test VNMedical")
    parser.add_argument("--skip-mimic",     action="store_true", help="Bỏ qua test MIMIC-CXR")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  med_cxr_dataset.py — Test Suite")
    print("="*60)
    print(f"  PyTorch  : {torch.__version__}")
    print(f"  Python   : {sys.version.split()[0]}")
    print(f"  Processor: FakeProcessor (mock, không load model thật)")

    processor = FakeProcessor()

    results = {
        "Indiana"       : test_indiana(processor,   skip=args.skip_indiana),
        "VNMedical"     : test_vnmedical(processor, skip=args.skip_vnmedical),
        "MIMIC-CXR"     : test_mimic(processor,     skip=args.skip_mimic),
        "build_datasets": test_build_datasets(
            processor,
            skip_indiana=args.skip_indiana,
            skip_vnmedical=args.skip_vnmedical,
            skip_mimic=args.skip_mimic,
        ),
    }

    section("Kết quả tổng hợp")
    all_ok = True
    for name, ok in results.items():
        status = PASS if ok else FAIL
        print(f"  {status} {name}")
        if not ok:
            all_ok = False

    print()
    if all_ok:
        print("\033[92mTất cả test PASS ✓\033[0m\n")
        sys.exit(0)
    else:
        print("\033[91mMột số test FAIL ✗ — kiểm tra lại phía trên\033[0m\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
