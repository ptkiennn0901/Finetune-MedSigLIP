"""
MedCXRDataset - PyTorch Dataset cho 3 bộ dữ liệu CXR (Chest X-Ray):
  1. Indiana (OpenIndiana)  - JSON + PNG images
  2. VNMedical_bv175        - HuggingFace Parquet (image bytes inline)
  3. MIMIC-CXR              - JSON metadata + separate image files + txt reports

Model MedSigLIP_PhoBERT dùng 2 encoder riêng:
  - Vision: google/medsiglip-448  → dùng SiglipImageProcessor
  - Text:   vinai/phobert-base-v2 → dùng PhoBERT AutoTokenizer

Cách dùng:
    from transformers import AutoImageProcessor, AutoTokenizer
    from med_cxr_dataset import build_datasets, UniquePatientBatchSampler, get_patient_ids

    image_processor = AutoImageProcessor.from_pretrained("google/medsiglip-448")
    text_tokenizer  = AutoTokenizer.from_pretrained("vinai/phobert-base-v2")

    train_dataset, val_dataset = build_datasets(image_processor, text_tokenizer)
"""

import io
import json
import os
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset, Sampler
from torchvision.transforms import (
    Compose,
    InterpolationMode,
    Normalize,
    Resize,
    ToTensor,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_transform(image_processor):
    """Tạo torchvision transform từ SiglipImageProcessor."""
    size = image_processor.size["height"]
    mean = image_processor.image_mean
    std  = image_processor.image_std
    return Compose([
        Resize((size, size), interpolation=InterpolationMode.BILINEAR),
        ToTensor(),
        Normalize(mean=mean, std=std),
    ])


def _tokenize(text_tokenizer, text: str, max_length: int = 256) -> Dict:
    """Tokenize văn bản bằng PhoBERT tokenizer."""
    return text_tokenizer(
        text,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        return_tensors="pt",
    )


# ---------------------------------------------------------------------------
# 1. Indiana Dataset
# ---------------------------------------------------------------------------

class IndianaDataset(Dataset):
    """
    Dataset từ file indiana_dataset_vietnamese.json.
    Đã sửa: 1 report sẽ tạo ra nhiều cặp (image, caption) tương ứng với TẤT CẢ các ảnh
    (view) của patient/study đó. Mỗi sample được gắn patient_id để UniquePatientBatchSampler
    đảm bảo không có 2 ảnh cùng bệnh nhân trong 1 batch.

    Args:
        json_path: đường dẫn tới indiana_dataset_vietnamese.json
        images_dir: thư mục chứa ảnh PNG
        image_processor: SiglipImageProcessor (từ google/medsiglip-448)
        text_tokenizer: AutoTokenizer (từ vinai/phobert-base-v2)
        split: "train" | "val" | "all"
        val_ratio: tỉ lệ validation
        seed: random seed
        max_text_length: max token length cho PhoBERT
    """

    def __init__(
        self,
        json_path: str,
        images_dir: str,
        image_processor,
        text_tokenizer,
        split: str = "train",
        val_ratio: float = 0.1,
        seed: int = 42,
        max_text_length: int = 256,
    ):
        super().__init__()
        self.images_dir      = Path(images_dir)
        self.transform       = build_transform(image_processor)
        self.text_tokenizer  = text_tokenizer
        self.max_text_length = max_text_length

        with open(json_path, "r", encoding="utf-8") as f:
            records = json.load(f)

        # samples: list of (img_path, caption, patient_id)
        # patient_id = record uid hoặc index (mỗi record = 1 bệnh nhân)
        samples = []
        for rec_idx, rec in enumerate(records):
            # 1. Ghép nối text từ findings_vi và impression_vi
            parts = []
            if rec.get("findings_vi"):
                parts.append(rec["findings_vi"].strip())
            if rec.get("impression_vi"):
                parts.append(rec["impression_vi"].strip())

            caption = " ".join(parts).strip()

            # Nếu không có text thì bỏ qua study này
            if not caption:
                continue

            # Dùng uid của record (hoặc index) làm patient_id
            patient_id = f"indiana_{rec.get('uid', rec_idx)}"

            # 2. Lấy TẤT CẢ các ảnh (không phân biệt Frontal hay Lateral)
            for img_info in rec.get("images", []):
                img_path = self.images_dir / img_info["filename"]

                # Nếu ảnh tồn tại, thêm vào danh sách mẫu
                if img_path.exists():
                    samples.append((str(img_path), caption, patient_id))

        # 3. Chia tập train/val
        rng = random.Random(seed)
        rng.shuffle(samples)

        n_val = max(1, int(len(samples) * val_ratio))
        if split == "val":
            self.samples = samples[:n_val]
        elif split == "train":
            self.samples = samples[n_val:]
        else:
            self.samples = samples

    @property
    def patient_ids(self) -> List[str]:
        """Trả về list patient_id tương ứng với từng sample."""
        return [s[2] for s in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, caption, patient_id = self.samples[idx]
        image        = Image.open(img_path).convert("RGB")
        pixel_values = self.transform(image)

        tokens = _tokenize(self.text_tokenizer, caption, self.max_text_length)

        return {
            "pixel_values":   pixel_values,
            "input_ids":      tokens["input_ids"].squeeze(0),
            "attention_mask": tokens["attention_mask"].squeeze(0),
            "patient_id":     patient_id,
        }


# ---------------------------------------------------------------------------
# 2. VNMedical_bv175 Dataset (HuggingFace Parquet)
# ---------------------------------------------------------------------------

class VNMedicalDataset(Dataset):
    """
    Dataset từ thư mục VNMedical_bv175/data/ chứa các file Parquet.
    Dùng LAZY LOADING: chỉ đọc metadata lúc init, đọc từng row khi __getitem__
    → tránh OOM khi dataset quá lớn.

    VNMedical không có patient_id rõ ràng → mỗi row được xem là 1 bệnh nhân độc lập
    (tức là không bao giờ bị lọc bởi UniquePatientBatchSampler).

    Schema parquet:
      - image: struct{bytes: binary, path: string}
      - findings: string
      - impressions: string

    Args:
        data_dir: thư mục chứa file .parquet
        image_processor: SiglipImageProcessor
        text_tokenizer: AutoTokenizer (PhoBERT)
        split: "train" | "val" | "test" | "all"
        use_findings_only: chỉ dùng findings
        max_text_length: max token length
    """

    def __init__(
        self,
        data_dir: str,
        image_processor,
        text_tokenizer,
        split: str = "train",
        use_findings_only: bool = False,
        max_text_length: int = 256,
    ):
        super().__init__()
        import pyarrow.parquet as pq

        self.transform       = build_transform(image_processor)
        self.text_tokenizer  = text_tokenizer
        self.max_text_length = max_text_length

        data_dir = Path(data_dir)
        if split == "all":
            pattern = "*.parquet"
        elif split in ("train", "val", "test"):
            pattern = f"{split}-*.parquet"
        else:
            raise ValueError(f"split phải là 'train'/'val'/'test'/'all', nhận: {split}")

        parquet_files = sorted(data_dir.glob(pattern))
        if not parquet_files:
            raise FileNotFoundError(
                f"Không tìm thấy parquet với pattern '{pattern}' trong {data_dir}"
            )

        # --- LAZY LOADING: chỉ đọc metadata (row count), KHÔNG load data vào RAM ---
        # index_map: list of (file_path_str, local_row_index)
        self.index_map: List[Tuple[str, int]] = []
        for pf in parquet_files:
            pf_meta = pq.read_metadata(str(pf))
            n_rows  = pf_meta.num_rows
            self.index_map.extend((str(pf), i) for i in range(n_rows))

        self.use_findings_only = use_findings_only

    @property
    def patient_ids(self) -> List[str]:
        """VNMedical không có patient_id rõ ràng → mỗi row là 1 'bệnh nhân' độc lập."""
        return [f"vnmedical_{i}" for i in range(len(self.index_map))]

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        import pyarrow.parquet as pq
        import io

        file_path, row_idx = self.index_map[idx]

        # Đọc đúng 1 row từ đúng file, chỉ lấy cột cần thiết
        pf   = pq.ParquetFile(file_path)
        meta = pf.metadata
        # Tìm đúng row group chứa row_idx
        row_offset = 0
        for rg in range(meta.num_row_groups):
            rg_rows = meta.row_group(rg).num_rows
            if row_idx < row_offset + rg_rows:
                local = row_idx - row_offset
                table = pf.read_row_group(rg, columns=["image", "findings", "impressions"])
                row   = table.slice(local, 1).to_pydict()
                break
            row_offset += rg_rows

        img_bytes    = row["image"][0]["bytes"]
        image        = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        pixel_values = self.transform(image)

        findings    = (row["findings"][0]    or "").strip()
        impressions = (row["impressions"][0] or "").strip()
        if self.use_findings_only:
            caption = findings
        else:
            caption = " ".join(p for p in [findings, impressions] if p)
        if not caption:
            caption = "Chest X-ray"

        tokens = _tokenize(self.text_tokenizer, caption, self.max_text_length)
        return {
            "pixel_values":   pixel_values,
            "input_ids":      tokens["input_ids"].squeeze(0),
            "attention_mask": tokens["attention_mask"].squeeze(0),
            "patient_id":     f"vnmedical_{idx}",
        }


# ---------------------------------------------------------------------------
# 3. MIMIC-CXR Dataset
# ---------------------------------------------------------------------------

import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from torch.utils.data import Dataset
from PIL import Image

class MIMICCXRDataset(Dataset):
    """
    Dataset từ mimic_cxr_data.json + thư mục ảnh MIMIC-CXR.
    Đã sửa: 1 report sẽ tạo ra nhiều cặp (image, report) tương ứng với TẤT CẢ các ảnh
    (view) của study đó. Dùng subject_id làm patient_id (không phải study_id) vì 1 bệnh
    nhân có thể có nhiều study nhưng cùng chung report chủ đề.
    """

    def __init__(
        self,
        json_path: str,
        images_root: str,
        image_processor,
        text_tokenizer,
        reports_root: Optional[str] = None,
        split: str = "train",
        max_report_length: int = 512,
        max_text_length: int = 256,
    ):
        super().__init__()
        self.images_root       = Path(images_root)
        self.reports_root      = Path(reports_root) if reports_root else Path(images_root)
        self.transform         = build_transform(image_processor)
        self.text_tokenizer    = text_tokenizer
        self.max_report_length = max_report_length
        self.max_text_length   = max_text_length

        with open(json_path, "r", encoding="utf-8") as f:
            all_data = json.load(f)

        # samples: list of (img_path, rpt_path, patient_id)
        # patient_id = "mimic_{subject_id}" (dùng subject_id, không phải study_id)
        self.samples: List[Tuple[str, str, str]] = []

        for study_id, info in all_data.items():
            if split != "all" and info.get("split") != split:
                continue

            subject_id  = info["subject_id"]
            report_path = info.get("report_path", "")
            dicoms      = info.get("dicoms", [])

            # Nếu không có file dicom nào hoặc không có report path thì bỏ qua study này
            if not dicoms or not report_path:
                continue

            # Đường dẫn file text report
            rpt_path = self.reports_root / report_path

            # Nếu file report không tồn tại thì không cần duyệt ảnh nữa
            if not rpt_path.exists():
                continue

            # DUYỆT QUA TẤT CẢ CÁC ẢNH CỦA STUDY NÀY
            for d in dicoms:
                dicom_id = d["dicom_id"]
                prefix   = subject_id[:2]

                img_path = (
                    self.images_root
                    / f"p{prefix}"
                    / f"p{subject_id}"
                    / f"s{study_id}"
                    / f"{dicom_id}.jpg"
                )

                # Nếu ảnh tồn tại, ghép ảnh này với text report và đưa vào samples
                # Dùng subject_id làm patient_id để đảm bảo không có 2 ảnh cùng bệnh nhân
                if img_path.exists():
                    self.samples.append((str(img_path), str(rpt_path), f"mimic_{subject_id}"))

        if not self.samples:
            import warnings
            warnings.warn(
                f"MIMICCXRDataset: không tìm thấy sample nào với split='{split}'. "
                f"Kiểm tra images_root={images_root}."
            )

    @property
    def patient_ids(self) -> List[str]:
        """Trả về list patient_id (subject_id) tương ứng với từng sample."""
        return [s[2] for s in self.samples]

    def _read_report(self, rpt_path: str) -> str:
        try:
            with open(rpt_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read().strip()[: self.max_report_length]
        except Exception:
            return "Chest X-ray"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, rpt_path, patient_id = self.samples[idx]

        image        = Image.open(img_path).convert("RGB")
        pixel_values = self.transform(image)

        caption = self._read_report(rpt_path) or "Chest X-ray"
        tokens  = _tokenize(self.text_tokenizer, caption, self.max_text_length)

        return {
            "pixel_values":   pixel_values,
            "input_ids":      tokens["input_ids"].squeeze(0),
            "attention_mask": tokens["attention_mask"].squeeze(0),
            "patient_id":     patient_id,
        }


# ---------------------------------------------------------------------------
# Factory: build_datasets()
# ---------------------------------------------------------------------------

def build_datasets(
    image_processor,
    text_tokenizer,
    # Indiana
    indiana_json:    str = "/home/user01/aiotlab/kienpt/chest-xrays-indiana-university/indiana_dataset_vietnamese.json",
    indiana_img_dir: str = "/home/user01/aiotlab/kienpt/chest-xrays-indiana-university/versions/2/images/images_normalized",
    # VNMedical
    vnmedical_dir:   str = "/home/user01/aiotlab/kienpt/VNMedical_bv175/data",
    # MIMIC-CXR
    mimic_json:      str = "/home/user01/aiotlab/thaind/mimic_cxr_data.json",
    mimic_img_root:  str = "/home/user01/aiotlab/thaind/MIMIC-CXR-JPG/mimic-cxr-jpg-2.1.0.physionet.org/files",
    mimic_rpt_root:  str = "/home/user01/aiotlab/kienpt/vietnamese_files_gg_translate",
    # Config
    val_ratio:       float = 0.1,
    seed:            int   = 42,
    max_text_length: int   = 256,
    use_mimic:       bool  = True,
    use_indiana:     bool  = True,
    use_vnmedical:   bool  = True,
) -> Tuple[ConcatDataset, ConcatDataset]:
    """
    Tạo train_dataset và val_dataset từ 3 nguồn dữ liệu.

    Args:
        image_processor: SiglipImageProcessor.from_pretrained("google/medsiglip-448")
        text_tokenizer:  AutoTokenizer.from_pretrained("vinai/phobert-base-v2")

    Returns:
        (train_dataset, val_dataset)
    """
    train_parts, val_parts = [], []

    # --- Indiana ---
    if use_indiana and os.path.exists(indiana_json):
        print("[build_datasets] Loading Indiana dataset...")
        kw = dict(image_processor=image_processor, text_tokenizer=text_tokenizer, val_ratio=val_ratio, seed=seed,
                  max_text_length=max_text_length)
        indiana_train = IndianaDataset(indiana_json, indiana_img_dir, split="train", **kw)
        indiana_val   = IndianaDataset(indiana_json, indiana_img_dir, split="val",   **kw)
        print(f"  Indiana: {len(indiana_train)} train, {len(indiana_val)} val")
        train_parts.append(indiana_train)
        val_parts.append(indiana_val)
    elif use_indiana:
        print(f"[build_datasets] Cảnh báo: không tìm thấy {indiana_json}, bỏ qua Indiana.")

    # --- VNMedical ---
    if use_vnmedical and os.path.exists(vnmedical_dir):
        print("[build_datasets] Loading VNMedical dataset...")
        kw = dict(image_processor=image_processor, text_tokenizer=text_tokenizer,
                  max_text_length=max_text_length)
        vn_train = VNMedicalDataset(vnmedical_dir, split="train", **kw)
        vn_val   = VNMedicalDataset(vnmedical_dir, split="val",   **kw)
        print(f"  VNMedical: {len(vn_train)} train, {len(vn_val)} val")
        train_parts.append(vn_train)
        val_parts.append(vn_val)
    elif use_vnmedical:
        print(f"[build_datasets] Cảnh báo: không tìm thấy {vnmedical_dir}, bỏ qua VNMedical.")

    # --- MIMIC-CXR ---
    if use_mimic and os.path.exists(mimic_json):
        print("[build_datasets] Loading MIMIC-CXR dataset...")
        kw = dict(image_processor=image_processor, text_tokenizer=text_tokenizer,
                  reports_root=mimic_rpt_root, max_text_length=max_text_length)
        mimic_train = MIMICCXRDataset(mimic_json, mimic_img_root, split="train",    **kw)
        mimic_val   = MIMICCXRDataset(mimic_json, mimic_img_root, split="validate", **kw)
        print(f"  MIMIC-CXR: {len(mimic_train)} train, {len(mimic_val)} val")
        if mimic_train:
            train_parts.append(mimic_train)
        if mimic_val:
            val_parts.append(mimic_val)
    elif use_mimic:
        print(f"[build_datasets] Cảnh báo: không tìm thấy {mimic_json}, bỏ qua MIMIC-CXR.")

    if not train_parts:
        raise RuntimeError("Không có dataset nào được load thành công!")

    train_dataset = ConcatDataset(train_parts)
    val_dataset   = ConcatDataset(val_parts) if val_parts else train_parts[0]

    print(f"[build_datasets] Tổng: {len(train_dataset)} train, {len(val_dataset)} val")
    return train_dataset, val_dataset


def get_patient_ids(dataset) -> List[str]:
    """
    Lấy list patient_id từ dataset (hỗ trợ ConcatDataset và Dataset thông thường).
    ConcatDataset không tự expose patient_ids, nên ta ghép từ các sub-dataset.
    """
    if isinstance(dataset, ConcatDataset):
        all_ids = []
        for ds in dataset.datasets:
            all_ids.extend(get_patient_ids(ds))
        return all_ids
    elif hasattr(dataset, "patient_ids"):
        return dataset.patient_ids
    else:
        # Fallback: mỗi sample được xem là bệnh nhân khác nhau
        return [f"unknown_{i}" for i in range(len(dataset))]


# ---------------------------------------------------------------------------
# UniquePatientBatchSampler
# ---------------------------------------------------------------------------

class UniquePatientBatchSampler(Sampler):
    """
    Custom BatchSampler đảm bảo mỗi batch KHÔNG chứa 2 ảnh của cùng 1 bệnh nhân.

    Thuật toán (greedy 1-pass):
      1. Đầu mỗi epoch, shuffle toàn bộ danh sách sample indices.
      2. Duyệt tuần tự qua danh sách; với mỗi batch, thêm index vào batch nếu
         patient_id của nó chưa có trong batch. Các index bị bỏ qua được giữ lại
         vào "pending" cho vòng tiếp theo.
      3. Lặp đến khi hết indices.

    Gọi sampler.set_epoch(epoch) trước mỗi epoch để shuffle khác nhau.

    Args:
        patient_ids: list[str] - patient_id tương ứng với từng sample index
                     (len phải bằng len(dataset)).
        batch_size:  số sample mỗi batch.
        drop_last:   bỏ batch cuối nếu không đủ batch_size (khuyên dùng True cho SigLIP).
        seed:        random seed gốc; mỗi epoch dùng seed + epoch.
    """

    def __init__(
        self,
        patient_ids: List[str],
        batch_size: int,
        drop_last: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        self.patient_ids = patient_ids
        self.batch_size  = batch_size
        self.drop_last   = drop_last
        self.seed        = seed
        self.epoch       = 0

        # Ước tính số batch dựa trên tổng số samples (không phải unique patients)
        n = len(patient_ids)
        self._num_batches = n // batch_size
        if not drop_last and n % batch_size != 0:
            self._num_batches += 1

    def set_epoch(self, epoch: int):
        """Gọi trước mỗi epoch để shuffle khác nhau."""
        self.epoch = epoch

    def __len__(self) -> int:
        return self._num_batches

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)

        # Shuffle toàn bộ indices
        indices = list(range(len(self.patient_ids)))
        rng.shuffle(indices)

        pending = indices  # indices chưa được đưa vào batch nào
        while pending:
            batch         = []
            seen_patients = set()
            remaining     = []

            for i, idx in enumerate(pending):
                pid = self.patient_ids[idx]
                if pid not in seen_patients and len(batch) < self.batch_size:
                    batch.append(idx)
                    seen_patients.add(pid)
                    if len(batch) == self.batch_size:
                        remaining.extend(pending[i + 1:])
                        break
                else:
                    remaining.append(idx)

            if len(batch) == self.batch_size:
                yield batch
            elif not self.drop_last and batch:
                yield batch

            # BUG FIX: nếu không xử lý được thêm item nào mới (remaining == pending),
            # tức là toàn bộ pending đều bị conflict patient_id → thoát để tránh vòng lặp vô hạn
            if len(remaining) >= len(pending):
                break

            pending = remaining


# ---------------------------------------------------------------------------
# collate_fn
# ---------------------------------------------------------------------------

def collate_fn(examples):
    """Collate function cho DataLoader. Bỏ trường 'patient_id' (chỉ dùng cho sampler)."""
    pixel_values   = torch.stack([e["pixel_values"]   for e in examples])
    input_ids      = torch.stack([e["input_ids"]       for e in examples])
    attention_mask = torch.stack([e["attention_mask"]  for e in examples])
    return {
            "pixel_values":   pixel_values,
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
        }