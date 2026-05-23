"""
MedCXRDataset - PyTorch Dataset cho 4 bộ dữ liệu CXR (Chest X-Ray):
  1. Indiana (OpenIndiana)  - JSON + PNG images
  2. VNMedical_bv175        - HuggingFace Parquet (image bytes inline)
  3. MIMIC-CXR              - JSON metadata + separate image files + txt reports
  4. Xray175 (BV175)        - JSON metadata + thư mục ảnh DICOM-exported (DX/CR/MG)

Model MedSigLIP_PhoBERT dùng 2 encoder riêng:
  - Vision: google/medsiglip-448  → dùng SiglipImageProcessor
  - Text:   vinai/phobert-base-v2 → dùng PhoBERT AutoTokenizer

Cách dùng:
    from transformers import AutoImageProcessor, AutoTokenizer
    from med_cxr_dataset import build_datasets, UniquePatientBatchSampler, get_patient_ids

    image_processor = AutoImageProcessor.from_pretrained("google/medsiglip-448")
    text_tokenizer  = AutoTokenizer.from_pretrained("vinai/phobert-base-v2")

    train_dataset, val_dataset, test_dataset = build_datasets(image_processor, text_tokenizer)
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



import json
from pathlib import Path
from typing import List, Tuple, Optional, Sequence

from PIL import Image
from torch.utils.data import Dataset


class Xray175Dataset(Dataset):
    """
    Dataset từ file JSON metadata + thư mục ảnh Xray_175.

    JSON là một dict lớn dạng:
        {
            "YeuCauChiTiet_Id | SoVaoVien": {
                "YeuCauChiTiet_Id": int,
                "SoVaoVien": int,
                "TenDichVu": str,
                "MO_TA": str | None,
                "KET_LUAN": str | None,
                "Modalities_DICOM": ["DX"] hoặc ["CR"],
                "split": "train" | "val" | "test"
            },
            ...
        }

    Cấu trúc folder ảnh:
        images_root/
        ├── CR/
        ├── DX/
        │   ├── SoVaoVien_YeuCauChiTiet_Id/
        │   │   ├── Series_1_No_Description/
        │   │   │   ├── image.jpg / image.png / ...
        ├── MG/

    Ví dụ:
        SoVaoVien = 24317559
        YeuCauChiTiet_Id = 34284069
        Modalities_DICOM = ["DX"]

    Dataset sẽ tìm ảnh trong:
        images_root/DX/24317559_34284069/

    Mỗi ảnh tìm được sẽ được ghép với cùng caption từ JSON.
    """

    def __init__(
        self,
        json_path: str,
        images_root: str,
        image_processor,
        text_tokenizer,
        split: str = "train",
        modalities: Optional[Sequence[str]] = None,
        use_ket_luan_only: bool = False,
        use_ten_dich_vu: bool = True,
        max_text_length: int = 256,
        image_exts: Sequence[str] = (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
    ):
        super().__init__()

        self.images_root = Path(images_root)
        self.transform = build_transform(image_processor)
        self.text_tokenizer = text_tokenizer
        self.max_text_length = max_text_length
        self.use_ket_luan_only = use_ket_luan_only
        self.use_ten_dich_vu = use_ten_dich_vu
        self.image_exts = tuple(ext.lower() for ext in image_exts)

        if split not in ("train", "val", "test", "all"):
            raise ValueError(
                f"split phải là 'train'/'val'/'test'/'all', nhận: {split}"
            )
        self.split = split

        self.modalities = None
        if modalities is not None:
            self.modalities = set(m.upper() for m in modalities)

        with open(json_path, "r", encoding="utf-8") as f:
            all_data = json.load(f)

        # samples: list of (img_path, caption, patient_id, meta_key)
        self.samples: List[Tuple[str, str, str, str]] = []

        for meta_key, info in all_data.items():
            # Lọc split
            item_split = info.get("split")
            if self.split != "all" and item_split != self.split:
                continue

            yeu_cau_id = info.get("YeuCauChiTiet_Id")
            so_vao_vien = info.get("SoVaoVien")
            modalities_dicom = info.get("Modalities_DICOM", [])

            if yeu_cau_id is None or so_vao_vien is None:
                continue

            if not modalities_dicom:
                continue

            # Tên folder con theo format bạn nói:
            # SoVaoVien_YeuCauChiTiet_Id
            folder_name = f"{so_vao_vien}_{yeu_cau_id}"

            caption = self._build_caption(info)
            if not caption:
                caption = "X-quang"

            # Dùng SoVaoVien làm patient_id
            # Nếu muốn mỗi request là độc lập, đổi thành:
            # patient_id = f"xray175_{so_vao_vien}_{yeu_cau_id}"
            patient_id = f"xray175_{so_vao_vien}"

            for modality in modalities_dicom:
                modality = str(modality).upper()

                if self.modalities is not None and modality not in self.modalities:
                    continue

                study_dir = self.images_root / modality / folder_name

                if not study_dir.exists():
                    continue

                image_paths = self._find_images(study_dir)

                for img_path in image_paths:
                    self.samples.append(
                        (
                            str(img_path),
                            caption,
                            patient_id,
                            meta_key,
                        )
                    )

        if not self.samples:
            import warnings
            warnings.warn(
                f"Xray175Dataset: không tìm thấy sample nào với split='{split}'. "
                f"Kiểm tra images_root={images_root}, json_path={json_path}, "
                f"modalities={modalities}."
            )

    def _find_images(self, study_dir: Path) -> List[Path]:
        """
        Tìm tất cả ảnh bên trong folder study_dir, bao gồm cả các Series con.
        """
        image_paths = []

        for p in study_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in self.image_exts:
                image_paths.append(p)

        return sorted(image_paths)

    def _build_caption(self, info: dict) -> str:
        """
        Tạo caption từ metadata.

        Nếu use_ket_luan_only=True:
            caption = KET_LUAN

        Nếu use_ket_luan_only=False:
            caption = TenDichVu + MO_TA + KET_LUAN
            hoặc MO_TA + KET_LUAN nếu use_ten_dich_vu=False
        """
        ten_dich_vu = (info.get("TenDichVu") or "").strip()
        mo_ta = (info.get("MO_TA") or "").strip()
        ket_luan = (info.get("KET_LUAN") or "").strip()

        if self.use_ket_luan_only:
            return ket_luan

        parts = ["Đây là một ảnh chụp X-quang.",]
        if self.use_ten_dich_vu and ten_dich_vu:
            parts.append(ten_dich_vu)

        if mo_ta:
            parts.append(mo_ta)

        if ket_luan:
            parts.append(ket_luan)

        return " ".join(parts).strip()

    @property
    def patient_ids(self) -> List[str]:
        """
        Trả về patient_id tương ứng với từng sample.
        """
        return [s[2] for s in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, caption, patient_id, meta_key = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        pixel_values = self.transform(image)

        caption = caption or "X-quang"
        tokens = _tokenize(
            self.text_tokenizer,
            caption,
            self.max_text_length,
        )

        return {
            "pixel_values": pixel_values,
            "input_ids": tokens["input_ids"].squeeze(0),
            "attention_mask": tokens["attention_mask"].squeeze(0),
            "patient_id": patient_id,
        }
# ---------------------------------------------------------------------------
# 1. Indiana Dataset
# ---------------------------------------------------------------------------

class IndianaDataset(Dataset):
    """
    Dataset từ file indiana_dataset_vietnamese.json.
    1 report → nhiều cặp (image, caption) tương ứng với TẤT CẢ các ảnh (view) của patient/study đó.

    Split logic (giống GPT script, seed=42):
        - Shuffle danh sách record indices với `random.Random(seed)`
        - Chia theo tỉ lệ val_ratio / test_ratio ở CẤP ĐỘ RECORD (không phải sample)
        → Đảm bảo cùng 1 bệnh nhân không xuất hiện ở cả train lẫn val/test.

    Args:
        json_path:       đường dẫn tới indiana_dataset_vietnamese.json
        images_dir:      thư mục chứa ảnh PNG
        image_processor: SiglipImageProcessor (từ google/medsiglip-448)
        text_tokenizer:  AutoTokenizer (từ vinai/phobert-base-v2)
        split:           "train" | "val" | "test" | "all"
        val_ratio:       tỉ lệ validation (mặc định 10%)
        test_ratio:      tỉ lệ test (mặc định 10%)
        seed:            random seed (mặc định 42 – khớp với GPT script)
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
        test_ratio: float = 0.1,
        seed: int = 42,
        max_text_length: int = 256,
    ):
        super().__init__()
        self.images_dir      = Path(images_dir)
        self.transform       = build_transform(image_processor)
        self.text_tokenizer  = text_tokenizer
        self.max_text_length = max_text_length

        if split not in ("train", "val", "test", "all"):
            raise ValueError(f"split phải là 'train'/'val'/'test'/'all', nhận: {split}")

        with open(json_path, "r", encoding="utf-8") as f:
            records = json.load(f)

        n_total = len(records)

        # --- Shuffle danh sách record indices (1-based) theo seed ---
        # Khớp chính xác với logic trong GPT script:
        #   my_list = list(range(1, N+1)); random.seed(42); random.shuffle(my_list)
        rng = random.Random(seed)
        shuffled_1based = list(range(1, n_total + 1))   # [1, 2, ..., N]
        rng.shuffle(shuffled_1based)

        # Chia theo tỉ lệ
        n_val  = max(1, int(n_total * val_ratio))
        n_test = max(1, int(n_total * test_ratio))
        n_train = n_total - n_val - n_test

        train_set = set(shuffled_1based[:n_train])
        val_set   = set(shuffled_1based[n_train : n_train + n_val])
        test_set  = set(shuffled_1based[n_train + n_val :])

        if split == "train":
            allowed = train_set
        elif split == "val":
            allowed = val_set
        elif split == "test":
            allowed = test_set
        else:           # "all"
            allowed = None

        # --- Xây dựng danh sách sample từ các record được phép ---
        # patient_id = record uid hoặc index (mỗi record = 1 bệnh nhân)
        self.samples: List[Tuple[str, str, str]] = []

        for rec_idx, rec in enumerate(records):
            one_based = rec_idx + 1   # khớp với my_list trong GPT script
            if allowed is not None and one_based not in allowed:
                continue

            # 1. Ghép caption từ findings_vi và impression_vi
            parts = []
            if rec.get("findings_vi"):
                parts.append(rec["findings_vi"].strip())
            if rec.get("impression_vi"):
                parts.append(rec["impression_vi"].strip())

            caption = " ".join(parts).strip()
            if not caption:
                continue

            patient_id = f"indiana_{rec.get('uid', rec_idx)}"

            # 2. Lấy TẤT CẢ các ảnh (không phân biệt Frontal hay Lateral)
            for img_info in rec.get("images", []):
                img_path = self.images_dir / img_info["filename"]
                if img_path.exists():
                    self.samples.append((str(img_path), caption, patient_id))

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
    indiana_json:      str  = "/home/user01/aiotlab/kienpt/chest-xrays-indiana-university/indiana_dataset_vietnamese.json",
    indiana_img_dir:   str  = "/home/user01/aiotlab/kienpt/chest-xrays-indiana-university/versions/2/images/images_normalized",
    # VNMedical
    vnmedical_dir:     str  = "/home/user01/aiotlab/kienpt/VNMedical_bv175/data",
    # MIMIC-CXR
    mimic_json:        str  = "/home/user01/aiotlab/thaind/mimic_cxr_data.json",
    mimic_img_root:    str  = "/home/user01/aiotlab/thaind/MIMIC-CXR-JPG/mimic-cxr-jpg-2.1.0.physionet.org/files",
    mimic_rpt_root:    str  = "/home/user01/aiotlab/kienpt/vietnamese_files_gg_translate",
    # Xray175 (BV175)
    xray175_json:      str  = "/home/user01/aiotlab/kienpt/split_data_xray_ver2.json",
    xray175_img_root:  str  = "/home/user01/aiotlab/thaind/Data-xray-175",
    # Config
    val_ratio:         float = 0.1,
    seed:              int   = 42,
    max_text_length:   int   = 256,
    use_mimic:         bool  = True,
    use_indiana:       bool  = True,
    use_vnmedical:     bool  = True,
    use_xray175:       bool  = True,
    # Xray175 tuning options
    xray175_use_ket_luan_only: bool = False,
    xray175_use_ten_dich_vu:   bool = True,
) -> Tuple[ConcatDataset, ConcatDataset, Optional[ConcatDataset]]:
    """
    Tạo train_dataset, val_dataset, và test_dataset từ 4 nguồn dữ liệu.

    Args:
        image_processor: SiglipImageProcessor.from_pretrained("google/medsiglip-448")
        text_tokenizer:  AutoTokenizer.from_pretrained("vinai/phobert-base-v2")
        use_xray175:     Bật/tắt Xray175Dataset (BV175)
        xray175_json:    Đường dẫn tới split_data_xray_ver2.json
        xray175_img_root: Thư mục gốc chứa ảnh DX/CR/MG (Data-xray-175)
        xray175_use_ket_luan_only: Nếu True chỉ dùng KET_LUAN làm caption
        xray175_use_ten_dich_vu:   Nếu True thêm TenDichVu vào đầu caption

    Returns:
        (train_dataset, val_dataset, test_dataset)
        test_dataset có thể là None nếu không có dataset nào hỗ trợ split test.
    """
    train_parts, val_parts, test_parts = [], [], []

    # --- Indiana ---
    if use_indiana and os.path.exists(indiana_json):
        print("[build_datasets] Loading Indiana dataset...")
        kw = dict(
            image_processor=image_processor,
            text_tokenizer=text_tokenizer,
            val_ratio=val_ratio,
            test_ratio=val_ratio,   # dùng cùng tỉ lệ test = val_ratio (mặc định 10%)
            seed=seed,
            max_text_length=max_text_length,
        )
        indiana_train = IndianaDataset(indiana_json, indiana_img_dir, split="train", **kw)
        indiana_val   = IndianaDataset(indiana_json, indiana_img_dir, split="val",   **kw)
        indiana_test  = IndianaDataset(indiana_json, indiana_img_dir, split="test",  **kw)
        print(
            f"  Indiana: {len(indiana_train)} train, "
            f"{len(indiana_val)} val, {len(indiana_test)} test"
        )
        train_parts.append(indiana_train)
        val_parts.append(indiana_val)
        if len(indiana_test) > 0:
            test_parts.append(indiana_test)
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

    # --- Xray175 (BV175) ---
    if use_xray175 and os.path.exists(xray175_json) and os.path.exists(xray175_img_root):
        print("[build_datasets] Loading Xray175 dataset...")
        kw175 = dict(
            image_processor=image_processor,
            text_tokenizer=text_tokenizer,
            max_text_length=max_text_length,
            use_ket_luan_only=xray175_use_ket_luan_only,
            use_ten_dich_vu=xray175_use_ten_dich_vu,
        )
        xray175_train = Xray175Dataset(xray175_json, xray175_img_root, split="train", **kw175)
        xray175_val   = Xray175Dataset(xray175_json, xray175_img_root, split="val",   **kw175)
        xray175_test  = Xray175Dataset(xray175_json, xray175_img_root, split="test",  **kw175)
        print(
            f"  Xray175: {len(xray175_train)} train, "
            f"{len(xray175_val)} val, {len(xray175_test)} test"
        )
        if len(xray175_train) > 0:
            train_parts.append(xray175_train)
        if len(xray175_val) > 0:
            val_parts.append(xray175_val)
        if len(xray175_test) > 0:
            test_parts.append(xray175_test)
    elif use_xray175:
        missing = [p for p in [xray175_json, xray175_img_root] if not os.path.exists(p)]
        print(f"[build_datasets] Cảnh báo: không tìm thấy {missing}, bỏ qua Xray175.")

    if not train_parts:
        raise RuntimeError("Không có dataset nào được load thành công!")

    train_dataset = ConcatDataset(train_parts)
    val_dataset   = ConcatDataset(val_parts) if val_parts else train_parts[0]
    test_dataset  = ConcatDataset(test_parts) if test_parts else None

    print(
        f"[build_datasets] Tổng: {len(train_dataset)} train, "
        f"{len(val_dataset)} val"
        + (f", {len(test_dataset)} test" if test_dataset else ", 0 test")
    )
    return train_dataset, val_dataset, test_dataset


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