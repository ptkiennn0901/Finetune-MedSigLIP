import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoModel


# ---------------------------------------------------------------------------
# Vision Encoder Wrappers
# ---------------------------------------------------------------------------

class MedSigLIPVisionEncoder(nn.Module):
    """
    Wrapper cho vision encoder của google/medsiglip-448.
    Output: pooler_output, shape (B, hidden_size=1152)
    Encoder layers: vision_encoder.encoder.layers  (27 blocks)
    """
    HIDDEN_SIZE = 1152

    def __init__(self):
        super().__init__()
        siglip = AutoModel.from_pretrained("google/medsiglip-448")
        self.vision_encoder = siglip.vision_model
        # Lưu lại để apply_freeze có thể truy cập
        self.encoder_layers = self.vision_encoder.encoder.layers

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Returns image embedding (B, hidden_size)."""
        out = self.vision_encoder(pixel_values=pixel_values)
        return out.pooler_output  # (B, 1152)

    def get_encoder_layers(self):
        """Trả về list các Transformer blocks để dùng khi unfreeze."""
        return self.vision_encoder.encoder.layers

    def get_post_head(self):
        """Trả về head layer (post_layernorm) nếu có."""
        return getattr(self.vision_encoder, "post_layernorm", None)


class MedImageInsightVisionEncoder(nn.Module):
    """
    Wrapper cho vision encoder của lion-ai/MedImageInsights (DaViT backbone).
    Yêu cầu clone repo: git clone https://huggingface.co/lion-ai/MedImageInsights

    model_dir: thư mục chứa các file model đã clone, ví dụ:
        /path/to/MedImageInsights/2024.09.27
    Output: image embedding (B, 1024)
    Encoder layers: vision_encoder.model.visual_encoder.stages  (4 DaViT stages)
    """
    HIDDEN_SIZE = 2048

    def __init__(self, model_dir: str):
        super().__init__()
        model_dir = Path(model_dir)
        # Thêm thư mục cha vào sys.path để import MedImageInsight class
        repo_dir = model_dir.parent
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))

        try:
            from MedImageInsights.medimageinsightmodel import MedImageInsight
        except ImportError as e:
            raise ImportError(
                f"Không thể import MedImageInsight từ {repo_dir}. "
                f"Hãy clone repo trước: "
                f"git clone https://huggingface.co/lion-ai/MedImageInsights\n"
                f"Lỗi gốc: {e}"
            )

        # Khởi tạo và load model
        self._mii = MedImageInsight(
            model_dir=str(model_dir),
            vision_model_name="medimageinsigt-v1.0.0.pt",
            language_model_name="language_model.pth",
        )
        self._mii.load_model()

        # Lấy raw DaViT model để dùng trực tiếp trong forward
        # Cấu trúc: self._mii.model.visual_encoder  (DaViT backbone)
        self.visual_encoder = self._mii.model.image_encoder

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        pixel_values: (B, 3, H, W) - tensor đã được normalize.
        Returns: image embedding (B, 1024).
        """
        # DaViT forward_features → (B, C, H', W') → global avg pool → (B, 1024)
        features = self.visual_encoder.forward_features(pixel_values)
        # Global average pooling nếu output là spatial feature map
        if features.dim() == 4:
            features = features.mean(dim=[2, 3])   # (B, C)
        elif features.dim() == 3:
            features = features.mean(dim=1)         # (B, C)
        return features  # (B, 1024)

    def get_encoder_layers(self):
        """Trả về list các stage của DaViT để dùng khi unfreeze."""
        # DaViT thường có thuộc tính .stages (list of Stage modules)
        if hasattr(self.visual_encoder, "stages"):
            return list(self.visual_encoder.stages)
        # Fallback: flatten children
        return list(self.visual_encoder.children())

    def get_post_head(self):
        """Trả về head/norm layer của DaViT nếu có."""
        return getattr(self.visual_encoder, "norm", None)


# ---------------------------------------------------------------------------
# Main Model
# ---------------------------------------------------------------------------

VISION_ENCODERS = {
    "medsiglip": MedSigLIPVisionEncoder,
    "medimageinsight": MedImageInsightVisionEncoder,
}


class MedVLP_PhoBERT(nn.Module):
    """
    Kiến trúc VLP (Vision-Language Pretraining) với PhoBERT làm text encoder
    và lựa chọn giữa MedSigLIP hoặc MedImageInsight làm vision encoder.

    Args:
        embed_dim: Chiều của không gian embedding chung (mặc định 768).
        vision_encoder: "medsiglip" hoặc "medimageinsight".
        medimageinsight_dir: Đường dẫn đến thư mục model của MedImageInsight
            (bắt buộc khi vision_encoder="medimageinsight").
    """

    def __init__(
        self,
        embed_dim: int = 768,
        vision_encoder: str = "medsiglip",
        medimageinsight_dir: str = None,
    ):
        super().__init__()

        vision_encoder = vision_encoder.lower()
        if vision_encoder not in VISION_ENCODERS:
            raise ValueError(
                f"vision_encoder phải là một trong {list(VISION_ENCODERS.keys())}, "
                f"nhận được: '{vision_encoder}'"
            )

        # ---- Vision Encoder ----
        if vision_encoder == "medimageinsight":
            if not medimageinsight_dir:
                raise ValueError(
                    "--medimageinsight_dir là bắt buộc khi dùng vision_encoder=medimageinsight"
                )
            self.vision_encoder = MedImageInsightVisionEncoder(medimageinsight_dir)
        else:
            self.vision_encoder = MedSigLIPVisionEncoder()

        vision_hidden_size = VISION_ENCODERS[vision_encoder].HIDDEN_SIZE

        # ---- Text Encoder (PhoBERT) ----
        self.text_encoder = AutoModel.from_pretrained("vinai/phobert-base-v2")
        text_hidden_size = self.text_encoder.config.hidden_size  # 768

        # ---- Projection Heads ----
        self.vision_proj = nn.Linear(vision_hidden_size, embed_dim)
        self.text_proj   = nn.Linear(text_hidden_size,   embed_dim)

        # ---- SigLIP temperature & bias ----
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)  # exp ~ 14.28
        self.logit_bias  = nn.Parameter(torch.ones([]) * -10.0)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        # --- Vision branch ---
        image_embeds = self.vision_encoder(pixel_values)      # (B, vision_hidden)
    
        image_embeds = self.vision_proj(image_embeds)          # (B, embed_dim)
        image_embeds = F.normalize(image_embeds, p=2, dim=-1)

        # --- Text branch ---
        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        text_embeds = text_outputs.last_hidden_state[:, 0, :]  # [CLS] token (B, 768)
        text_embeds = self.text_proj(text_embeds)               # (B, embed_dim)
        text_embeds = F.normalize(text_embeds, p=2, dim=-1)

        # --- SigLIP logits ---
        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_embeds @ text_embeds.t() + self.logit_bias
        return logits_per_image  # (B, B)


# ---------------------------------------------------------------------------
# Backward-compatible alias
# ---------------------------------------------------------------------------
# Giữ lại để các script cũ import MedSigLIP_PhoBERT không bị lỗi
class MedSigLIP_PhoBERT(MedVLP_PhoBERT):
    def __init__(self, embed_dim: int = 768):
        super().__init__(embed_dim=embed_dim, vision_encoder="medsiglip")
