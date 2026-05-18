import torch.nn.functional as F

def siglip_loss(logits_per_image):
    """
    Hàm chuẩn Sigmoid Loss cho Language-Image Pre-Training.
    """
    batch_size = logits_per_image.shape[0]
    device = logits_per_image.device
    
    # Tạo ma trận mục tiêu (Target Matrix): 
    # - Các cặp đúng (đường chéo) có giá trị 1.
    # - Các cặp sai (phần còn lại) có giá trị 0.
    labels = torch.eye(batch_size, device=device)
    
    # Tính Binary Cross Entropy trên toàn bộ ma trận N x N
    # Hàm này tự động áp dụng Sigmoid lên logits trước khi tính loss
    loss = F.binary_cross_entropy_with_logits(logits_per_image, labels)
    
    return loss