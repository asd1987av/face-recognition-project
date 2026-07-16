"""Выравнивание лица по 5 ключевым точкам (задание 1).

    from src.alignment import predict_landmarks, align_face, ARCFACE_TEMPLATE
"""
import numpy as np
import cv2
import torch
from PIL import Image
from skimage import transform as sktf

IN_SIZE = 128
HEATMAP = 32
ALIGN_SIZE = 112

# Канонический шаблон 5 точек ArcFace для лица 112x112.
ARCFACE_TEMPLATE = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041]], dtype="float32")

_MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")
_STD = np.array([0.229, 0.224, 0.225], dtype="float32")


def heatmaps_to_coords(hm):
    """hm: (B,K,H,W) -> (B,K,2) координаты пиков через argmax."""
    B, K, H, W = hm.shape
    idx = hm.view(B, K, -1).argmax(-1)
    ys = (idx // W).float()
    xs = (idx % W).float()
    return torch.stack([xs, ys], -1)


@torch.no_grad()
def predict_landmarks(model, pil_img, device):
    """Возвращает 5 точек (numpy 5x2) в координатах исходной картинки."""
    w, h = pil_img.size
    img = pil_img.convert("RGB").resize((IN_SIZE, IN_SIZE), Image.BILINEAR)
    arr = (np.asarray(img, dtype="float32") / 255.0 - _MEAN) / _STD
    x = torch.from_numpy(arr.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
    pred = model(x)[-1].cpu()
    coords = heatmaps_to_coords(pred)[0].numpy() * (IN_SIZE / HEATMAP)
    coords[:, 0] *= w / IN_SIZE
    coords[:, 1] *= h / IN_SIZE
    return coords


def align_face(pil_img, landmarks, size=ALIGN_SIZE):
    """Similarity transform из landmarks в шаблон ArcFace. Возвращает PIL size x size."""
    # similarity transform (поворот + равномерный масштаб + сдвиг).
    # Функциональный API estimate_transform стабилен между версиями skimage.
    tf = sktf.estimate_transform("similarity", landmarks.astype("float32"), ARCFACE_TEMPLATE)
    M = tf.params[:2]
    src = np.asarray(pil_img.convert("RGB"))
    warped = cv2.warpAffine(src, M, (size, size), borderValue=0)
    return Image.fromarray(warped)
