"""Модели пайплайна распознавания лиц.

Здесь собраны все переиспользуемые нейросетевые компоненты, чтобы
ноутбуки 3 и 4 не дублировали код, а импортировали готовые классы:

    from src.models import StackedHourglass, FaceBackbone, ArcMarginProduct

Реализации полностью совпадают с теми, что выведены и обучены
в ноутбуках 01 (Stacked Hourglass) и 02 (FaceBackbone, ArcFace).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

N_PTS = 5
EMB_DIM = 512


# --------------------------------------------------------------------------
# Stacked Hourglass Network (детекция ключевых точек, задание 1)
# --------------------------------------------------------------------------
class Residual(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin);       self.c1 = nn.Conv2d(cin, cout // 2, 1)
        self.bn2 = nn.BatchNorm2d(cout // 2); self.c2 = nn.Conv2d(cout // 2, cout // 2, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(cout // 2); self.c3 = nn.Conv2d(cout // 2, cout, 1)
        self.skip = None if cin == cout else nn.Conv2d(cin, cout, 1)

    def forward(self, x):
        r = x if self.skip is None else self.skip(x)
        out = self.c1(F.relu(self.bn1(x)))
        out = self.c2(F.relu(self.bn2(out)))
        out = self.c3(F.relu(self.bn3(out)))
        return out + r


class Hourglass(nn.Module):
    def __init__(self, depth, feats):
        super().__init__()
        self.depth = depth
        self.up = Residual(feats, feats)
        self.pool = nn.MaxPool2d(2, 2)
        self.low1 = Residual(feats, feats)
        self.low2 = Hourglass(depth - 1, feats) if depth > 1 else Residual(feats, feats)
        self.low3 = Residual(feats, feats)

    def forward(self, x):
        up = self.up(x)
        low = self.pool(x)
        low = self.low1(low); low = self.low2(low); low = self.low3(low)
        low = F.interpolate(low, scale_factor=2, mode="nearest")
        return up + low


class StackedHourglass(nn.Module):
    def __init__(self, n_stacks=2, feats=128, n_pts=N_PTS):
        super().__init__()
        self.n_stacks = n_stacks
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3), nn.BatchNorm2d(64), nn.ReLU(True),
            Residual(64, feats), nn.MaxPool2d(2, 2), Residual(feats, feats),
        )
        self.hgs = nn.ModuleList([Hourglass(4, feats) for _ in range(n_stacks)])
        # lin-слой (conv + BN + ReLU) перед головой. Без него масштаб признаков
        # после сложений up+low разъезжается, голова стартует с шума ~30 и сеть не учится.
        self.after = nn.ModuleList([
            nn.Sequential(Residual(feats, feats), nn.Conv2d(feats, feats, 1),
                          nn.BatchNorm2d(feats), nn.ReLU(True))
            for _ in range(n_stacks)])
        self.heads = nn.ModuleList([nn.Conv2d(feats, n_pts, 1) for _ in range(n_stacks)])
        self.merge_feat = nn.ModuleList([nn.Conv2d(feats, feats, 1) for _ in range(n_stacks - 1)])
        self.merge_pred = nn.ModuleList([nn.Conv2d(n_pts, feats, 1) for _ in range(n_stacks - 1)])
        # головы стартуют почти с нуля: первые heatmap пустые, а не шумные
        for h in self.heads:
            nn.init.normal_(h.weight, std=0.001)
            nn.init.constant_(h.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        outputs = []
        for i in range(self.n_stacks):
            feat = self.after[i](self.hgs[i](x))
            pred = self.heads[i](feat)
            outputs.append(pred)
            if i < self.n_stacks - 1:
                x = x + self.merge_feat[i](feat) + self.merge_pred[i](pred)
        return outputs


# --------------------------------------------------------------------------
# Backbone распознавания + голова ArcFace (задание 2)
# --------------------------------------------------------------------------
class FaceBackbone(nn.Module):
    """ResNet-34 (ImageNet) -> эмбеддинг EMB_DIM с BatchNorm."""

    def __init__(self, emb_dim=EMB_DIM, pretrained=True):
        super().__init__()
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet34(weights=weights)
        net.fc = nn.Identity()
        self.backbone = net
        self.embedding = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, emb_dim),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x):
        return self.embedding(self.backbone(x))


class ArcMarginProduct(nn.Module):
    """ArcFace head с аддитивным угловым отступом."""

    def __init__(self, in_features, out_features, s=30.0, m=0.5):
        super().__init__()
        self.s, self.m = s, m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self._set_margin(m)

    def _set_margin(self, m):
        self.m = m
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, emb, label):
        cosine = F.linear(F.normalize(emb), F.normalize(self.weight))
        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(1e-9, 1.0))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine).scatter_(1, label.view(-1, 1), 1.0)
        return (one_hot * phi + (1.0 - one_hot) * cosine) * self.s

    @torch.no_grad()
    def cosine_logits(self, emb):
        return F.linear(F.normalize(emb), F.normalize(self.weight))
