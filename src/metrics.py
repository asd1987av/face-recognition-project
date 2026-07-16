"""Метрики качества распознавания лиц (доп. задание 1: Identification Rate).

    from src.metrics import identification_rate, rank_n_accuracy, cosine_matrix
"""
import numpy as np


def cosine_matrix(probe, gallery):
    """Матрица косинусных сходств (len(probe) x len(gallery)).
    probe, gallery: numpy (N, D). Векторы нормируются внутри."""
    p = probe / (np.linalg.norm(probe, axis=1, keepdims=True) + 1e-9)
    g = gallery / (np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-9)
    return p @ g.T


def rank_n_accuracy(probe_emb, probe_ids, gallery_emb, gallery_ids, n=1):
    """Rank-N identification accuracy (closed-set).

    Для каждого probe-лица берём N ближайших по косинусу галерейных лиц;
    считаем попадание, если среди них есть лицо того же человека.
    """
    sims = cosine_matrix(probe_emb, gallery_emb)
    gallery_ids = np.asarray(gallery_ids)
    probe_ids = np.asarray(probe_ids)
    topn = np.argsort(-sims, axis=1)[:, :n]
    hit = np.array([probe_ids[i] in gallery_ids[topn[i]] for i in range(len(probe_ids))])
    return float(hit.mean())


def identification_rate(probe_emb, probe_ids, gallery_emb, gallery_ids,
                        far_target=0.01, distractor_ids=None):
    """Open-set Identification Rate (DIR/TPIR @ заданном FAR).

    Классическая для Face Recognition метрика. Смысл: probe сравнивается с
    галереей, берётся ближайшее совпадение и его сходство s. Порог tau
    подбирается так, чтобы доля ложных принятий по «чужим» (distractors)
    равнялась far_target. Identification Rate это доля «своих» probe, у
    которых (а) ближайшее совпадение верное И (б) его сходство >= tau.

    Если distractor_ids не заданы, в роли негативов выступают probe, чьего
    человека нет в галерее (стандартный приём при closed-set разбиении).
    """
    probe_ids = np.asarray(probe_ids)
    gallery_ids = np.asarray(gallery_ids)
    sims = cosine_matrix(probe_emb, gallery_emb)

    best_idx = sims.argmax(1)
    best_sim = sims[np.arange(len(probe_ids)), best_idx]
    best_match_id = gallery_ids[best_idx]

    in_gallery = np.isin(probe_ids, gallery_ids)
    genuine = in_gallery                       # probe, чей человек есть в галерее
    impostor = ~in_gallery                     # «чужие» probe (нет в галерее)
    if distractor_ids is not None:
        impostor = np.zeros(len(probe_ids), dtype=bool)  # негативы берём отдельно

    # порог tau по FAR на импосторах
    if impostor.sum() == 0:
        tau = np.quantile(best_sim, 1 - far_target)
    else:
        imp_sims = np.sort(best_sim[impostor])[::-1]
        k = max(1, int(round(far_target * len(imp_sims))))
        tau = imp_sims[min(k - 1, len(imp_sims) - 1)]

    correct = (best_match_id == probe_ids) & (best_sim >= tau) & genuine
    denom = genuine.sum()
    dir_at_far = float(correct.sum() / denom) if denom > 0 else float("nan")
    return {"IR@FAR": dir_at_far, "FAR_target": far_target, "tau": float(tau),
            "n_genuine": int(denom), "n_impostor": int(impostor.sum())}
