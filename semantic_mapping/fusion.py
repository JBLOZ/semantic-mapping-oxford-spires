"""Mapa semántico global por voxels con votación ponderada de etiquetas y propagación a voxels no observados."""
from __future__ import annotations

import numpy as np

from .labels import NUM_CLASSES, SKY, UNLABELED

_OFF = 1 << 20  # índices de voxel en [-2^20, 2^20) -> ±100 km con voxels de 10 cm


def voxel_keys(pts: np.ndarray, size: float) -> np.ndarray:
    ijk = np.floor(pts / size).astype(np.int64) + _OFF
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def keys_to_centers(keys: np.ndarray, size: float) -> np.ndarray:
    i = (keys >> 42) & 0x1FFFFF
    j = (keys >> 21) & 0x1FFFFF
    k = keys & 0x1FFFFF
    return (np.stack([i, j, k], 1) - _OFF + 0.5) * size


def voxel_downsample(pts: np.ndarray, size: float, *extra):
    """Submuestreo: un punto (el primero) por voxel. Devuelve pts y los arrays extra filtrados."""
    if size <= 0 or len(pts) == 0:
        return (pts, *extra)
    _, first = np.unique(voxel_keys(pts, size), return_index=True)
    return (pts[first], *[e[first] for e in extra])


class SemanticVoxelMap:
    def __init__(self, voxel_size=0.1, consolidate_every=25):
        self.vs = voxel_size
        self.every = consolidate_every
        # geometría: todos los puntos (con o sin etiqueta)
        self._gk, self._gsum, self._gcnt = [], [], []
        self.geo_keys = np.zeros(0, np.int64)
        self.geo_sum = np.zeros((0, 3))
        self.geo_cnt = np.zeros(0, np.int64)
        # semántica: votos (voxel, clase) -> peso
        self._sk, self._sl, self._sw = [], [], []
        self.sem_keys = np.zeros(0, np.int64)
        self.sem_lbl = np.zeros(0, np.uint8)
        self.sem_w = np.zeros(0, np.float64)
        self.n_scans = 0

    # ------------------------------------------------------------------ inserción
    def add_scan(self, pts_world: np.ndarray, labels: np.ndarray, weights: np.ndarray):
        """labels = 0 para puntos sin observación semántica (sólo aportan geometría)."""
        keys = voxel_keys(pts_world, self.vs)
        self._gk.append(keys)
        self._gsum.append(pts_world)
        sel = (labels != UNLABELED) & (labels != SKY) & (weights > 0)
        self._sk.append(keys[sel])
        self._sl.append(labels[sel].astype(np.uint8))
        self._sw.append(weights[sel].astype(np.float64))
        self.n_scans += 1
        if self.n_scans % self.every == 0:
            self.consolidate()

    def consolidate(self):
        if self._gk:
            k = np.concatenate([self.geo_keys, *self._gk])
            s = np.concatenate([self.geo_sum, *self._gsum])
            c = np.concatenate([self.geo_cnt, *[np.ones(len(x), np.int64) for x in self._gk]])
            uk, inv = np.unique(k, return_inverse=True)
            self.geo_sum = np.zeros((len(uk), 3))
            np.add.at(self.geo_sum, inv, s)
            self.geo_cnt = np.bincount(inv, weights=c, minlength=len(uk)).astype(np.int64)
            self.geo_keys = uk
            self._gk, self._gsum = [], []
        if self._sk:
            k = np.concatenate([self.sem_keys, *self._sk])
            l = np.concatenate([self.sem_lbl, *self._sl])
            w = np.concatenate([self.sem_w, *self._sw])
            # agrupar pares (voxel, clase) y sumar pesos
            order = np.lexsort((l, k))
            k, l, w = k[order], l[order], w[order]
            new = np.ones(len(k), bool)
            new[1:] = (k[1:] != k[:-1]) | (l[1:] != l[:-1])
            grp = np.cumsum(new) - 1
            self.sem_keys, self.sem_lbl = k[new], l[new]
            self.sem_w = np.bincount(grp, weights=w, minlength=int(new.sum()))
            self._sk, self._sl, self._sw = [], [], []

    # ------------------------------------------------------------------ resultado
    def finalize(self, propagate_radius=0.0, k=8):
        """Devuelve dict con xyz (centroides), label, confidence, n_obs y un flag 'propagated'."""
        self.consolidate()
        xyz = self.geo_sum / np.maximum(self.geo_cnt, 1)[:, None]
        n = len(self.geo_keys)
        label = np.zeros(n, np.uint8)
        conf = np.zeros(n, np.float32)
        nobs = np.zeros(n, np.float32)
        if len(self.sem_keys):
            # histograma por voxel
            vidx = np.searchsorted(self.geo_keys, self.sem_keys)
            hist = np.zeros((n, NUM_CLASSES), np.float64)
            np.add.at(hist, (vidx, self.sem_lbl.astype(np.int64)), self.sem_w)
            tot = hist.sum(1)
            seen = tot > 0
            label[seen] = hist[seen].argmax(1)
            conf[seen] = (hist[seen].max(1) / tot[seen]).astype(np.float32)
            nobs[:] = tot
        propagated = np.zeros(n, bool)
        if propagate_radius > 0:
            propagated = self._propagate(xyz, label, conf, propagate_radius, k)
        return {"xyz": xyz, "label": label, "confidence": conf, "n_obs": nobs, "propagated": propagated}

    @staticmethod
    def _propagate(xyz, label, conf, radius, k):
        """Asigna a cada voxel sin etiqueta la clase mayoritaria (ponderada por confianza) de sus k vecinos
        etiquetados dentro de 'radius'. Se itera para que la etiqueta se extienda por superficies contiguas."""
        from scipy.spatial import cKDTree

        propagated = np.zeros(len(xyz), bool)
        for _ in range(3):
            lab = label != UNLABELED
            unl = np.nonzero(~lab)[0]
            if lab.sum() == 0 or len(unl) == 0:
                break
            tree = cKDTree(xyz[lab])
            d, nn = tree.query(xyz[unl], k=k, distance_upper_bound=radius)
            valid = np.isfinite(d)
            if not valid.any():
                break
            src_lab = label[lab]
            src_conf = conf[lab]
            votes = np.zeros((len(unl), NUM_CLASSES))
            rows = np.repeat(np.arange(len(unl)), k).reshape(len(unl), k)
            nn_c = np.where(valid, nn, 0)
            np.add.at(votes, (rows[valid], src_lab[nn_c[valid]].astype(np.int64)), src_conf[nn_c[valid]] + 1e-3)
            has = votes.sum(1) > 0
            new = unl[has]
            label[new] = votes[has].argmax(1)
            conf[new] = 0.5 * votes[has].max(1) / votes[has].sum(1)  # menor confianza por ser propagada
            propagated[new] = True
            if len(new) == 0:
                break
        return propagated
