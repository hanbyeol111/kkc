"""360° 파노라마(equirectangular) → 원하는 화각의 일반(직선 원근) 사진.

화각 학습 데이터용: 같은 방에서 화각·방향만 바꾼 사진을 정답(화각)과 함께 원하는 만큼 만든다.
"""
import numpy as np


def equirect_to_persp(pano: np.ndarray, fov_deg: float, yaw_deg: float = 0, pitch_deg: float = 0,
                      w: int = 640, h: int = 480) -> np.ndarray:
    """pano (H, W, C) → (h, w, C). fov_deg = 수평 화각, yaw = 오른쪽(+) 회전, pitch = 위(+) 회전. 양선형 보간."""
    H, W = pano.shape[:2]
    f = (w / 2) / np.tan(np.radians(fov_deg) / 2)
    x, y = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
    d = np.stack([x, -y, np.full_like(x, f, dtype=float)], -1)  # 카메라 좌표: x 오른쪽, y 위, z 앞
    p, t = np.radians(pitch_deg), np.radians(yaw_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])  # 위로 들기
    ry = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])  # 오른쪽으로 돌기
    d = d @ rx.T @ ry.T
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(d[..., 1] / np.linalg.norm(d, axis=-1))
    u = (lon / (2 * np.pi) + 0.5) * W - 0.5  # 화소 중심 기준 좌표
    v = (0.5 - lat / np.pi) * H - 0.5
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    du, dv = (u - u0)[..., None], (v - v0)[..., None]
    v0c, v1c = np.clip(v0, 0, H - 1), np.clip(v0 + 1, 0, H - 1)
    u0w, u1w = u0 % W, (u0 + 1) % W  # 경도는 한 바퀴 이어진다
    top = pano[v0c, u0w] * (1 - du) + pano[v0c, u1w] * du
    bot = pano[v1c, u0w] * (1 - du) + pano[v1c, u1w] * du
    return top * (1 - dv) + bot * dv
