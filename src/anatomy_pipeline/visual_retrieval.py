from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class VisualCandidate:
    """Candidate retrieved by SIFT + Lowe ratio test + RANSAC.

    NOTE: Visual similarity is strictly for candidate retrieval ONLY and must
    NEVER be treated as anatomical proof.
    """

    candidate_path: str
    pdf_filename: str | None
    page_number: int | None
    good_matches: int
    ransac_inliers: int
    inlier_ratio: float
    is_anatomical_proof: bool = False  # Always False by policy


def _load_grayscale_unicode(path: Path, max_dim: int = 1280) -> np.ndarray:
    """Read image supporting Vietnamese/Unicode Windows paths (cv2.imread fails on Unicode paths)."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        raise ValueError(f"Empty image file: {path}")
    img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"OpenCV failed to decode image: {path}")
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest > max_dim:
        scale = max_dim / float(longest)
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return img


class VisualRetriever:
    """Local OpenCV SIFT + Lowe ratio test + RANSAC candidate retriever."""

    def __init__(
        self,
        lowe_ratio: float = 0.75,
        ransac_reproj_threshold: float = 5.0,
        min_good_matches: int = 10,
        nfeatures: int = 1500,
    ) -> None:
        if not (0.0 < lowe_ratio < 1.0):
            raise ValueError("lowe_ratio must be in (0, 1).")
        self.lowe_ratio = lowe_ratio
        self.ransac_reproj_threshold = ransac_reproj_threshold
        self.min_good_matches = min_good_matches
        self.sift = cv2.SIFT_create(nfeatures=nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

    def match_images(self, query_path: Path, candidate_path: Path) -> dict[str, Any]:
        q_img = _load_grayscale_unicode(query_path)
        c_img = _load_grayscale_unicode(candidate_path)
        kp1, des1 = self.sift.detectAndCompute(q_img, None)
        kp2, des2 = self.sift.detectAndCompute(c_img, None)

        if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
            return {
                "good_matches": 0,
                "ransac_inliers": 0,
                "inlier_ratio": 0.0,
                "homography_found": False,
                "is_anatomical_proof": False,
            }

        knn = self.matcher.knnMatch(des1, des2, k=2)
        good = []
        for pair in knn:
            if len(pair) == 2:
                m, n = pair
                if m.distance < self.lowe_ratio * n.distance:
                    good.append(m)

        if len(good) < max(4, self.min_good_matches):
            return {
                "good_matches": len(good),
                "ransac_inliers": 0,
                "inlier_ratio": 0.0,
                "homography_found": False,
                "is_anatomical_proof": False,
            }

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(
            src_pts,
            dst_pts,
            cv2.RANSAC,
            self.ransac_reproj_threshold,
        )
        if homography is None or mask is None:
            return {
                "good_matches": len(good),
                "ransac_inliers": 0,
                "inlier_ratio": 0.0,
                "homography_found": False,
                "is_anatomical_proof": False,
            }

        inliers = int(mask.ravel().sum())
        ratio = round(inliers / float(len(good)), 4)
        return {
            "good_matches": len(good),
            "ransac_inliers": inliers,
            "inlier_ratio": ratio,
            "homography_found": True,
            "is_anatomical_proof": False,  # Policy: NEVER treat similarity as anatomical proof
        }

    def rank_candidates(
        self,
        query_path: Path,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[VisualCandidate]:
        """Rank candidate rendered atlas pages by RANSAC inliers, then good matches.

        Each candidate dict must have 'path' (Path/str) and optionally 'pdf_filename' & 'page_number'.
        """
        scored: list[VisualCandidate] = []
        for cand in candidates:
            cpath = Path(cand["path"])
            if not cpath.is_file():
                continue
            res = self.match_images(query_path, cpath)
            scored.append(
                VisualCandidate(
                    candidate_path=str(cpath),
                    pdf_filename=cand.get("pdf_filename"),
                    page_number=cand.get("page_number"),
                    good_matches=res["good_matches"],
                    ransac_inliers=res["ransac_inliers"],
                    inlier_ratio=res["inlier_ratio"],
                    is_anatomical_proof=False,
                )
            )
        scored.sort(key=lambda c: (c.ransac_inliers, c.good_matches), reverse=True)
        return scored[:top_k]
