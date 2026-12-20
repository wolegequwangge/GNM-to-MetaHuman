# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Named retargeting parameters. Distances in the MetaHuman rig frame use mm."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class RetargetSettings:
    # Shared fitting objective and regularizers.
    image_weight: float = 1.15
    neutral_offset_fraction: float = 0.28
    eye_marker_boost: float = 0.65
    lip_marker_boost: float = 0.85
    gaze_weight: float = 20.0
    tongue_weight: float = 0.09
    tongue_exposure_start_mm: float = 1.0
    tongue_exposure_span_mm: float = 8.0
    raw_weight: float = 8.0
    acceleration_weight: float = 2.3
    antagonist_weight: float = 1.5
    contour_weight: float = 0.16
    contour_purse_boost: float = 0.28
    wink_weight: float = 2.5
    wink_target: float = 0.90
    # Geometry-driven triggers, shared across people, no reference to clip time.
    purse_narrowing_start: float = 0.064
    purse_narrowing_span: float = 0.164
    purse_max_gap_mm: float = 15.0
    purse_gap_span_mm: float = 6.0
    puff_inner_scale: float = 0.62
    puff_release_start_mm: float = 0.25
    puff_release_span_mm: float = 1.65
    puff_max_gap_mm: float = 9.0
    puff_gap_span_mm: float = 4.0
    # These are artistic targets, not observed positions or measured controls.
    lower_face_relaxation: float = 0.72
    lip_forward_mm: float = 6.0
    puff_lip_extra_mm: float = 1.6
    cheek_target_mm: float = 5.6
    mouth_cheek_blow: float = 0.74
    mouth_lips_blow: float = 0.24
    puff_blow_extra: float = 0.36
    mouth_lips_purse: float = 0.75
    corner_narrow: float = 0.42
    correction_mix: float = 2.0
    direct_steps: int = 104
    correction_steps: int = 72
    direct_lr: float = 0.052
    correction_lr: float = 0.033


DEFAULTS = RetargetSettings()
# Four-clip comparison: no inferred wink floor, no event-dependent contour
# weight. The only difference in the optional second pass is the oral prior.
SHOWCASE = replace(DEFAULTS, wink_weight=0.0, contour_purse_boost=0.0)
