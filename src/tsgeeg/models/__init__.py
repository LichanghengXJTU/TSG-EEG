"""TSG-EEG model components, with the published 5 x 5 configuration as default."""
from .config import CLIP_LAYERS, WINDOW_SLICES, ModelConfig, TrainConfig
from .grid import GRID_SIZES, GridSpec, grid_for
from .tsg import (Baseline, CorrectionHead, SegmentEEGEncoder, cell_correspondences,
                 corrected_log_posterior, factorized_scores)

__all__ = ["CLIP_LAYERS", "WINDOW_SLICES", "ModelConfig", "TrainConfig", "GRID_SIZES",
           "GridSpec", "grid_for", "Baseline", "CorrectionHead", "SegmentEEGEncoder",
           "cell_correspondences", "corrected_log_posterior", "factorized_scores"]
