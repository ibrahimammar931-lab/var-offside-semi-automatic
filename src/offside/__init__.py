"""Semi-automated offside pipeline, refactored from the Kaggle notebooks.

Stages (each reads the previous stage's output folder):
  0a  calibration.calib2d   <- calibration01.ipynb
  0b  calibration.calib3d   <- calibration02.ipynb
  1   tracking              <- detection-tracking-fusion2d.ipynb, Part 1
  2   fusion                <- detection-tracking-fusion2d.ipynb, Part 2
  3   live                  <- pass-frames.ipynb
  4   recon3d               <- 3d-reconstruction.ipynb
"""
__version__ = "0.1.0"
