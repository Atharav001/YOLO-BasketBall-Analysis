# Technical references and credits

HoopSIght builds on Abdullah Tarek’s basketball analysis project. The links below document the baseline implementation, sample footage, training material, court geometry and jersey classifier used in this repository.

- **Original implementation and demonstration.** Abdullah Tarek’s project provides the baseline for the detector training, sample footage and analysis workflow. [Upstream repository](https://github.com/abdullahtarek/basketball_analysis) · [Video walkthrough](https://youtu.be/xWpP0LjEUng)
- **Detector training.** The three notebooks show how the player and ball detection tasks differ from court-landmark prediction. [Player detection](../training_notebooks/basketball_player_detection_training.ipynb) · [Ball detection](../training_notebooks/basketball_ball_training.ipynb) · [Court landmarks](../training_notebooks/basketball_court_keypoint_training.ipynb)
- **Court geometry.** The repository’s dimensions reference and diagram provide context for converting overhead positions to physical distances. [Court dimensions reference](https://www.thehoopsgeek.com/basketball-court-dimensions/) · [Local reference diagram](../images/basketball-court-dimensions.png)
- **Jersey classification.** The team classifier loads this FashionCLIP checkpoint to compare cropped player images with jersey descriptions. [FashionCLIP model](https://huggingface.co/patrickjohncyh/fashion-clip)
