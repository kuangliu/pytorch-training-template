# A template to train model using Pytorch

A basic development template built with a modular approach, dividing various tasks of model training into separate packages. This structure allows developers to easily customize, extend, and maintain their workflows while ensuring cleaner organization and reusability of code.

## Features
- ResNet model implementation (customizable)
- CIFAR-10 dataset loader with augmentation
- Configurable training and optimizer settings
- Distributed training support (multi-GPU)
- Checkpointing and metrics utilities
- Modular codebase for easy extension

## Project Structure
```
config/           # Configuration files and default settings
models/           # Model architectures and optimizer construction
utils/            # Utilities for metrics, checkpointing, distributed training, etc.
datasets/         # Dataset and DataLoader implementations
train/            # Training and evaluation loop
scripts/          # Setup scripts
README.md         # Project documentation
```

## Installation
1. Clone the repository:
	```sh
	git clone https://github.com/UsmanAli105/pytorch-training-template.git
	cd pytorch-training-template
	```
2. (Optional) Create and activate a Python virtual environment.
3. Install required Python packages:
	```sh
	pip install torch torchvision fvcore glog
	```

## Usage
1. Configure training parameters in `config/defaults.py`.
2. Run training:
	```sh
	python -m train.train
	```
	- For multi-GPU training, set `NUM_GPUS > 1` in the config.

## Customization
- **Model**: Edit or add new architectures in `models/model.py`.
- **Dataset**: Modify or extend `datasets/example_dataset.py`.
- **Config**: Adjust hyperparameters in `config/defaults.py`.

## Checkpoints
- Checkpoints are saved in the directory specified by `TRAIN.CHECKPOINT_DIR` in the config.

## References
- [SlowFast](https://github.com/facebookresearch/SlowFast) (inspiration)

## License
This project is open source. See the repository for details.
