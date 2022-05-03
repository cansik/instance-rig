# Project-Rig
3D Human pose auto rigging by using 2d projections and pose detection.

![image](https://user-images.githubusercontent.com/5220162/165348499-e2a2bce5-7ad8-4461-a49d-b4c25184d250.png)
*Figure 1: 3D Keypoint Detection, 3D Joint Prediction, Auto Weight-Painting*

## Installation

```
pip install project-rig
```

### Mac Apple Silicon (M1)
On M1 you may need HDF5 as well:

```
brew install hdf5
export HDF5_DIR="$(brew --prefix hdf5)"
```

And install tensorflow-js and bodypix like this:

```
pip install tensorflow-macos tensorflow-metal
pip install six>=1.12.0,<2 tensorflow_hub
pip install tensorflowjs --no-deps
pip install tfjs-graph-converter --no-deps
pip install tf-bodypix --no-deps
```

## Usage

```
project-rig media/frame0000.obj ./ --debug
```

## About
Copyright (c) 2022 Florian Bruggisser
