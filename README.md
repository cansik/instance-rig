# Instance-Rig
3D Human pose auto rigging by using 2d projections and pose detection.

![image](https://user-images.githubusercontent.com/5220162/165348499-e2a2bce5-7ad8-4461-a49d-b4c25184d250.png)
*Figure 1: 3D Keypoint Detection, 3D Joint Prediction, Auto Weight-Painting*

## Installation

```
pip install instance-rig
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
instance-rig media/frame0000.obj ./ --debug
```

## Help

```
usage: instance-rig [-h] [--output OUTPUT] [--debug] [--skip-prediction] input

A utility to create rigs out of 3d human models.

positional arguments:
  input              Path to the mesh (*.obj) file.

optional arguments:
  -h, --help         show this help message and exit
  --output OUTPUT    Result file.
  --debug            Shows debug frames and information (default: False)
  --skip-prediction  Try's to skip prediction and use results from pkl
                     (default: False)
```

## About
Copyright (c) 2022 Florian Bruggisser
