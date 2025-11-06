# CVAE-Generation-MNIST

## Project Overview
```bash
./
├── config
│   ├── dataset.yaml
│   ├── model.yaml
│   └── system.yaml
├── data
│   ├── MNIST
│   │   └── raw
│   │       ├── t10k-images-idx3-ubyte
│   │       ├── t10k-images-idx3-ubyte.gz
│   │       ├── t10k-labels-idx1-ubyte
│   │       ├── t10k-labels-idx1-ubyte.gz
│   │       ├── train-images-idx3-ubyte
│   │       ├── train-images-idx3-ubyte.gz
│   │       ├── train-labels-idx1-ubyte
│   │       └── train-labels-idx1-ubyte.gz
├── dataloaders
│   ├── __init__.py
│   ├── base.py
│   └── mnist.py
├── logs
├── main.py
├── models
│   ├── __init__.py
│   ├── base.py
│   └── cvae.py
├── results
│   └── checkpoints
├── test.py
├── trainer
│   ├── __init__.py
│   ├── base.py
│   └── cvae.py
└── utils
```

Above is the project structure for a CVAE-based image generation model using the MNIST dataset. I provide the MNIST dataset in the `data/MNIST/raw` directory. The raw dataset can be downloaded from the [MNIST Dataset](http://yann.lecun.com/exdb/mnist/) or loaded from the torchvision library.

## Environment Setup

```bash
pip install -r requirements.txt
```

* python >= 3.10
* torch==2.1.2+cu118
* numpy==1.26.4
* pandas==2.3.3
* pyyaml


## Usage
To train the model, run:
    
```bash
python main.py --mode train --gpu 0
```

To test the model, run:

```bash
python main.py --mode test --gpu 0 --pretrained True
```

To infer random digits, run:

```bash
python main.py --mode inference --gpu 0 --pretrained True
```
