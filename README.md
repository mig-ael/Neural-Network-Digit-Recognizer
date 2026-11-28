<h1 align="center">Neural Network Digit Recognizer</h1>

<p align="center">
  A two-layer neural network written from scratch in NumPy that reads handwritten digits.<br>
  No TensorFlow, no PyTorch: forward pass, backpropagation and gradient descent by hand.
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/Python-326C98?style=flat-square&amp;logo=python&amp;logoColor=white"></a>
  <a href="https://numpy.org/"><img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=flat-square&amp;logo=numpy&amp;logoColor=white"></a>
  <a href="https://pandas.pydata.org/"><img alt="pandas" src="https://img.shields.io/badge/pandas-150458?style=flat-square&amp;logo=pandas&amp;logoColor=white"></a>
  <a href="https://matplotlib.org/"><img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square"></a>
  <a href="https://www.kaggle.com/competitions/digit-recognizer"><img alt="Kaggle" src="https://img.shields.io/badge/Kaggle-1F6F8B?style=flat-square&amp;logo=kaggle&amp;logoColor=white"></a>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#the-model">The model</a> ·
  <a href="#the-math">The math</a> ·
  <a href="#run-it">Run it</a> ·
  <a href="#known-limitations">Limitations</a>
</p>

---

## What it is

The goal of this project was to understand what a deep-learning library does under the hood by doing it manually. The network takes a 28×28 grayscale image of a handwritten digit (784 pixel values), passes it through one hidden layer, and outputs a probability for each digit 0 to 9. Every step is written as plain matrix operations in NumPy: weight initialisation, ReLU, softmax, one-hot encoding, the backpropagated gradients, and the parameter updates.

Built by following Samson Zhang's tutorial [*Building a neural network FROM SCRATCH (no Tensorflow/Pytorch, just numpy & math)*](https://www.youtube.com/watch?v=w8yWXqWQYmU), using the Kaggle [Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer) data (a CSV version of MNIST).

## Results

| | Accuracy |
|---|---|
| Training set (41,000 images), last logged at iteration 990 | **87.0%** |
| Held-out dev set (1,000 images, never trained on) | **87.2%** |

Training and dev accuracy are almost identical, so the model is not overfitting. With only 10 hidden units it is underfitting, which the [limitations](#known-limitations) section discusses. These figures come from a single run without a fixed random seed, so a rerun will land slightly differently.

The notebook also displays the first ten training images next to the model's prediction. Nine of the ten were correct; the miss was a 2 read as a 3.

## The model

```
Input  X   784 × m    pixel values scaled to [0, 1]
  │  W1 (10 × 784), b1 (10 × 1)
  ▼
Hidden A1  10 × m     ReLU
  │  W2 (10 × 10),  b2 (10 × 1)
  ▼
Output A2  10 × m     softmax → probability of each digit
```

Each column is one image, so the whole training set goes through the network as a single matrix multiplication per layer (vectorised, no Python loop over images).

| Setting | Value |
|---|---|
| Hidden units | 10 |
| Parameters | 7,960 (784·10 + 10 + 10·10 + 10) |
| Initialisation | Uniform in [−0.5, 0.5] |
| Optimiser | Full-batch gradient descent |
| Learning rate α | 0.10 |
| Iterations | 1,000 |
| Loss | Cross-entropy (implied by the softmax gradient) |
| Data split | Shuffle, first 1,000 rows → dev, remaining 41,000 → train |

## The math

**Forward propagation**

$$Z^{[1]} = W^{[1]}X + b^{[1]}, \qquad A^{[1]} = \mathrm{ReLU}(Z^{[1]}) = \max(0, Z^{[1]})$$

$$Z^{[2]} = W^{[2]}A^{[1]} + b^{[2]}, \qquad A^{[2]} = \mathrm{softmax}(Z^{[2]}), \quad \mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

**Backpropagation.** With one-hot labels $Y$ and cross-entropy loss, the softmax gradient simplifies to prediction minus truth, and the chain rule carries it back through the layers:

$$dZ^{[2]} = A^{[2]} - Y$$

$$dW^{[2]} = \tfrac{1}{m}\, dZ^{[2]} A^{[1]\top}, \qquad db^{[2]} = \tfrac{1}{m}\textstyle\sum dZ^{[2]}$$

$$dZ^{[1]} = W^{[2]\top} dZ^{[2]} \odot \mathrm{ReLU}'(Z^{[1]}), \qquad \mathrm{ReLU}'(z) = [z > 0]$$

$$dW^{[1]} = \tfrac{1}{m}\, dZ^{[1]} X^{\top}, \qquad db^{[1]} = \tfrac{1}{m}\textstyle\sum dZ^{[1]}$$

**Update**

$$W \leftarrow W - \alpha\, dW, \qquad b \leftarrow b - \alpha\, db$$

## Code walkthrough

| Function | What it does |
|---|---|
| `init_params()` | Random weights and biases for both layers |
| `ReLU`, `ReLU_deriv`, `softmax` | Activations and the ReLU derivative used in backprop |
| `forward_prop()` | Computes $Z^{[1]}, A^{[1]}, Z^{[2]}, A^{[2]}$ |
| `one_hot()` | Turns label `7` into the column `[0,0,0,0,0,0,0,1,0,0]` |
| `backward_prop()` | Computes all four gradients |
| `update_params()` | One gradient-descent step |
| `gradient_descent()` | Training loop; prints accuracy every 10 iterations |
| `make_predictions()`, `test_prediction()` | Predicts a digit and plots the image with Matplotlib |

## Run it

The notebook was written on Kaggle, where the data lives at `/kaggle/input/competitions/digit-recognizer/train.csv`.

**On Kaggle:** create a notebook in the [Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer) competition, upload `neural-network-digit-recognizer.ipynb`, and run all cells.

**Locally:**

```bash
git clone https://github.com/mig-ael/Neural-Network-Digit-Recognizer.git
cd Neural-Network-Digit-Recognizer
pip install numpy pandas matplotlib jupyter
jupyter notebook neural-network-digit-recognizer.ipynb
```

Then change the `read_csv` path in the second cell to `train.csv` (included in this repo, 42,000 labelled images, about 77 MB) and skip the first cell, which only lists Kaggle's input folder.

## Repository

```
├── neural-network-digit-recognizer.ipynb   # the network, training run and outputs
└── train.csv                               # Kaggle Digit Recognizer training data (label + 784 pixels per row)
```

## Known limitations

- **Small hidden layer.** Ten hidden units is enough to show the idea but caps accuracy in the high 80s. A wider layer (for example 128 units) or a second hidden layer typically pushes a from-scratch MLP past 95%.
- **Every bias in a layer gets the same update.** `np.sum(dZ)` sums over every unit *and* every example, giving one scalar. Summing per unit, `np.sum(dZ, axis=1, keepdims=True)`, gives each neuron its own bias gradient.
- **Gradients are scaled by the full dataset size.** `backward_prop` divides by the global `m` (42,000) instead of the training-set size `m_train` (41,000). The effect is a learning rate about 2% lower than intended.
- **Softmax is not numerically stabilised.** Subtracting `max(Z)` before `exp` prevents overflow for large logits.
- **No fixed seed.** The shuffle and initialisation change on every run, so results are not exactly reproducible.
- **No test-set submission.** The model is evaluated on a held-out dev split, not on Kaggle's `test.csv`.

## What I'd try next

- Fix the bias gradient and the `m` scaling, then measure the difference
- Widen the hidden layer and add mini-batch gradient descent
- Add a cost curve (loss per iteration) alongside accuracy
- Initialise with He initialisation, which suits ReLU
- Generate a Kaggle submission from `test.csv`
