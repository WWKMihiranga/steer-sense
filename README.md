# 🚗 SteerSense

### An uncertainty-aware deep learning model for self-driving steering - it predicts how to steer *and* knows when it might be wrong.

---

## 🧠 What is this, in one paragraph?

A self-driving car has to decide, many times a second, how far to turn the
steering wheel. **SteerSense** is a deep learning model that looks at a single
photo from a front-facing camera and predicts that steering angle - it learns
to drive by imitating a human, a technique called *behavioral cloning*.

But SteerSense does one thing most steering models do not: **it also reports
how confident it is.** A normal model gives you a number and no warning when
it is guessing. SteerSense gives you a steering angle *and* a confidence
estimate, so the system can tell the difference between "I know this road" and
"I have never seen anything like this - be careful." For a safety-critical
system, knowing when the model is unsure is as important as the prediction
itself.

---

## 👀 See it in action

![SteerSense driving demo](docs/demo_short.gif)

*The road footage plays on the left. On the right, the green wheel turns to
**SteerSense's predicted steering**, the small grey wheel shows what the
**human driver** actually did, and the orange arc is the model's
**uncertainty** - it widens when the model is less sure. The running error
counter shows how closely the two wheels track.*

> This is an **open-loop replay**: the model predicts steering on real recorded
> frames, shown next to the human driver. It is a standard, honest way to
> demonstrate this kind of model. (A live closed-loop simulator was out of
> scope - see *Honest limitations* below.)

---

## ✨ What can it actually do?

| Capability | What it means |
|---|---|
| 🎯 **Predict steering** | Looks at a camera image, outputs the steering angle. |
| 🤔 **Estimate its own confidence** | Reports *how sure* it is, not just the answer. When it says "confident", it is measurably more accurate. |
| 🔍 **Explain its decisions** | Grad-CAM heatmaps show *which part of the road* drove each decision - the model attends to lane edges, not the sky. |
| 📊 **Compare four model designs** | Four architectures benchmarked head-to-head on one fair data split. |
| ⚡ **Run on small hardware** | Compressed to run fast and tiny enough for an in-car computer, not just a datacentre GPU. |

---

## 📈 Results

### Model benchmark - four designs, one fair test

All four models were trained and tested on one identical data split.

| Model | Test MAE ⬇️ | Test R² ⬆️ | Notes |
|-------|-----------:|----------:|-------|
| `nvidia` (baseline) | 0.2570 | 0.0344 | Original design; accurate runs are unstable |
| 🏆 **`nvidia_drop`** | **0.1429** | **0.7444** | Baseline + dropout - winner, and supports confidence estimation |
| `nvidia_bn` | 0.1505 | 0.7186 | Baseline + BatchNorm |
| `mobilenet` | 0.1905 | 0.5163 | Transfer learning from ImageNet |

*MAE = mean absolute error (lower is better). R² = how much of the steering
behaviour the model explains, where 1.0 is perfect.*

**📌 Finding:** the heavily-regularised (`nvidia_bn`) and transfer-learning
(`mobilenet`) models did **not** beat the simple baseline design - with a
modest-sized dataset there was little overfitting for them to fix. The winning
model, `nvidia_drop`, is the baseline architecture with only dropout added: it
stays the most accurate *and* gains the confidence-estimation ability the
project is built around.

### Confidence estimation works

The model runs 30 stochastic passes per image; the spread of its answers is its
uncertainty. Splitting the test set into the half the model was most confident
about and the half it was least confident about:

| Measure | Value |
|---|---|
| Error on the predictions it was **most confident** about | 0.1289 |
| Error on the predictions it was **least confident** about | 0.1590 |

➡️ When SteerSense is unsure, its error is about **19% higher** than when it is
confident. The confidence signal is real and useful - the core goal of the
project.

### Small and fast enough for a real car

The model was converted to TensorFlow Lite and compressed (8-bit quantization).

| Version | Size | Speed (per image) | Test MAE |
|---|---:|---:|---:|
| Original (Keras) | 3019.5 KB | 12.879 ms | 0.1429 |
| TensorFlow Lite (float32) | 991.5 KB | 1.056 ms | 0.1429 |
| **TensorFlow Lite (quantized)** | **258.2 KB** | **0.622 ms** | **0.1428** |

➡️ Quantization made the model about **11.7× smaller** and **~20× faster**,
with the accuracy change being negligible (MAE 0.1429 → 0.1428). Small and
fast enough to run on an onboard car computer.

---

## 🛠️ How it works

1. 📷 **Input** - a single front-facing camera image.
2. ✂️ **Preprocessing** - the image is cropped (sky and car hood removed),
   colour-converted, and resized to a compact fixed size.
3. 🧮 **The model** - a convolutional neural network (CNN) predicts one number:
   the steering angle.
4. 🤔 **Confidence** - *Monte Carlo Dropout* runs the model several times with
   small random changes; agreement means confidence, disagreement means doubt.
5. 🔍 **Explainability** - *Grad-CAM* highlights the image regions behind each
   decision.
6. ⚡ **Optimisation** - the model is converted to TensorFlow Lite and
   compressed for fast, low-memory inference.

---

## 🚀 Quick start

> Requires Python 3.11. Runs on Apple Silicon (M-series) using the GPU.

```bash
# 1. environment
conda create -n steersense python=3.11 -y
conda activate steersense
pip install -r requirements.txt

# 2. get the (free, public) driving dataset
python scripts/download_data.py

# 3. train + compare all four models
python scripts/benchmark.py

# 4. analyse the winning model
python scripts/uncertainty_report.py --model nvidia_drop   # confidence
python scripts/gradcam_report.py     --model nvidia_drop   # explainability
python scripts/optimize.py           --model nvidia_drop   # compression

# 5. render the driving demo
python scripts/make_demo.py --model nvidia_drop --gif      # short clip + GIF
python scripts/make_demo.py --model nvidia_drop --full     # full run
```

All outputs land in `artifacts/<model>/`.

---

## 📁 Repository layout

```
steersense/
├── configs/config.yaml        # every setting in one place
├── src/                       # the library code
│   ├── config.py              # configuration + reproducible seeding
│   ├── data.py                # data loading, balancing, train/val/test split
│   ├── preprocess.py          # image preprocessing + augmentation
│   ├── dataset.py             # efficient input pipeline
│   ├── models.py              # the four model architectures
│   ├── training.py            # shared training routine
│   ├── uncertainty.py         # Monte Carlo Dropout (confidence estimation)
│   ├── explain.py             # Grad-CAM (explainability)
│   └── evaluation.py          # metrics + diagnostic plots
├── scripts/                   # command-line tools
│   ├── download_data.py       # fetch the dataset
│   ├── train.py               # train one model
│   ├── evaluate.py            # evaluate one model
│   ├── benchmark.py           # train + compare all four
│   ├── uncertainty_report.py  # confidence analysis
│   ├── gradcam_report.py      # explainability gallery
│   ├── optimize.py            # compression benchmark
│   └── make_demo.py           # render the driving demo
├── docs/                      # setup guide, roadmap, development log
├── requirements.txt
└── README.md
```

---

## ⚖️ Honest limitations

Stated plainly, because good engineering means knowing the edges of your work:

- **Open-loop, not closed-loop.** SteerSense is evaluated on recorded frames. It
  is *not* tested driving a live car or simulator where its own steering
  changes what it sees next. Closed-loop testing was deliberately out of scope.
- **One track, one simulator.** The data comes from a single simulated driving
  environment. Performance on real roads or other conditions is unverified.
- **Modest confidence correlation.** The confidence signal is directionally
  correct and practically useful (the ~19% accuracy gap above), but the
  per-image correlation between uncertainty and error is modest (about 0.12) -
  expected for this method on a dataset of this size.

---

## 🧰 Tech stack

Python · TensorFlow / Keras · `tf.data` · OpenCV · NumPy · scikit-learn ·
TensorFlow Lite · Matplotlib

---

## 🙏 Credits

Built on a behavioral-cloning tutorial by Bappy Ahmed
(*Complete-Self-Driving-Car*) and substantially rewritten. Model architecture
from NVIDIA's 2016 paper *End to End Learning for Self-Driving Cars*. Confidence
estimation from Gal & Ghahramani, *Dropout as a Bayesian Approximation* (2016).
Explainability from Selvaraju et al., *Grad-CAM* (2017).

---

## 📄 License

Released under the MIT License - see [`LICENSE`](LICENSE).
