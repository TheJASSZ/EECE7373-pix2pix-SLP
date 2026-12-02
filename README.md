# Generating new views of an object from one photo

This project trains a pix2pix-style conditional GAN that takes one photo of a toy and a camera change and outputs a photo of the same toy after the change. The data is SmallNORB.

One step of camera change is a 20° turn of the turntable, a 5° tilt of the camera, or both. The generator is trained on single steps. A larger turn is made in 20° steps, each applied to the previous output, so a 180° turn takes nine steps. Evaluation uses turns only.

## Models

The code trains and compares four models. They use the same U-Net generator, the same PatchGAN discriminator and the same 25 training toys.

| Model | Key in the code | Loss terms | Steps for a 180° turn |
|---|---|---|---|
| L1 only | `pixel_only` | L1 term | 9 |
| cGAN | `cgan_no_two_turns` | L1 term, adversarial term, cycle-consistency loss | 9 |
| cGAN + composition loss | `viewgan` | all four terms | 9 |
| All-angle model | `upper_bound_all_angles` | all four terms | 1 |

The all-angle model trains on every turn angle and makes any turn in one step. It is compared with the other three models at the same angles.

## Loss terms

For a source photo x, a camera change a, a second change b and the true photo y after change a:

| Term | Formula | Meaning |
|---|---|---|
| L1 term | ‖y − G(x, a)‖₁ | The output must match the true photo. ‖·‖₁ is the mean absolute pixel difference. |
| Adversarial term | hinge loss | The discriminator sees the true photo before a change, the image after it and the change. It learns to tell generated images from true photos. |
| Composition loss | ‖G(G(x, a), b) − G(x, a + b)‖₁ | Two changes in a row must give the same image as their sum in one step. |
| Cycle-consistency loss | ‖G(G(x, a), −a) − x‖₁ | A change followed by its reverse must return the source photo. |

The three L1-type terms have weight 10 and the adversarial term has weight 1. In `viewgan/methods.py` they are `pixel_weight`, `adv_weight`, `two_turns_weight` (composition loss) and `round_trip_weight` (cycle-consistency loss).

The two cGAN models train on sequences of four changes, each starting from the generator's previous output, and the discriminator judges every output in the sequence. The L1 term only compares the first output with a true photo. The generator receives a change as (sin θ, cos θ, tilt / 20°), where θ is the turn angle.

## Data

SmallNORB (LeCun, Huang and Bottou, CVPR 2004) has 96×96 grayscale photos of 50 toys in five categories: four-legged animals, human figures, airplanes, trucks and cars. Each toy is photographed at 18 azimuths (20° apart), 9 elevations (5° apart) and 6 lightings by a stereo camera pair. This project uses the left camera.

The 25 toys of the SmallNORB training file are used for training. The 25 toys of the test file are only used for evaluation. A source photo and its target always share the same lighting.

`prepare_data.py` streams the SmallNORB files from the NYU host and writes one array per toy under `--data-dir`. It also downloads the AlexNet weights that LPIPS needs into `--data-dir`.

## Setup

PyTorch 2.4 or newer and torchvision must already be installed. Install the other packages with:

```
pip install -r requirements.txt
```

## Running

### Full run

```
python prepare_data.py --profile full --data-dir data
python run_all.py --profile full --data-dir data --out-dir runs/full --workers 4
```

- Download size: about 507 MB. SmallNORB is 263 MB and the LPIPS weights are 244 MB.
- Disk space: about 0.7 GB for the data and 0.5 GB for the outputs.
- GPU memory: the cGAN + composition loss model peaks at about 8 GB at batch size 64. Use a GPU with 12 GB or more.
- Time: training and evaluating all four models took 51 minutes on one H200.

Each model trains for 12,000 updates at batch size 64. The all-angle model trains for 24,000 updates.

### Quick check

```
python prepare_data.py --profile smoke --data-dir data
python run_all.py --profile smoke --data-dir data --out-dir runs/smoke --workers 2
```

The smoke profile downloads about 48 MB of SmallNORB (10 toys) and trains each model for 160 updates at batch size 8. It takes about 5 minutes on an 8 GB laptop GPU and checks that every part of the pipeline runs. Its numbers are not meaningful. At the end it prints an estimate of the full run's time on the current GPU. On a GPU with 12 GB or more free, the estimate comes from timing each model at batch size 64.

The two profiles differ only in the settings in `viewgan/profiles.py`.

### Options and resuming

- `--seed N` sets the random seed (default 0).
- `--workers N` sets the number of data-loader workers (default 2).
- `--only MODEL` trains and evaluates one model, using the keys from the table above.

Both scripts can be run again after an interruption. `prepare_data.py` skips toys it has already written. `run_all.py` skips models that have a `metrics.json` and continues an interrupted model from its `ckpt_last.pt`. The checkpoint is written every 1,000 updates and at least every 8 minutes.

## Evaluation

The test set has 500 photos of the 25 training toys (seen toys) and 500 photos of the 25 test toys (unseen toys). Each photo is turned from 20° to 180° in 20° steps, and each output is compared with the true photo at that angle.

- PSNR is the pixel error in decibels. Higher is better.
- SSIM is computed with an 11×11 Gaussian window. Higher is better.
- LPIPS is the distance between AlexNet features of the output and the true photo. Lower is better.
- Same-toy accuracy is the share of outputs that a classifier assigns to the source toy. The classifier is a small CNN trained on real photos of all 50 toys, with one photo in 20 held out to check its accuracy. `run_all.py` trains it before evaluation. It never sees generated images.

## Outputs

```
OUT_DIR/
  <model>/config.json      all settings, including the seed
  <model>/log.txt          training log with losses and steps per second
  <model>/metrics.json     every metric at every angle, for seen and unseen toys
  <model>/ckpt_last.pt     generator, discriminator and optimizer state
  <model>/samples/         true and generated views at 0-180°, and a 360° turntable (PNG and GIF)
  _classifier/             the object classifier
  summary.json             all models in one file
  summary.md               the same as tables
  chain_curves.png         metrics against turn angle for all models
```

`prepare_data.py` also writes `DATA_DIR/smallnorb/first_check_azimuths.png`, which shows one toy at all 18 azimuths.

## Tests

```
python -m pytest tests
```

The tests cover the SmallNORB parser, the camera-change encoding, the training pairs, PSNR and SSIM on worked examples, and resuming training from a checkpoint.

## Code layout

```
prepare_data.py          downloads and prepares the data
run_all.py               trains every model, then evaluates them and writes the summary
viewgan/profiles.py      smoke and full settings
viewgan/methods.py       the four models and their loss weights
viewgan/norb.py          SmallNORB file format
viewgan/prepare.py       streaming download
viewgan/camera.py        camera-change encoding
viewgan/data.py          datasets for training pairs and the classifier
viewgan/models.py        generator, discriminator and object classifier
viewgan/trainer.py       training loop and losses
viewgan/classifier.py    object classifier training
viewgan/evaluate.py      evaluation and sample images
viewgan/metrics.py       PSNR, SSIM and LPIPS
viewgan/report.py        summary.json, summary.md and the curves figure
```

## References

- Isola, Zhu, Zhou and Efros. Image-to-Image Translation with Conditional Adversarial Networks. CVPR 2017.
- LeCun, Huang and Bottou. Learning Methods for Generic Object Recognition with Invariance to Pose and Lighting. CVPR 2004.
- Zhang, Isola, Efros, Shechtman and Wang. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. CVPR 2018.
