# Theta for polymer glass-transition temperature

This experiment passes the published fingerprint DNN through Weight Space Labs’ Theta-200M autoencoder. The downstream regressor takes 124 counts, applies two eight-unit ReLU layers and returns one linear Tg prediction in °C. The original extensionless HDF5 checkpoint was saved with Keras 2.4.0 and contains 1,081 trainable parameters. The converter reads it in inference mode, transposes each dense kernel into PyTorch order and copies its bias. [Source checkpoint](../Model/DNN_Fingerprint_model) · [Checkpoint inspection and numerical verification](results/conversion.json)

## Results on the external 32

The original DNN had the lowest error on this set. The raw Theta reconstruction raised MAE by 2.41 °C. Ten weight-only refinement steps reduced relative squared weight error from 0.02592 to 0.00276 and raised external MAE to 48.48 °C. The negative refined R² means its squared prediction error exceeded the error of using the external set’s mean Tg as a constant.

| Frozen regressor | MAE (°C) | RMSE (°C) | R² | Median CPU time for 32 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Original Keras DNN | 27.79 | 42.26 | 0.4720 | 1.2048 |
| Converted PyTorch DNN | 27.79 | 42.26 | 0.4720 | 0.0197 |
| Theta reconstruction | 30.20 | 46.44 | 0.3624 | 0.0197 |
| Theta with weight refinement | 48.48 | 58.43 | −0.0091 | 0.0197 |

All three PyTorch rows execute the same 124–8–8–1 graph. The recorded time covers a batch of prepared fingerprints through the synchronous return of predictions, using 20 warm-ups and 101 timed calls. On this AMD EPYC CPU with two PyTorch threads, the one-time Theta encode took 6.15 s, the initial decode 4.37 s, refinement 94.31 s and the final decode 3.69 s. CUDA was unavailable for this run. [Full metrics and timing percentiles](results/metrics.json) · [Weight losses and stage runtimes](results/reconstruction.json)

The largest absolute Keras–PyTorch difference was 0.0000763 °C on the 637 numerical probes and 0.0000458 °C on the 32 external inputs. Each external score uses the measured Tg in the source file. [Conversion parity and residuals](results/conversion_parity.png) · [Experimental parity plots](results/external_parity.png) · [All 32 predictions](results/external_predictions.csv) · [Saved checkpoints](results/)

## Data and holdout

The paper reports 6,923 experimentally labeled PoLyInfo training polymers in dataset 1. The repository distributes fingerprint metadata derived from that set. It also distributes PI1M structures, 100 feature shards and a million-polymer prediction table with columns `SMILES`, `Lasso` and `DNN`. The row-level PoLyInfo training measurements are absent. The independent experimental targets available here are the 32 Tg measurements in `Data/32_Conjugate_Polymer.txt`. [Paper, datasets and units](https://doi.org/10.1016/j.patter.2021.100225) · [Repository evaluation code](../Polymer_Tg.py)

Conversion uses a zero vector, all 124 single-feature unit vectors and 512 seeded sparse count vectors. Weight reconstruction and the ten prespecified Adam refinement steps use only the source parameters. All downstream weights are saved before the evaluation process reads the test targets. Model choice, training and early stopping use zero external Tg measurements. The final evaluation uses every external record, in source order. A split check can read the external SMILES for exclusion when a separate training file is supplied.

The featurizer counts radius-three Morgan environments, maps their original hash identifiers with the repository’s correlation table and retains the 124 ordered features selected by `Zero_Sum < 6400`. A regression test compares the resulting vectors with 24 distributed PI1M feature rows. [Split and fingerprint code](data.py) · [Regression tests](test_protocol.py)

## Weight-space procedure

The custom LAPE dictionary contains a 512-value vector for each of the six floating-point parameter tensors. Each input string concatenates Theta’s published `LAYER_PROMPT` with `layer_string(exact_key, exact_shape)`. The producer is Qwen3-Embedding-8B at revision `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`. It pools the final non-padding token and L2-normalizes its first 512 channels. The same dictionary conditions encoding, decoding and optimization. The decoder uses the checkpoint’s learned null task description. [LAPE tensors](conditioning/lape.safetensors) · [Regeneration code](generate_lape.py) · [Upstream quickstart](https://github.com/weightspacelabs/theta/blob/main/notebooks/quickstart.ipynb)

The reference run used the original bfloat16 Qwen weights on CPU, loading its 36 transformer blocks one at a time to fit memory. As a separate producer check, an extra prompt for the known store entry `vad_model.cls.weight` of shape `(1, 8)` gave cosine similarity 0.999869 to the published LAPE vector. The extra vector is excluded from the DNN conditioning. The regeneration command below loads the whole producer. Hardware and attention kernels can introduce small numerical differences. The supplied LAPE tensors allow the standard experiment to skip the 8B-model download.

Theta-200M revision `0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5` encodes the regressor into one padded window. Raw reconstruction decodes the posterior mean. Refinement freezes the entire Theta model and runs Adam on the latent tensor with learning rate 0.05. Its loss is the sum of squared errors over actual weight entries divided by the source weight energy. The final step is fixed in advance. Both downstream weights and latents are saved for each variant. Replaying each saved latent checkpoint on CPU reproduced its decoded weights bit for bit. An unlabeled probe also verified a finite, nonzero gradient from the regressor output to the refined latents. [Pretrained model](https://huggingface.co/weightspacelabs/theta-200M/tree/0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5) · [Reconstruction code](reconstruct.py)

## Reproduce

Use Python 3.12 on Linux. From the repository root, create an environment and install the CPU or CUDA build of PyTorch appropriate for the machine. The reference CPU setup is shown below.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r theta_integration/requirements.txt
python -m unittest theta_integration.test_protocol
bash theta_integration/run.sh runs/theta-reproduction
```

On a compatible NVIDIA driver, install the CUDA wheel before the integration requirements. The runner defaults to PyTorch’s detected device. An explicit CUDA request fails if CUDA is unavailable.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
python -m pip install -r theta_integration/requirements.txt
bash theta_integration/run.sh runs/theta-cuda --device cuda
```

Run directories must be new. Each run writes conversion verification, decoded and latent safetensors, the weight-loss trace, stage runtimes, external predictions, metrics and a parity figure. The runner downloads the pinned Theta model files on demand. To reuse a local checkpoint, append `--theta-dir /path/to/theta-200M`. The directory needs `model/config.json`, `model/model.safetensors` and `preprocessing/lape_config.json`. The integration checks the released model’s SHA-256. The large backbone lives outside Git. The converted DNN and the two decoded DNNs are independently usable with `FingerprintDNN` and `safetensors.torch.load_model`.

To regenerate the six conditioning vectors independently on a machine with sufficient memory, run the following command. The normal workflow uses the supplied vectors.

```bash
python -m theta_integration.generate_lape /tmp/polymer-lape.safetensors --device cuda
```

### Optional supervised optimization

A genuine independent training CSV can be supplied using `--train-csv PATH`. It must contain `Smiles`, `experimental_Tg_C` and `measurement_source` with a traceable reference for every measured Tg. Curate the measurement provenance before use. The loader rejects nonfinite targets, missing sources, canonical structure overlap and identical model inputs across the training and external sets. PI1M prediction columns cannot satisfy the schema.

Supervised optimization starts from the weight-refined latents. Each fixed Adam step minimizes full-batch training MSE at learning rate 0.001 through the frozen differentiable decoder and a functional call of the regressor. The full decoded state defines each prediction. The recorded run skips this stage because the repository lacks independent experimental training rows.

```bash
bash theta_integration/run.sh runs/theta-supervised \
  --train-csv /data/independent_measurements.csv --supervised-steps 10
```
