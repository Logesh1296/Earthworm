# Operating the Earthworm release

## Deployment decision

The Keras checkpoint is the reference for training and held-out evaluation. A LiteRT bundle runs a batch of one on a Linux CPU and can be embedded in an application with a compatible runtime. FastAPI provides an HTTP interface around that same bundle for clients that cannot embed a model. Using both shares one class mapping and one deployed artifact. The local service runs without TensorFlow or the PlantVillage dataset. Mobile-device battery use, latency and delegate support require device-specific measurements.

## Candidate validation

The exporter freezes the inference graph and evaluates three deterministic validation images per class. It requires identical top-1 decisions on this sample and a per-score absolute difference at most 0.01 versus Keras. Conversion, warmup and image preprocessing are excluded from model timings. Each runtime uses two CPU threads for inference and an input batch of one. Archive sizes include different contents. Keras training archives can also contain optimizer state.

Float16 weight conversion was attempted first. One score differed by 0.01160, exceeding the preset threshold, so the exporter rejected the candidate before writing a bundle. Use `--float16` to reproduce that experiment in a fresh directory. The standard export uses float32 weights.

| Warm inference on the WSL CPU | Keras | Float32 LiteRT |
|---|---:|---:|
| Artifact size, bytes | 22,096,285 | 8,958,332 |
| Median latency, ms | 64.01 | 10.99 |
| 95th percentile, ms | 89.53 | 15.43 |

Both models chose the same class on all 45 inputs. Their largest absolute score difference was 0.00000966. These timings describe this laptop with pre-resized inputs. [Benchmark record](../reports/deployment/benchmark.json)

The first HTTP check agreed on all 45 top predictions but exposed a 0.12762 score difference. The serving path used Pillow's JPEG decoder. The revised path uses simplejpeg with fast inverse DCT and full-quality chroma upsampling for JPEG, Pillow for PNG, and half-pixel bilinear resizing for both. The live HTTP check starts with the original image bytes and measures decoding, preprocessing, inference, serialization and loopback transport.

The revised local service matched all 45 top labels. Its largest reported score difference was 0.0000103. Median request latency was 19.01 ms and the 95th percentile was 36.41 ms for sequential requests. [HTTP comparison](../reports/deployment/http.json)

## Start and verify

From the repository root in Ubuntu, activate the serving environment or use its interpreter explicitly.

```bash
EARTHWORM_BUNDLE=models/deployment .venv-api/bin/python -m uvicorn src.crop_disease.api:app --host 127.0.0.1 --port 8000 --workers 1 --limit-concurrency 8
```

A successful health response identifies the loaded model by SHA-256. A missing bundle or an invalid checksum prevents startup. In a separate shell, run the integration check with the training environment. It needs the local validation files and original checkpoint.

```bash
.venv_wsl/bin/python scripts/check_service.py
```

The Linux container packages the serving runtime and reads an externally mounted bundle. A local Docker Desktop smoke test ran it with a read-only filesystem and read-only model mount. The health response returned the expected release digest and an original validation JPEG produced three ranked predictions. Build and run from the project root on a machine with a Linux Docker daemon.

```bash
docker build -t earthworm:1.0 .
docker run --rm --read-only --tmpfs /tmp -p 127.0.0.1:8000:8000 -v "$PWD/models/deployment:/model:ro" earthworm:1.0
```

## Release and rollback

1. Preserve the selected checkpoint, class order, grouped manifest, dataset fingerprint, evaluation JSON and source revision in the release inventory. Save new runs to separate output directories.
2. Build each candidate bundle in a fresh directory and inspect its validation parity, footprint and latency. Review rare-class failures and unsupported input conditions.
3. Start a local instance with the candidate bundle. Verify readiness, a known valid image and request error handling. Check the returned digest against the selected release.
4. To roll back a running service, restart it with `EARTHWORM_BUNDLE` pointing to the previous verified bundle. The default local bind is loopback. Public deployment requires a separate hosting decision, access controls, request limits at the ingress and user approval.

## Monitoring

Successful prediction logs record model identity, elapsed milliseconds, top label and score. Uvicorn access logs provide status codes. For an operated service, aggregate request volume, errors, p50/p95 latency and class frequencies by model version. Investigate sustained changes against a known traffic baseline. A change in the distribution of predictions can justify a review, but measuring accuracy requires labels. Sample reviewed cases with consent before drawing conclusions about field performance.

Model performance targets and an automated retraining policy need representative field data and deployment requirements. Current CI checks the inference contract, input validation, split grouping and training artifact generation on synthetic inputs. Local full-release verification additionally depends on the private data and checkpoint files.

## Local Git publication review

```bash
git status --short
git diff --cached --stat
git diff --cached --check
git ls-files
git remote -v
```

The private engineering record embeds original photos, so it stays in the local workspace. The public-ready tree contains aggregate reports and source. Model bundles can be distributed separately once redistribution terms and the destination are confirmed.
