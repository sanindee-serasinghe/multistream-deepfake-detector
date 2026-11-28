# Security policy

## Reporting a vulnerability

Report vulnerabilities privately with GitHub private vulnerability reporting.
Open the **Security** tab of this repository and choose **Report a vulnerability**.

Please do not open a public issue for a security report.

## Supported versions

| Version | Supported |
| --- | --- |
| `main` | Yes |

There are no numbered releases yet. Fixes land on `main`.

## Machine-learning notes

- Load weights only from the official release of this project, and verify the
  published SHA-256 checksums before use. No release has been published yet.
- Load PyTorch checkpoints with `torch.load(..., weights_only=True)`. Prefer
  safetensors when a `.safetensors` file is published.
- This repository must not contain the dataset, model weights, or personal
  data. Do not commit them.
