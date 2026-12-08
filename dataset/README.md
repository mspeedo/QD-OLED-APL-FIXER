# HDR dataset

Commit all seven loose HDRRAWs or `X36_HDRRAW_dataset.zip` to this folder, or publish the original ZIP as a public release asset named `X36_HDRRAW_dataset.zip` in `mspeedo/workbench` under tag `x36-hdr-dataset-v1`. The hosted runner downloads the asset if no local dataset exists and verifies its SHA-256. A push touching dataset/ triggers the parallel workflow; publishing the release in workbench does not trigger it automatically. All captures and metrics are public. Main is untouched.

Dataset release v1 is published; its asset digest matches the pinned SHA-256. Trigger the initial seven-scene evaluation.
