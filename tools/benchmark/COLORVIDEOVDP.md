# ColorVideoVDP offline X36 sweep

Install a CUDA PyTorch build suitable for your GPU from https://pytorch.org/get-started/locally/ first, then from tools/benchmark:

    py -m pip install -r requirements-cvvdp.txt
    py sweep_cvvdp.py --device cuda:0 --self-test
    py sweep_cvvdp.py --device cuda:0 "D:\HDR\Cyberpunk 1 - reference.hdrraw" "D:\HDR\Cyberpunk 4 - reference.hdrraw" --out cvvdp_sweep.csv

Supply all seven paths to run the dataset, or use PowerShell:
    
    $images = Get-ChildItem 'D:\HDR' -Filter '*.hdrraw' | ForEach-Object FullName
    py sweep_cvvdp.py @images --out cvvdp_sweep.csv

Default: 7 candidate configurations, gains 1.5/2, proxy radii 8/24 pixels. All frames native resolution. No image upload. CSV is flushed per candidate, JSON records configuration. For a quick first run use --gains 1.5 --sigmas 8 --candidates Off Fast Original Balanced. CPU is supported with --device cpu --threads 4, but full-resolution inference can be slow. The display model defaults to 34 inches, 0.75 m viewing distance, 1300 cd/m² peak, 10 lux; adjust with flags. It is not the measured X36 APL-dependent response.

Higher JOD means closer to the selected reference, NOT necessarily preferred detail recovery. The two proxy references retain boosted broad luminance, restore source contrast in the compressed region, and obey source floor/roll-off ceiling. Compare ranking stability across both spatial scales, and inspect separate bright/dark edge diagnostics; no automatic JOD-only winner. Actual desired reference is not known. ColorVideoVDP is full-reference, not a no-reference quality or halo detector. The shader approximation uses fixed gains, no sharpening, and ratio-preserving RGB; actual shader parity and measured display model are future work. The upstream commit is pinned for reproducibility. The standalone smoke test checks identity, injected halo, and finite candidate score. First run may initialize upstream model caches; after dependencies and caches are installed, inference is local.
