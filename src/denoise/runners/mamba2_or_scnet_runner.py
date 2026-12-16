"""Use native BSMamba2 when available, otherwise report and run SCNet XL IHF."""

import sys
import traceback

from src.denoise.runners.roformer_runner import (
    NATIVE_SR,
    ROOT,
    WEIGHTS,
    load_msst,
    run_cli,
    separate_msst,
)

SOURCES = {"bs_mamba2": "EuiYeonKim/BSMamba2 via openmirlab/bs-mamba2-infer (msst-vocals)"}
SCNET_SOURCE = "ZFTurbo/Music-Source-Separation-Training v1.0.15 SCNet XL IHF/model_scnet_ep_36_sdr_10.0891.ckpt"


def separate(mix, meta):
    import torch

    sys.path.insert(0, str(ROOT / "third_party/lane1/bs-mamba2-infer/src"))
    from bs_mamba2_infer import BSMamba2Session

    try:
        from mamba_ssm.modules.mamba2 import Mamba2

        assert Mamba2 is not None
        with BSMamba2Session(device="cuda:0", cache_dir=WEIGHTS) as session:
            result = session.infer(mix, sample_rate=NATIVE_SR)
            assert result.sample_rate == NATIVE_SR, result.sample_rate
            return result.vocals
    except (ImportError, OSError, RuntimeError) as error:
        traceback.print_exc()
        reason = f"{type(error).__name__}: {error} on {torch.cuda.get_device_name(0)}; no custom CUDA build"
        meta["fallback_used"] = f"scnet_xl (reason: {reason})"
        meta["model_source"] = SCNET_SOURCE
        print(meta["fallback_used"], flush=True)

    from models.scnet import SCNet

    print("SCNet XL IHF: disabling fused cuDNN LSTM on ZW-M890P (native crash)", flush=True)
    with torch.backends.cudnn.flags(enabled=False):
        return separate_msst(mix, *load_msst("scnet_xl", SCNet))


if __name__ == "__main__":
    run_cli(SOURCES, separate)
