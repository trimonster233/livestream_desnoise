"""UVR Inst HQ 3: predict the instrumental spectrogram and subtract it in phase."""

import numpy as np

from src.denoise.runners.roformer_runner import WEIGHTS, overlap_add, run_cli

FILENAME = "UVR-MDX-NET-Inst_HQ_3.onnx"
SOURCES = {"uvr_mdx_inst_hq3": f"ModelScope: OhMyDearAI/audio-separator-models/mdx-net/{FILENAME}"}
FFT_SIZE = 6144
HOP = 1024
FRAMES = 256
BINS = 3072
LOW_BINS = 3
COMPENSATION = 1.022
OVERLAP = 0.25
CPU_THREADS = 16


def separate(mix, meta):
    import onnxruntime as ort
    import torch

    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(WEIGHTS / FILENAME), options, providers=["CPUExecutionProvider"])
    input_spec, = session.get_inputs()
    output_spec, = session.get_outputs()
    for spec in (input_spec, output_spec):
        assert spec.shape[1:] == [4, BINS, FRAMES] and spec.type == "tensor(float)", (spec.name, spec.shape, spec.type)
    print(f"{FILENAME}: {session.get_providers()} threads={CPU_THREADS} compensation={COMPENSATION}", flush=True)
    chunk = HOP * (FRAMES - 1)
    step = int((FRAMES - 1) * (1 - OVERLAP)) * HOP
    window = torch.hann_window(FFT_SIZE)

    def instrumental(batch):
        stereo = torch.from_numpy(batch[0])
        spectrum = torch.stft(stereo, FFT_SIZE, HOP, window=window, center=True, return_complex=True)
        features = torch.view_as_real(spectrum[:, :BINS]).permute(0, 3, 1, 2).reshape(1, 4, BINS, FRAMES)
        features[:, :, :LOW_BINS] = 0
        prediction, = session.run([output_spec.name], {input_spec.name: features.contiguous().numpy()})
        assert prediction.shape == features.shape and prediction.dtype == np.float32, (prediction.shape, prediction.dtype)
        channels = torch.from_numpy(prediction).reshape(2, 2, BINS, FRAMES)
        padded = torch.nn.functional.pad(channels, (0, 0, 0, FFT_SIZE // 2 + 1 - BINS))
        complex_spec = torch.view_as_complex(padded.permute(0, 2, 3, 1).contiguous())
        return torch.istft(complex_spec, FFT_SIZE, HOP, window=window, center=True, length=chunk).numpy()[None]

    with torch.inference_mode():
        backing = overlap_add(mix, instrumental, chunk, step, HOP, batch_size=1)
    return mix - COMPENSATION * backing


if __name__ == "__main__":
    run_cli(SOURCES, separate, cpu=True)
