"""CCF-AATC 2025 AnyEnhance-v1 45.68M, not the 360M self-critic model."""

import sys

import numpy as np

from .clearervoice_runner import ROOT, WEIGHTS, run, sha256

MODEL = 'anyenhance_v1_45m'
SOURCE = 'viewfinder-annn/AnyEnhance-v1'
RATE = 44100
TIMESTEPS = 20
COND_SCALE = 1.0
CODEC_OVERLAP = 1024


def load_anyenhance(meta):
    import dac
    import json5
    import torch

    repo = ROOT / 'third_party/lane2/AnyEnhance-v1'
    sys.path.insert(0, str(repo))
    from anyenhance import AnyEnhance_v1, AudioEncoder, MaskGitTransformer

    config = json5.loads((repo / 'config/anyenhance_v1.json').read_text())
    params = config['model']
    assert config['dataset']['sample_rate'] == RATE and not params['AudioEncoder'].get('use_noisy_audio_embed')
    dac_path = WEIGHTS / 'dac.pth'
    codec_state = torch.load(dac_path, map_location='cpu', weights_only=True)
    codec = dac.DAC(**codec_state['metadata']['kwargs'])
    codec.load_state_dict(codec_state['state_dict'])
    codec.eval().requires_grad_(False)
    network = AnyEnhance_v1(
        vq_model=codec, transformer=MaskGitTransformer(**params['MaskGitTransformer']),
        audio_encoder=AudioEncoder(**params['AudioEncoder']), **params['AnyEnhance_v1'],
    )
    path = WEIGHTS / 'model.pt'
    weights = torch.load(path, map_location='cpu', weights_only=True)
    assert weights.keys() == network.state_dict().keys(), (path, weights.keys() ^ network.state_dict().keys())
    weights.update({f'vq_model.{key}': value for key, value in codec_state['state_dict'].items()})
    network.load_state_dict(weights, strict=True)
    network.eval().cuda()
    window = int(codec.hop_length) * network.seq_len
    assert codec.sample_rate == RATE and window == config['dataset']['seq_len'], (codec.sample_rate, window)
    hop = window - CODEC_OVERLAP
    fade = np.linspace(0, 1, CODEC_OVERLAP, dtype=np.float32)
    meta.update(checkpoint_sha256=sha256(path), dac_sha256=sha256(dac_path),
                variant='CCF-AATC 2025 Track 1 45.68M', timesteps=TIMESTEPS, cond_scale=COND_SCALE,
                codec_window_samples=window, codec_overlap_samples=CODEC_OVERLAP)

    def enhance(chunk):
        padding = (window - len(chunk)) % hop
        padded = np.pad(chunk, (0, padding), mode='reflect')
        windows = np.lib.stride_tricks.sliding_window_view(padded, window)[::hop]
        batch = torch.from_numpy(windows.copy()).unsqueeze(1).cuda()
        codes, decoded = network.generate(batch, timesteps=TIMESTEPS, cond_scale=COND_SCALE)
        assert codes.shape == (len(windows), network.vq_layers, network.seq_len), codes.shape
        assert decoded.shape == batch.shape and decoded.dtype == torch.float32, (decoded.shape, decoded.dtype)
        pieces = decoded[:, 0].cpu().numpy()
        assert np.isfinite(pieces).all(), pieces.shape
        result = np.empty_like(padded)
        for index, piece in enumerate(pieces):
            start = index * hop
            if index:
                piece[:CODEC_OVERLAP] = (result[start:start + CODEC_OVERLAP] * (1 - fade)
                                         + piece[:CODEC_OVERLAP] * fade)
            result[start:start + window] = piece
        return result[:len(chunk)]

    return enhance


if __name__ == '__main__':
    run(MODEL, SOURCE, RATE, load_anyenhance,
        'anyenhance_v1_45m (reason: anyenhance_360m_selfcritic missing_official_inference_code)')
