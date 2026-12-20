"""M8: approved TFGridNetV3 replacement for the oversized FlowSep release."""

from .clearervoice_runner import CANONICAL_SR, WEIGHTS, run, sha256

MODEL = 'tfgridnet_urgent25'
SOURCE = 'kohei0209/tfgridnet_urgent25'


def load_tfgridnet(meta):
    import torch
    import yaml
    from espnet2.enh.decoder.stft_decoder import STFTDecoder
    from espnet2.enh.encoder.stft_encoder import STFTEncoder
    from espnet2.enh.separator.tfgridnetv3_separator import TFGridNetV3
    from src.denoise.contract import is_zw_ppu

    if is_zw_ppu():
        torch.backends.cudnn.enabled = False
    meta.update(lstm_backend='native PyTorch on PPU' if is_zw_ppu() else 'cuDNN',
                backend_reason='ZW-M890P fused LSTM smoke: SIGSEGV (exit 139) at tfgridnetv3_separator.py:284 -> torch/nn/modules/rnn.py:1169' if is_zw_ppu() else 'default')
    config = yaml.safe_load((WEIGHTS / 'config.yaml').read_text())
    assert config['separator'] == 'tfgridnetv3' and config['model_conf']['normalize_variance_per_ch']
    assert config['encoder'] == config['decoder'] == 'stft' and config['num_spk'] == 1
    encoder = STFTEncoder(**config['encoder_conf'])
    separator = TFGridNetV3(input_dim=encoder.output_dim, **config['separator_conf'])
    decoder = STFTDecoder(**config['decoder_conf'])
    network = torch.nn.ModuleDict(dict(encoder=encoder, separator=separator, decoder=decoder))
    path = WEIGHTS / 'valid.loss.ave_5best.pth'
    meta['checkpoint_sha256'] = sha256(path)
    network.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    network.eval().cuda()

    def enhance(chunk):
        if not chunk.any():
            return chunk.copy()
        wave = torch.from_numpy(chunk[None]).cuda()
        lengths = torch.tensor([len(chunk)], device=wave.device)
        scale = wave.std(dim=1, keepdim=True)
        assert scale.item() > 0, f'Zero variance: {wave.shape}'
        spectrum, frames = encoder(wave / scale, lengths, fs=CANONICAL_SR)
        estimates, _, _ = separator(spectrum, frames)
        assert len(estimates) == 1 and estimates[0].shape == spectrum.shape, spectrum.shape
        decoded, _ = decoder(estimates[0], lengths, fs=CANONICAL_SR)
        assert decoded.shape == wave.shape, (decoded.shape, wave.shape)
        return (decoded * scale)[0].cpu().numpy()

    return enhance


if __name__ == '__main__':
    run(MODEL, SOURCE, CANONICAL_SR, load_tfgridnet,
        'tfgridnet_urgent25 (reason: flowsep external_size_gt_3gb)')
