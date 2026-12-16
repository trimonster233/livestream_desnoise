"""ModelScope ZipEnhancer at its native 16 kHz."""

import json

from .clearervoice_runner import WEIGHTS, run, sha256

MODEL = 'zipenhancer_16k'
SOURCE = 'iic/speech_zipenhancer_ans_multiloss_16k_base'


def load_zipenhancer(meta):
    import torch
    from modelscope.models.audio.ans.zipenhancer import ZipenhancerDecorator

    params = json.loads((WEIGHTS / 'configuration.json').read_text())['model']
    assert params.pop('type') == SOURCE.split('/')[1], params
    meta['checkpoint_sha256'] = sha256(WEIGHTS / 'pytorch_model.bin')
    network = ZipenhancerDecorator(str(WEIGHTS), **params).eval().cuda()

    def enhance(chunk):
        if not chunk.any():
            return chunk.copy()
        wave = torch.from_numpy(chunk[None]).cuda()
        output = network({'noisy': wave})['wav_l2']
        assert output.shape == wave.shape, (output.shape, wave.shape)
        return output[0].cpu().numpy()

    return enhance


if __name__ == '__main__':
    run(MODEL, SOURCE, 16000, load_zipenhancer)
