"""Exploratory DnR v3 dialogue extraction; background singing is out of distribution."""

import sys

from src.denoise.contract import CANONICAL_SR, get_git_commit
from .urgent26_runner import CODE, WEIGHTS, run

MODELS = {
    'dnr_v3_bandit2': ('MeeSii/bandit-v2-pytorch', {
        'checkpoint-multi.ckpt': 'abcfccf65446752a057f4a302c941479a54b7560ebf8d7bca039d2ea98e64cfc',
    }),
}


def load_bandit(meta):
    import torch

    repo = CODE / 'bandit-infer'
    sys.path.insert(0, str(repo / 'src'))
    from bandit_infer._v2.runtime import V2_KWARGS, V2Runtime

    assert V2_KWARGS['fs'] == CANONICAL_SR and V2_KWARGS['in_channels'] == 1, V2_KWARGS
    torch.backends.cudnn.enabled = False
    network = V2Runtime(WEIGHTS / 'checkpoint-multi.ckpt', torch.device('cuda:0')).model
    meta.update(code_revision=get_git_commit(repo), stem='speech', dataset='DnR v3 multi',
                rnn_backend='native PyTorch', background_singing='zero-shot')

    def enhance(chunk):
        mixture = torch.from_numpy(chunk[None, None]).cuda()
        tracks = network({'mixture': {'audio': mixture}})['estimates']
        assert set(tracks) == {'speech', 'music', 'sfx'}, list(tracks)
        speech = tracks['speech']['audio']
        assert speech.shape == mixture.shape and speech.dtype == mixture.dtype, (speech.shape, speech.dtype)
        return speech[0, 0].cpu().numpy()

    return enhance


if __name__ == '__main__':
    run(MODELS, load_bandit)
