"""Mandarin NV-Bench tags and SenseVoice events, without shared-env writes."""

from collections import Counter
import os
import re
import sys

from .audio_metrics import (EVAL_16K_SR, MODELS, SEED, clip, evaluation_inputs,
                            parser, read_audio, write_rows)


NV_BENCH = MODELS.parent / 'tools/NV-Bench'
NV_TAGS = ('Laughter', 'Cough', 'Sigh', 'Breathing', 'Question-en', 'Question-oh',
           'Question-ah', 'Dissatisfaction-hnn', 'Surprise-oh', 'Surprise-ah',
           'Uhm', 'Confirmation-en', 'Question-ei')
NV_PATTERN = re.compile(r'\[([A-Za-z-]+)\]')
HEADER = re.compile(r'<\|([^|<>]+)\|>')
EVENTS = {'BGM', 'Laughter', 'Applause', 'Cry', 'Cough', 'Sneeze', 'Speech'}
EMOTIONS = {'HAPPY', 'SAD', 'ANGRY', 'NEUTRAL', 'FEARFUL', 'DISGUSTED', 'SURPRISED', 'EMO_UNKNOWN'}


def parse_text(segment_id, nv_text, sv_text):
    detected = NV_PATTERN.findall(nv_text)
    tags = [tag for tag in detected if tag in NV_TAGS]
    headers = HEADER.findall(sv_text)
    return dict(segment_id=segment_id, nvasr_raw_text=nv_text,
                nvasr_clean_text=NV_PATTERN.sub('', HEADER.sub('', nv_text)).strip(),
                nvasr_tags=tags, nvasr_tag_counts=dict(Counter(tags)), sv_raw_text=sv_text,
                nvasr_extra_tags=[tag for tag in detected if tag not in NV_TAGS],
                sv_clean_text=HEADER.sub('', sv_text).strip(),
                sv_emotion=next((token for token in headers if token in EMOTIONS), None),
                sv_events=[token for token in headers if token in EVENTS])


def load_predictors():
    import torch
    from funasr import AutoModel

    assert torch.cuda.device_count() == 1, os.environ['CUDA_VISIBLE_DEVICES']
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = 'cuda:0'
    sense = AutoModel(model=str(MODELS / 'SenseVoiceSmall'), device=device, disable_update=True,
                      disable_pbar=True, disable_log=True)
    sys.path.insert(0, str(NV_BENCH))
    from model import SenseVoiceSmall
    nv, options = SenseVoiceSmall.from_pretrained(model=str(MODELS / 'Multilingual-NVASR'), device=device)
    nv.eval()
    assert next(nv.parameters()).is_cuda and next(sense.model.parameters()).is_cuda

    @torch.inference_mode()
    def infer(segment_id, audio):
        sv_result, = sense.generate(input=audio.copy(), fs=EVAL_16K_SR, language='zh',
                                    use_itn=False, batch_size_s=0)
        result, _ = nv.inference(data_in=audio.copy(), **(options | dict(language='zh', use_itn=False,
                                                                         ban_emo_unk=False)))
        nv_result, = result
        return parse_text(segment_id, nv_result['text'], sv_result['text'])

    return infer


def main():
    args = parser().parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '4')
    os.environ.update(HF_HUB_OFFLINE='1', MODELSCOPE_OFFLINE='1')
    segments, directory = evaluation_inputs(args)
    audio = read_audio(args.audio_id, args.model_id, segments)
    infer = load_predictors()
    rows = []
    for segment in segments:
        try:
            rows.append(infer(segment['segment_id'], clip(audio, segment)))
        except Exception as error:
            error.add_note(f"{directory}: {segment['segment_id']}")
            raise
    write_rows(directory / 'nvasr.jsonl', segments, rows)


if __name__ == '__main__':
    main()
