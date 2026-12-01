"""Text -> 24 kHz waveform with the released checkpoint."""
import hashlib
import os
import urllib.request

import numpy as np

from ._vendor.tiny_voca.config import Config, UtteranceTooLong
from .frontend import Frontend
from .symbols import PHONES, PUNCTUATION, SYMBOL_TO_ID

MODEL_FILE = 'zh5m_female.pt'
MLX_MODEL_FILE = 'zh5m_female.safetensors'  # the same weights for the MLX backend
MODEL_SHA256 = {MODEL_FILE: '577dbfd42c271266cf4e7844ca4b747002586e33e5a0280e53d7c8871f413baf',
                MLX_MODEL_FILE: 'cd0daa94f9a561b81ba3344270689b2b9e63441307cb1f002e09ca1c57782e55'}
MODEL_URLS = (os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/') + '/AllenReder/tiny-voca-chinese/resolve/main/',
              'https://github.com/AllenReder/tiny-voca-chinese/releases/download/v0.1.0/')
CHECKPOINT_FORMAT = 'tiny-voca-chinese/1'
PEAK = 0.99  # loudest sample of the returned audio, so that 16-bit files never clip


def default_model(name=MODEL_FILE):
    """Path of the released checkpoint (18 MB), downloaded on first use to ~/.cache/tiny-voca-chinese/."""
    cache = os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'tiny-voca-chinese')
    path = os.path.join(cache, name)
    if os.path.exists(path):
        return path
    errors = []
    for url in MODEL_URLS:
        try:
            with urllib.request.urlopen(urllib.request.Request(url + name, headers={'User-Agent': 'tiny-voca-chinese'}), timeout=60) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != MODEL_SHA256[name]:
                raise ValueError('checksum mismatch')
            os.makedirs(cache, exist_ok=True)
            with open(path + '.tmp', 'wb') as f:
                f.write(data)
            os.replace(path + '.tmp', path)
            return path
        except Exception as e:
            errors.append(f'  {url + name}: {e}')
    raise RuntimeError(f'could not download {name}; download it yourself and pass its path (model_path / --model)\n'
                       + '\n'.join(errors))


class TTS:
    """tts = TTS(); wave = tts('你好，世界。')  # float32 numpy array at tts.sample_rate

    device: a PyTorch device ('cpu', 'cuda'), or 'mlx' for the MLX backend on Apple silicon (pip install mlx)."""

    def __init__(self, model_path=None, device='cpu'):
        self.device = device
        if device == 'mlx':
            from .mlx_model import Model
            self.model = Model(model_path or default_model(MLX_MODEL_FILE))
            self.info = self.model.info
        else:
            import torch
            from ._vendor.tiny_voca.model import TinyVoca
            state = torch.load(model_path or default_model(), map_location='cpu', weights_only=True)
            if state.get('format') != CHECKPOINT_FORMAT:
                raise ValueError(f'{model_path}: not a {CHECKPOINT_FORMAT} checkpoint')
            self.model = TinyVoca(Config.from_dict(state['config']))
            self.model.load_state_dict(state['model'], strict=True)
            self.model.to(device).eval()
            self.info = state.get('info', {})
        self.sample_rate = self.model.config.sample_rate
        self.frontend = Frontend()

    def __call__(self, text, speed=1.0, seed=0):
        return self.synthesize(text, speed, seed)

    def synthesize(self, text, speed=1.0, seed=0):
        """Text of any length -> float32 numpy waveform. An utterance longer than the model's limit is cut at the
        punctuation mark nearest its middle (else at the middle word boundary), recursively, and the parts joined."""
        fe = self.frontend(text)
        if not any(s in PHONES for s in fe['symbols']):
            raise ValueError('nothing to pronounce in the text')
        wave = self._speak(fe['symbols'], fe['tones'], speed, seed)
        loudest = float(np.abs(wave).max()) if wave.size else 0.0
        if loudest > PEAK:
            wave = wave * np.float32(PEAK / loudest)
        return wave

    def _speak(self, sym, tones, speed, seed):
        try:
            if len(sym) + 2 > self.model.config.max_tokens:
                raise UtteranceTooLong('too many tokens')
            return self._run(['<bos>', *sym, '<eos>'], [0, *tones, 0], speed, seed)
        except UtteranceTooLong:
            cuts = [i for i, x in enumerate(sym) if x in PUNCTUATION and 0 < i < len(sym) - 1] or \
                   [i for i, x in enumerate(sym) if x == '<sp>']
            if not cuts:
                raise
            c = min(cuts, key=lambda i: abs(i - len(sym) / 2))
            return np.concatenate([self._speak(sym[:c + 1], tones[:c + 1], speed, seed),
                                   self._speak(sym[c + 1:], tones[c + 1:], speed, seed)])

    def _run(self, sym, tones, speed, seed):
        ids = [SYMBOL_TO_ID[x] for x in sym]
        if self.device == 'mlx':
            wave = self.model.synthesize(ids, tones, speed, seed)
        else:
            import torch
            d = self.device
            wave, length, _ = self.model.synthesize(torch.tensor([ids], device=d), torch.tensor([tones], device=d),
                                                    torch.tensor([len(ids)], device=d), torch.zeros(1, dtype=torch.long, device=d),
                                                    speed, 0.0, seed, 1.0)
            wave = wave[0, :int(length[0])].cpu().numpy()
        if not np.isfinite(wave).all():
            raise RuntimeError('model produced non-finite audio')
        return wave
