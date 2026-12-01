"""tiny-voca-chinese: a 4.5M-parameter fixed-voice Mandarin TTS that runs on a CPU."""
from .frontend import Frontend
from .tts import TTS

__version__ = '0.1.0'
__all__ = ['TTS', 'Frontend']
