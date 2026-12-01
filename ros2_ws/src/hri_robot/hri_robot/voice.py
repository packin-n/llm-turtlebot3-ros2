"""Optional bonus: speech input (SpeechRecognition) and speech output (gTTS).

Contribution: Chen ZiHan and Qiu Yuxin (joint) - bonus.  Install on the ROS machine with
    sudo apt install -y portaudio19-dev mpg123
    pip install --user --break-system-packages SpeechRecognition pyaudio gTTS
"""
from __future__ import annotations

import os
import subprocess
import tempfile


class VoiceIO:
    def __init__(self, language='en-US'):
        import speech_recognition as sr
        self.sr = sr
        self.rec = sr.Recognizer()
        self.language = language
        # Fail early with a hint instead of crashing mid-dialogue.
        # On WSL, ALSA must be routed to WSLg's PulseAudio server (see README).
        try:
            sr.Microphone()
        except OSError as e:
            raise RuntimeError(
                f'no microphone available ({e}). On WSL: '
                'sudo apt install libasound2-plugins pulseaudio-utils, then '
                "printf 'pcm.!default pulse\\nctl.!default pulse\\n' > ~/.asoundrc") from e

    def listen(self) -> str:
        input('(press ENTER, then speak) ')
        with self.sr.Microphone() as src:
            self.rec.adjust_for_ambient_noise(src, duration=0.5)
            audio = self.rec.listen(src, timeout=8, phrase_time_limit=10)
        try:
            text = self.rec.recognize_google(audio, language=self.language)
            print(f'[STT] {text}')
            return text
        except self.sr.UnknownValueError:
            return ''

    def say(self, text: str):
        from gtts import gTTS
        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as f:
            path = f.name
        try:
            gTTS(text=text, lang='en').save(path)
            subprocess.run(['mpg123', '-q', path], check=False)
        finally:
            os.unlink(path)
