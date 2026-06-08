SONG_METADATA = {
    1: {"name": "First Fires", "bpm": 55.97, "hz": 0.9328, "duration": "4:38", "description": "A slow downtempo track with gentle low rhythm, tranquil atmosphere and mellow, calm vibes."},
    2: {"name": "Oino", "bpm": 69.44, "hz": 1.1574, "duration": "4:31", "description": "A mid slow experimental piece with soft, flexible rhythm, hazy tones and relaxed psychedelic character"},
    3: {"name": "Tiptoes", "bpm": 74.26, "hz": 1.2376, "duration": "4:36", "description": "A mid slow ambient track with mild rhythm, ethereal melody and peaceful, soothing texture."},
    4: {"name": "Careless Love", "bpm": 82.42, "hz": 1.3736, "duration": "4:54", "description": "A mid tempo downtempo piece with laid back rhythm, smooth melody and cozy, relaxed mood."},
    5: {"name": "Lebanese Blonde", "bpm": 91.46, "hz": 1.5244, "duration": "4:49", "description": "A mid tempo chill electronic track with steady exotic rhythm, dreamy atmosphere and mysterious mellow feel."},
    6: {"name": "Canop'ee", "bpm": 96.15, "hz": 1.6026, "duration": "4:36", "description": "A mid tempo French electronic piece with bright rhythm, dreamy melody and fresh, airy character."},
    7: {"name": "Doing Yoga", "bpm": 108.70, "hz": 1.8116, "duration": "4:52", "description": "A mid tempo indie electronic track with light flowing rhythm, calm vibe and comfortable, easygoing texture."},
    8: {"name": "Until the Sun Needs to Rise", "bpm": 120.00, "hz": 2.0000, "duration": "4:52", "description": "A mid tempo melodic electronic piece with solid rhythm, expansive melody and deep, serene atmosphere."},
    9: {"name": "Silent Shout", "bpm": 128.21, "hz": 2.1368, "duration": "4:54", "description": "An upbeat electronic track with tight cold rhythm, dark mood and sharp, avant garde character.."},
    10: {"name": "The Last Thing You Should Do", "bpm": 150.00, "hz": 2.5000, "duration": "4:58", "description": "A fast rhythmic electronic piece with intense punchy rhythm, strong energy and dynamic, edgy vibes."},
}


def music_prompt_from_song_idx(song_idx: int) -> str:
    meta = SONG_METADATA.get(song_idx)
    if meta is None:
        return "Unknown music piece with unavailable tempo and duration metadata."
    return (
        f"Music piece {meta['name']}. "
        f"Tempo {meta['bpm']:.2f} BPM ({meta['hz']:.4f} Hz). "
        f"Duration {meta['duration']}. "
        f"Description: {meta['description']}"
    )
