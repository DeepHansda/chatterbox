"""Longform TTS for Chatterbox: chunk, generate, stitch. Run: python chatterbox_longform.py"""
import hashlib
import random
import re
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = ["Turbo (English)", "Nano (English, light)", "Original (English)", "Multilingual V3"]
LANGS = ["ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko",
         "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh"]
WORK = Path(tempfile.gettempdir()) / "cb_longform"
WORK.mkdir(exist_ok=True)
_loaded = {"name": None, "model": None, "voice": None}


def keep_float32(model):
    """NumPy 2 turns the loudness-normalised clip into float64; the model needs float32."""
    original = model.norm_loudness
    model.norm_loudness = lambda *a, **k: original(*a, **k).astype(np.float32)


def load_model(name):
    """Keep one model in memory at a time."""
    if _loaded["name"] == name:
        return _loaded["model"], _loaded["voice"]
    _loaded.update(name=None, model=None, voice=None)
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    if name.startswith(("Turbo", "Nano")):
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        model = ChatterboxTurboTTS.from_pretrained(DEVICE, nano=name.startswith("Nano"))
        keep_float32(model)
    elif name.startswith("Original"):
        from chatterbox.tts import ChatterboxTTS
        model = ChatterboxTTS.from_pretrained(DEVICE)
    else:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        model = ChatterboxMultilingualTTS.from_pretrained(DEVICE, t3_model="v3")
    _loaded.update(name=name, model=model, voice=model.conds)  # remember built-in voice
    return model, model.conds


def split_sentence(s, limit):
    """Break an oversized sentence at commas, then words, never inside a [tag]."""
    if len(s) <= limit:
        return [s]
    out, cur = [], ""
    for part in re.split(r"(?<=[,;:，、；])\s*", s):
        words = [part] if len(part) <= limit else re.findall(r"(?:\[[^\]]*\]|\S)+", part)
        for w in words:
            while len(w) > limit:  # text without spaces (Chinese, Japanese)
                if cur:
                    out.append(cur)
                    cur = ""
                out.append(w[:limit])
                w = w[limit:]
            if cur and len(cur) + len(w) + 1 > limit:
                out.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
    return out + ([cur] if cur else [])


def chunk_text(text, limit):
    """Split text into chunks up to `limit` characters, respecting sentences."""
    text = text.strip()
    if not text:
        return []
    chunks = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        sentences = re.findall(
            r".+?(?:[.!?…।॥]+[\"'”’)\]]*(?=\s|$)|[。！？]|$)", para)
        cur = ""
        for sentence in sentences:
            for piece in split_sentence(sentence.strip(), limit):
                if cur and len(cur) + len(piece) + 1 > limit:
                    chunks.append(cur)
                    cur = piece
                else:
                    cur = f"{cur} {piece}".strip()
        if cur:
            chunks.append(cur)
    return chunks


def count_words(t):
    words = len(t.split()) if t else 0
    return f"**Words:** {words}"


def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))


def generate_chunk(model, text, kwargs, seed, retries=2):
    """Generate one chunk. Retry on errors or suspiciously short audio."""
    best, error = None, None
    for attempt in range(retries + 1):
        set_seed(seed + attempt)
        try:
            with torch.inference_mode():
                wav = model.generate(text, **kwargs).squeeze(0).cpu().numpy()
        except Exception as e:
            error = e
            continue
        if best is None or len(wav) > len(best):
            best = wav
        if len(wav) / model.sr >= min(len(text) / 40, 6):
            break
    if best is None:
        raise gr.Error(f"Failed on: {text[:80]}... ({error})")
    return best


def synthesize(text, txt_file, ref, model_name, lang, limit, gap,
               temperature, exaggeration, cfg, seed, fmt, progress=gr.Progress()):
    if txt_file:
        text = Path(txt_file).read_text(encoding="utf-8-sig")
    chunks = chunk_text(text or "", int(limit))
    if not chunks:
        raise gr.Error("Paste some text or upload a .txt file.")
    seed = int(seed or 0) or random.randint(1, 10**9)

    progress(0, desc="Loading model (first run downloads weights)")
    yield None, None, "Loading model..."
    model, default_voice = load_model(model_name)
    turbo = model_name.startswith(("Turbo", "Nano"))
    model.conds = default_voice
    if ref:
        if turbo:
            model.prepare_conditionals(ref)  # needs a clip longer than 5 s
        else:
            model.prepare_conditionals(ref, exaggeration=exaggeration)
    elif default_voice is None:
        raise gr.Error("This model has no built-in voice. Upload a reference clip.")

    kwargs = {"temperature": temperature}
    if not turbo:
        kwargs.update(exaggeration=exaggeration, cfg_weight=cfg)
    if model_name.startswith("Multilingual"):
        kwargs["language_id"] = lang

    ref_id = hashlib.sha1(Path(ref).read_bytes()).hexdigest() if ref else "builtin"
    out = WORK / f"longform_{int(time.time())}.{fmt}"
    start = time.time()
    with sf.SoundFile(out, "w", model.sr, 1, format=fmt.upper()) as f:
        for i, chunk in enumerate(chunks):
            progress(i / len(chunks), desc=f"Chunk {i + 1}/{len(chunks)}")
            yield None, None, f"Generating chunk {i + 1}/{len(chunks)}..."
            key = repr((model_name, ref_id, sorted(kwargs.items()), seed, i, chunk))
            cache = WORK / (hashlib.sha1(key.encode()).hexdigest() + ".npy")
            if cache.exists():  # lets a failed or stopped run resume
                wav = np.load(cache)
            else:
                wav = generate_chunk(model, chunk, kwargs, seed + i * 10)
                np.save(cache, wav)
            wav = np.clip(wav, -1.0, 1.0)
            fade = min(int(model.sr * 0.01), len(wav) // 2)
            if fade:
                wav[:fade] *= np.linspace(0, 1, fade)
                wav[-fade:] *= np.linspace(1, 0, fade)
            f.write(wav)
            if i < len(chunks) - 1 and gap > 0:
                f.write(np.zeros(int(model.sr * gap), dtype=np.float32))

    info = (f"{len(chunks)} chunks, done in {time.time() - start:.0f} s. "
            f"Seed {seed} (reuse it to resume or reproduce).")
    yield str(out), str(out), info


with gr.Blocks(title="Chatterbox Longform") as demo:
    gr.Markdown("## Chatterbox Longform\nPaste a long script, get one audio file.")
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="Script", lines=14,
                              placeholder="Paste your script here.")
            word_count = gr.Markdown("**Words:** 0")
            txt_file = gr.File(label="Or upload .txt (overrides the box)",
                               file_types=[".txt"], type="filepath")
            ref = gr.Audio(label="Reference voice (10 s clean clip, optional)", type="filepath")
            with gr.Group():
                exaggeration = gr.Slider(0.25, 2, 0.5, step=0.05,
                                         label="Exaggeration (Original/Multilingual)")
                cfg = gr.Slider(0.2, 1, 0.5, step=0.05,
                                label="CFG weight (Original/Multilingual)")
            with gr.Accordion("Settings", open=False):
                model_name = gr.Dropdown(MODELS, value=MODELS[0], label="Model")
                lang = gr.Dropdown(LANGS, value="en", label="Language (Multilingual only)")
                limit = gr.Slider(100, 500, 300, step=10, label="Max characters per chunk")
                gap = gr.Slider(0, 1, 0.2, step=0.05, label="Pause between chunks (s)")
                temperature = gr.Slider(0.1, 1.5, 0.8, step=0.05, label="Temperature")
                seed = gr.Number(0, precision=0, label="Seed (0 = random)")
                fmt = gr.Radio(["wav", "mp3"], value="wav", label="Format")
            run = gr.Button("Generate", variant="primary")
            stop = gr.Button("Stop")
        with gr.Column():
            audio = gr.Audio(label="Result", type="filepath")
            download = gr.File(label="Download")
            status = gr.Textbox(label="Status", lines=3)

    text.change(count_words, inputs=text, outputs=word_count, show_progress="hidden")
    txt_file.change(
        lambda f: count_words(Path(f).read_text(encoding="utf-8-sig")) if f else "**Words:** 0",
        inputs=txt_file,
        outputs=word_count,
        show_progress="hidden",
    )

    job = run.click(
        synthesize,
        [text, txt_file, ref, model_name, lang, limit, gap,
         temperature, exaggeration, cfg, seed, fmt],
        [audio, download, status],
    )
    stop.click(None, cancels=[job])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(share=True, show_error=True)
