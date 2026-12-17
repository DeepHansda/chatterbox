import gc
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import torch
import torchaudio as ta

MODEL_CACHE = {"key": None, "model": None}
CHUNK_DIR = Path("chunks")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def detect_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prepare_reference_wav(voice_path: Path, work_dir: Path) -> Path:
    """Convert uploaded audio to 24 kHz mono WAV when ffmpeg is installed."""
    clean_wav = work_dir / "ref_voice_clean.wav"
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(voice_path), "-ac", "1", "-ar", "24000", str(clean_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return clean_wav
    if voice_path.suffix.lower() != ".wav":
        raise gr.Error("Install ffmpeg to use non-WAV reference audio, or upload a .wav clip.")
    return voice_path


def chunk_text(text: str, max_chars: int = 280, min_chars: int = 40) -> list[str]:
    """Split text at sentence boundaries and merge short trailing fragments."""
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?।])\s+", text)

    chunks, current = [], ""
    for sent in sentences:
        if len(sent) > max_chars:
            for part in re.split(r"(?<=[,;:-])\s+", sent):
                if len(current) + len(part) + 1 <= max_chars:
                    current = f"{current} {part}".strip()
                else:
                    if current:
                        chunks.append(current)
                    current = part
        elif len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            current = sent

    if current:
        if chunks and len(current) < min_chars:
            chunks[-1] = f"{chunks[-1]} {current}".strip()
        else:
            chunks.append(current)
    return chunks


def crossfade_concat(
    wavs: list[torch.Tensor], sr: int, fade_ms: int = 20, pause_ms: int = 180
) -> torch.Tensor:
    """Stitch audio tensors with linear fade-in/out and a natural pause."""
    fade_samples = int(sr * fade_ms / 1000)
    pause_tensor = torch.zeros((1, int(sr * pause_ms / 1000)))

    output = wavs[0].cpu()
    if output.ndim == 1:
        output = output.unsqueeze(0)

    for nxt in wavs[1:]:
        nxt = nxt.cpu()
        if nxt.ndim == 1:
            nxt = nxt.unsqueeze(0)
        if fade_samples > 0 and output.shape[-1] > fade_samples and nxt.shape[-1] > fade_samples:
            output[..., -fade_samples:] *= torch.linspace(1.0, 0.0, fade_samples)
            nxt[..., :fade_samples] *= torch.linspace(0.0, 1.0, fade_samples)
        output = torch.cat([output, pause_tensor, nxt], dim=-1)
    return output


def get_model(variant: str, device: str):
    """Load model once and reuse across runs; free VRAM if switching variants."""
    cache_key = (variant, device)
    if MODEL_CACHE["key"] == cache_key and MODEL_CACHE["model"] is not None:
        return MODEL_CACHE["model"]

    if MODEL_CACHE["model"] is not None:
        MODEL_CACHE["model"] = None
        MODEL_CACHE["key"] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if variant == "turbo":
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        model = ChatterboxTurboTTS.from_pretrained(device=device)
    elif variant == "nano":
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        model = ChatterboxTurboTTS.from_pretrained(device=device, nano=True)
    elif variant == "original":
        from chatterbox.tts import ChatterboxTTS
        model = ChatterboxTTS.from_pretrained(device=device)
    elif variant == "multilingual_v3":
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        model = ChatterboxMultilingualTTS.from_pretrained(device=device, t3_model="v3")
    else:
        raise gr.Error(f"Unknown model variant: {variant}")

    MODEL_CACHE["key"] = cache_key
    MODEL_CACHE["model"] = model
    return model


def generate_longform_ui(
    voice_filepath,
    script_text,
    txt_file,
    model_variant,
    lang_id,
    exaggeration,
    cfg_weight,
    max_chars,
    pause_ms,
    device_choice,
    resume_chunks,
    export_mp3,
    progress=gr.Progress(),
):
    if not voice_filepath:
        raise gr.Error("Upload or record a 10-15 second reference voice clip first.")

    if txt_file is not None:
        text = Path(txt_file).read_text(encoding="utf-8")
    else:
        text = script_text or ""

    if not text.strip():
        raise gr.Error("Paste a script or upload a .txt file.")

    device = detect_device(device_choice)
    if not resume_chunks and CHUNK_DIR.exists():
        shutil.rmtree(CHUNK_DIR)
    CHUNK_DIR.mkdir(exist_ok=True)

    progress(0.0, desc="Preparing reference voice & loading model...")
    ref_wav = prepare_reference_wav(Path(voice_filepath), CHUNK_DIR)
    chunks = chunk_text(text, max_chars=int(max_chars))
    if not chunks:
        raise gr.Error("No valid text chunks found.")

    model = get_model(model_variant, device)

    # Pre-compute speaker embeddings once for the entire script
    if model_variant in ("turbo", "nano"):
        model.prepare_conditionals(str(ref_wav))
    else:
        model.prepare_conditionals(str(ref_wav), exaggeration=float(exaggeration))

    audio_segments = []
    start_all = time.time()
    logs = [f"Device: {device} | Model: {model_variant} | Total chunks: {len(chunks)}"]

    for idx, chunk in enumerate(chunks, 1):
        progress((idx - 1) / len(chunks), desc=f"Generating chunk {idx}/{len(chunks)}")
        chunk_path = CHUNK_DIR / f"chunk_{idx:04d}.wav"

        if resume_chunks and chunk_path.exists():
            wav, _ = ta.load(str(chunk_path))
            audio_segments.append(wav)
            logs.append(f"[{idx}/{len(chunks)}] Resumed from cache")
            continue

        t0 = time.time()
        with torch.inference_mode():
            if model_variant in ("turbo", "nano"):
                wav = model.generate(chunk)
            elif model_variant == "original":
                wav = model.generate(
                    chunk,
                    exaggeration=float(exaggeration),
                    cfg_weight=float(cfg_weight),
                )
            else:
                wav = model.generate(
                    chunk,
                    language_id=lang_id,
                    exaggeration=float(exaggeration),
                    cfg_weight=float(cfg_weight),
                )

        wav_cpu = wav.cpu()
        if wav_cpu.ndim == 1:
            wav_cpu = wav_cpu.unsqueeze(0)

        ta.save(str(chunk_path), wav_cpu, model.sr)
        audio_segments.append(wav_cpu)

        clip_sec = wav_cpu.shape[-1] / model.sr
        logs.append(f"[{idx}/{len(chunks)}] {clip_sec:.1f}s in {time.time() - t0:.1f}s | {chunk[:55]}...")

        if device == "cuda" and idx % 20 == 0:
            torch.cuda.empty_cache()

    progress(0.98, desc="Stitching final audio...")
    full_audio = crossfade_concat(
        audio_segments, sr=model.sr, fade_ms=20, pause_ms=int(pause_ms)
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wav_out = OUTPUT_DIR / f"longform_{model_variant}_{stamp}.wav"
    ta.save(str(wav_out), full_audio, model.sr)

    download_files = [str(wav_out)]
    if export_mp3:
        if not shutil.which("ffmpeg"):
            logs.append("Skipped MP3 export: ffmpeg not found in PATH.")
        else:
            mp3_out = wav_out.with_suffix(".mp3")
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(wav_out), "-b:a", "192k", str(mp3_out)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            download_files.append(str(mp3_out))

    total_min = (full_audio.shape[-1] / model.sr) / 60
    logs.append(f"Done: {total_min:.2f} min audio generated in {time.time() - start_all:.1f}s.")
    progress(1.0, desc="Complete")

    return str(wav_out), download_files, "\n".join(logs)


def toggle_controls(variant: str):
    is_expressive = variant in ("original", "multilingual_v3")
    is_multi = variant == "multilingual_v3"
    return (
        gr.update(visible=is_multi),
        gr.update(visible=is_expressive),
        gr.update(visible=is_expressive),
    )


with gr.Blocks(title="Chatterbox Long-Form TTS") as demo:
    gr.Markdown("# Chatterbox Long-Form Voice Generator")

    with gr.Row():
        with gr.Column(scale=2):
            voice_input = gr.Audio(
                label="Reference Voice (10-15s clean speech)",
                type="filepath",
                sources=["upload", "microphone"],
            )
            script_box = gr.Textbox(
                label="Long-Form Script",
                placeholder="Paste your script here (Turbo/Nano support [laugh], [chuckle], [cough])...",
                lines=12,
            )
            txt_upload = gr.File(
                label="Or Upload a .txt Script (overrides textbox)",
                file_types=[".txt"],
                type="filepath",
            )

        with gr.Column(scale=1):
            model_dd = gr.Dropdown(
                label="Model Variant",
                choices=["turbo", "nano", "original", "multilingual_v3"],
                value="turbo",
            )
            lang_dd = gr.Dropdown(
                label="Language (Multilingual V3)",
                choices=["en", "hi", "es", "fr", "de", "ja", "zh", "ar", "pt", "ru"],
                value="en",
                visible=False,
            )
            exag_slider = gr.Slider(
                label="Exaggeration", minimum=0.2, maximum=1.5, value=0.5, step=0.05, visible=False
            )
            cfg_slider = gr.Slider(
                label="CFG Weight (lower = slower/calmer pacing)",
                minimum=0.0,
                maximum=1.0,
                value=0.5,
                step=0.05,
                visible=False,
            )
            max_chars_num = gr.Slider(
                label="Max Characters per Chunk", minimum=150, maximum=350, value=280, step=10
            )
            pause_ms_num = gr.Slider(
                label="Pause Between Chunks (ms)", minimum=0, maximum=600, value=180, step=20
            )
            device_dd = gr.Dropdown(
                label="Device", choices=["auto", "cuda", "mps", "cpu"], value="auto"
            )
            resume_cb = gr.Checkbox(label="Resume from ./chunks cache", value=False)
            mp3_cb = gr.Checkbox(label="Also export 192 kbps MP3", value=True)
            run_btn = gr.Button("Generate Long-Form Audio", variant="primary")

    with gr.Row():
        audio_out = gr.Audio(label="Generated Narration", type="filepath")
        files_out = gr.File(label="Download Files (WAV / MP3)")

    status_box = gr.Textbox(label="Generation Log", lines=8, interactive=False)

    model_dd.change(
        fn=toggle_controls,
        inputs=[model_dd],
        outputs=[lang_dd, exag_slider, cfg_slider],
    )

    run_btn.click(
        fn=generate_longform_ui,
        inputs=[
            voice_input,
            script_box,
            txt_upload,
            model_dd,
            lang_dd,
            exag_slider,
            cfg_slider,
            max_chars_num,
            pause_ms_num,
            device_dd,
            resume_cb,
            mp3_cb,
        ],
        outputs=[audio_out, files_out, status_box],
    )


if __name__ == "__main__":
    demo.queue(
        max_size=50,
        default_concurrency_limit=1,
    ).launch(share=True)
