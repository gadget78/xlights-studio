import io
import os
import re
import uuid
import shutil
import zipfile
import logging
import traceback
import threading
import subprocess
import xml.etree.ElementTree as ET
from xml.dom import minidom
from typing import List, Optional, Dict, Any

import numpy as np
import librosa
import whisper
import pronouncing
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("xlights-studio")

app = FastAPI(title="xLights Sync Studio")
JOBS_DIR = "/tmp/xlights_jobs"
os.makedirs(JOBS_DIR, exist_ok=True)

LOADED_MODELS = {}
JOBS: Dict[str, Dict[str, Any]] = {}

CMU_TO_XLIGHTS = {
    "AA": "AI", "AE": "AI", "AH": "AI", "AY": "AI",
    "EY": "E",  "EH": "E",  "IH": "E",  "IY": "E",
    "AO": "O",  "AW": "O",  "OW": "O",  "OY": "O",
    "UH": "U",  "UW": "U",  "ER": "U",
    "F":  "FV", "V":  "FV",
    "L":  "L",
    "M":  "MBP","B":  "MBP","P":  "MBP",
    "W":  "WQ", "R":  "WQ",
}

PHONEME_WEIGHTS = {
    "AI": 3.0, "E": 3.0, "O": 3.0, "U": 3.0,
    "L": 1.2, "WQ": 1.2, "FV": 1.0,
    "MBP": 0.7, "etc": 0.7,
}


class TimingItem(BaseModel):
    label: str
    start: int
    end: int


class ExportPayload(BaseModel):
    beats: List[TimingItem]
    drums: List[TimingItem] = []
    bass: List[TimingItem] = []
    phrases: List[TimingItem]
    words: List[TimingItem]
    track_name: str = "Lyrics"
    frame_ms: int = 50


def init_job(job_id: str, message: str, use_demucs: bool):
    steps = [
        {"id": "ffmpeg", "label": "1. Convert to CBR MP3", "status": "pending", "progress": 0, "detail": "Waiting..."},
        {"id": "beats", "label": "2. Beats, BPM & Time Sig", "status": "pending", "progress": 0, "detail": "Waiting..."},
        {
            "id": "demucs",
            "label": "3. Demucs Stem Separation",
            "status": "skipped" if not use_demucs else "pending",
            "progress": 100 if not use_demucs else 0,
            "detail": "Disabled" if not use_demucs else "Waiting...",
        },
        {"id": "whisper", "label": "4. Whisper Lyrics & Phonemes", "status": "pending", "progress": 0, "detail": "Waiting..."},
    ]
    JOBS[job_id] = {
        "status": "queued",
        "message": message,
        "progress": 2,
        "steps": steps,
        "result": None,
    }
    logger.info(f"[Job {job_id}] (queued) {message}")


def update_step(
    job_id: str, step_id: str, step_status: str, step_progress: int, detail: str,
    overall_progress: int, overall_message: str
):
    job = JOBS[job_id]
    for s in job["steps"]:
        if s["id"] == step_id:
            s["status"] = step_status
            s["progress"] = max(0, min(100, step_progress))
            s["detail"] = detail
            break
    job["status"] = "running"
    job["progress"] = max(0, min(100, overall_progress))
    job["message"] = overall_message
    logger.info(f"[Job {job_id}] ({overall_progress}% | {step_id}:{step_progress}%) {overall_message}")


def finish_job(job_id: str, result: Any):
    job = JOBS[job_id]
    job["status"] = "done"
    job["progress"] = 100
    job["message"] = "All steps complete!"
    job["result"] = result
    logger.info(f"[Job {job_id}] (done 100%) Ready!")


def fail_job(job_id: str, error_msg: str):
    job = JOBS[job_id]
    for s in job["steps"]:
        if s["status"] == "running":
            s["status"] = "error"
            s["detail"] = error_msg
    job["status"] = "error"
    job["message"] = error_msg
    logger.error(f"[Job {job_id}] (error) {error_msg}")


def snap_ms(seconds: float, frame_ms: int = 50) -> int:
    return int(round((seconds * 1000) / frame_ms) * frame_ms)


def prettify_xml(elem: ET.Element) -> str:
    rough = ET.tostring(elem, encoding="utf-8")
    pretty = minidom.parseString(rough).toprettyxml(indent="  ", encoding="UTF-8").decode("utf-8")
    return "\n".join([line for line in pretty.splitlines() if line.strip()])


def inspect_xsq_root(root: ET.Element) -> Dict[str, Any]:
    t_node = root.find("./head/sequenceTiming")
    frame_ms = int(re.search(r"\d+", t_node.text).group()) if (t_node is not None and t_node.text) else 50

    m_node = root.find("./head/mediaFile")
    media_file = os.path.basename(m_node.text.strip()) if (m_node is not None and m_node.text) else ""

    faces_tracks = []
    for eff in root.findall("./EffectDB/Effect"):
        if eff.text and "E_CHOICE_Faces_TimingTrack=" in eff.text:
            match = re.search(r"E_CHOICE_Faces_TimingTrack=([^,]+)", eff.text)
            if match:
                name = match.group(1).strip()
                if name and name not in faces_tracks:
                    faces_tracks.append(name)

    timing_tracks = []
    three_layer_tracks = []
    for el in root.findall("./ElementEffects/Element[@type='timing']"):
        name = el.get("name", "").strip()
        layers = len(el.findall("EffectLayer"))
        if name:
            timing_tracks.append({
                "name": name,
                "layers": layers,
                "linked_to_faces": name in faces_tracks,
            })
            if layers >= 3:
                three_layer_tracks.append(name)

    recommended = (
        faces_tracks[0] if faces_tracks
        else (three_layer_tracks[0] if three_layer_tracks else "Lyrics")
    )

    return {
        "frame_ms": frame_ms,
        "media_file": media_file,
        "faces_tracks": faces_tracks,
        "timing_tracks": timing_tracks,
        "recommended_track": recommended,
    }


def detect_beats_per_bar(y, sr, beat_frames) -> int:
    if len(beat_frames) < 12:
        return 4
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    valid = beat_frames[beat_frames < len(onset_env)]
    if len(valid) < 12:
        return 4
    strengths = onset_env[valid]
    strengths = strengths - np.mean(strengths)
    if np.std(strengths) == 0:
        return 4
    ac3 = float(np.mean(strengths[:-3] * strengths[3:]))
    ac4 = float(np.mean(strengths[:-4] * strengths[4:]))
    return 3 if (ac3 > ac4 * 1.15 and ac3 > 0) else 4


def word_to_phonemes(word: str) -> List[str]:
    clean = re.sub(r"[^a-zA-Z]", "", word).lower()
    if not clean:
        return ["etc"]
    phones_list = pronouncing.phones_for_word(clean)
    if not phones_list:
        return ["etc"]
    raw_phones = [re.sub(r"\d", "", p) for p in phones_list[0].split()]
    return [CMU_TO_XLIGHTS.get(p, "etc") for p in raw_phones]


def build_phonemes(words: List[TimingItem], frame_ms: int = 50) -> List[TimingItem]:
    phonemes = []
    for w in words:
        total_ms = w.end - w.start
        if total_ms <= 0:
            continue

        p_shapes = word_to_phonemes(w.label)
        weights = [PHONEME_WEIGHTS.get(shape, 1.0) for shape in p_shapes]
        total_weight = sum(weights)

        curr = w.start
        for idx, (shape, weight) in enumerate(zip(p_shapes, weights)):
            if idx == len(p_shapes) - 1:
                nxt = w.end
            else:
                dur = max(frame_ms, int(round((total_ms * (weight / total_weight)) / frame_ms) * frame_ms))
                nxt = min(w.end, curr + dur)

            if nxt > curr:
                phonemes.append(TimingItem(label=shape, start=curr, end=nxt))
                curr = nxt
            if curr >= w.end:
                break

    return phonemes


def run_demucs_stems(job_id: str, mp3_path: str, job_dir: str, frame_ms: int = 50):
    stems_out = os.path.join(job_dir, "stems")
    proc = subprocess.Popen(
        ["demucs", "-n", "htdemucs", "--mp3", "-o", stems_out, mp3_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    err_tail = []
    buf = ""
    last_pct = -1
    while True:
        ch = proc.stderr.read(1)
        if not ch and proc.poll() is not None:
            break
        if ch in ("\r", "\n"):
            line = buf.strip()
            if line:
                err_tail.append(line)
                if len(err_tail) > 15:
                    err_tail.pop(0)
                m = re.search(r"(\d+)%", line)
                if m:
                    pct = int(m.group(1))
                    if pct != last_pct:
                        last_pct = pct
                        step_pct = int(pct * 0.9)
                        overall = 25 + int(step_pct * 0.5)
                        update_step(
                            job_id, "demucs", "running", step_pct,
                            f"Separating stems ({pct}%)...",
                            overall, f"Step 3/4: Separating stems with Demucs ({pct}%)..."
                        )
            buf = ""
        else:
            buf += ch

    if proc.returncode != 0:
        raise RuntimeError(f"Demucs failed: {' | '.join(err_tail[-4:])}")

    update_step(
        job_id, "demucs", "running", 94,
        "Extracting Drum & Bass hits...",
        72, "Step 3/4: Extracting Drum & Bass onset hits..."
    )
    song_folder = os.path.splitext(os.path.basename(mp3_path))[0]
    base_stem_dir = os.path.join(stems_out, "htdemucs", song_folder)

    vocals_path = os.path.join(base_stem_dir, "vocals.mp3")
    drums_path = os.path.join(base_stem_dir, "drums.mp3")
    bass_path = os.path.join(base_stem_dir, "bass.mp3")

    def extract_onsets(audio_file: str, label: str):
        y, sr = librosa.load(audio_file, sr=None)
        onset_frames = librosa.onset.onset_detect(y=y, sr=sr, backtrack=True)
        onset_times = librosa.frames_to_time(onset_frames, sr=sr)
        hits = []
        for t in onset_times:
            start = snap_ms(float(t), frame_ms)
            hits.append({"label": label, "start": start, "end": start + frame_ms})
        return hits

    drums = extract_onsets(drums_path, "Hit")
    bass = extract_onsets(bass_path, "Bass")
    update_step(
        job_id, "demucs", "done", 100,
        f"Done ({len(drums)} drum, {len(bass)} bass hits)",
        75, "Step 3/4: Demucs complete"
    )

    return {"vocals_path": vocals_path, "drums": drums, "bass": bass}


def process_job(
    job_id: str, job_dir: str, orig_base: str, raw_mp3: str, cbr_mp3: str,
    frame_ms: int, has_xsq: bool, model_size: str, track_name: str,
    use_demucs: bool, beats_per_bar: int
):
    try:
        # Step 1: FFmpeg CBR
        update_step(job_id, "ffmpeg", "running", 35, "Converting to 192k CBR...", 6, "Step 1/4: Converting MP3 to 192k CBR...")
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", raw_mp3, "-codec:a", "libmp3lame", "-b:a", "192k", cbr_mp3],
            capture_output=True, text=True
        )
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg failed: {proc.stderr[-400:]}")
        update_step(job_id, "ffmpeg", "done", 100, "Converted to 192k CBR", 12, "Step 1/4: CBR conversion complete")

        # Step 2: Beats & Time Signature
        update_step(job_id, "beats", "running", 35, "Analyzing tempo & beats...", 16, "Step 2/4: Detecting beats & BPM...")
        y, sr = librosa.load(cbr_mp3, sr=None)
        duration = float(librosa.get_duration(y=y, sr=sr))
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)

        auto_sig = beats_per_bar == 0
        resolved_bpb = detect_beats_per_bar(y, sr, beat_frames) if auto_sig else beats_per_bar
        bpm_val = round(float(tempo[0]) if hasattr(tempo, "__len__") else float(tempo), 1)

        beats = []
        for i in range(len(beat_times)):
            start = snap_ms(beat_times[i], frame_ms)
            end = snap_ms(beat_times[i + 1], frame_ms) if i + 1 < len(beat_times) else snap_ms(duration, frame_ms)
            if end > start:
                beats.append({"label": str((i % resolved_bpb) + 1), "start": start, "end": end})

        update_step(
            job_id, "beats", "done", 100,
            f"{bpm_val} BPM ({resolved_bpb}/bar{' auto' if auto_sig else ''})",
            25, "Step 2/4: Beat detection complete"
        )

        # Step 3: Demucs
        whisper_input = cbr_mp3
        drums, bass = [], []
        if use_demucs:
            update_step(job_id, "demucs", "running", 5, "Loading Demucs model...", 26, "Step 3/4: Loading Demucs model...")
            stems = run_demucs_stems(job_id, cbr_mp3, job_dir, frame_ms)
            whisper_input = stems["vocals_path"]
            drums = stems["drums"]
            bass = stems["bass"]

        # Step 4: Whisper & Phonemes
        update_step(
            job_id, "whisper", "running", 15,
            f"Loading '{model_size}' model...",
            78 if use_demucs else 40,
            f"Step 4/4: Loading Whisper '{model_size}' model..."
        )
        if model_size not in LOADED_MODELS:
            logger.info(f"[Job {job_id}] Downloading/loading Whisper model: {model_size}")
            LOADED_MODELS[model_size] = whisper.load_model(model_size)

        update_step(
            job_id, "whisper", "running", 45,
            "Transcribing word timestamps...",
            85 if use_demucs else 65,
            f"Step 4/4: Transcribing lyrics with Whisper '{model_size}'..."
        )
        result = LOADED_MODELS[model_size].transcribe(whisper_input, word_timestamps=True)

        update_step(
            job_id, "whisper", "running", 88,
            "Building vowel-weighted phonemes...",
            95, "Step 4/4: Building vowel-weighted phonemes..."
        )
        phrases, words = [], []
        for seg in result.get("segments", []):
            p_text = seg["text"].strip()
            p_start, p_end = snap_ms(seg["start"], frame_ms), snap_ms(seg["end"], frame_ms)
            if p_text and p_end > p_start:
                phrases.append({"label": p_text, "start": p_start, "end": p_end})
            for w in seg.get("words", []):
                w_text = w["word"].strip()
                w_start, w_end = snap_ms(w["start"], frame_ms), snap_ms(w["end"], frame_ms)
                if w_text and w_end > w_start:
                    words.append({"label": w_text, "start": w_start, "end": w_end})

        word_models = [TimingItem(**w) for w in words]
        phonemes = [p.model_dump() for p in build_phonemes(word_models, frame_ms)]

        update_step(
            job_id, "whisper", "done", 100,
            f"{len(words)} words, {len(phonemes)} phonemes",
            100, "All steps complete!"
        )

        payload = {
            "job_id": job_id,
            "song_name": orig_base,
            "audio_url": f"/api/audio/{job_id}",
            "duration": duration,
            "bpm": bpm_val,
            "frame_ms": frame_ms,
            "beats_per_bar": resolved_bpb,
            "auto_sig": auto_sig,
            "has_xsq": has_xsq,
            "track_name": track_name,
            "beats": beats,
            "drums": drums,
            "bass": bass,
            "phrases": phrases,
            "words": words,
            "phonemes": phonemes,
        }
        finish_job(job_id, payload)

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"[Job {job_id}] FAILED:\n{tb}")
        fail_job(job_id, f"{type(e).__name__}: {str(e)}")


def build_xtiming_xml(name: str, layers: List[List[TimingItem]]) -> str:
    root = ET.Element("timings")
    timing = ET.SubElement(root, "timing", offset="0", name=name, SourceVersion="2024.01")
    for layer in layers:
        el_layer = ET.SubElement(timing, "EffectLayer")
        for item in layer:
            ET.SubElement(
                el_layer, "Effect",
                label=item.label, starttime=str(item.start), endtime=str(item.end)
            )
    return prettify_xml(root)


def build_new_xsq_xml(
    song_name: str, mp3_filename: str, duration: float, frame_ms: int,
    beats: List[TimingItem], drums: List[TimingItem], bass: List[TimingItem],
    lyric_layers: List[List[TimingItem]], track_name: str
) -> str:
    root = ET.Element(
        "xsequence", BaseChannel="0", ChanCtrlBasic="0", ChanCtrlColor="0",
        FixedPointTiming="1", ModelBlending="true"
    )
    head = ET.SubElement(root, "head")
    for k, v in {
        "version": "2024.01",
        "author": "xLights Sync Studio",
        "song": song_name,
        "sequenceTiming": f"{frame_ms} ms",
        "sequenceType": "Media",
        "mediaFile": mp3_filename,
        "sequenceDuration": f"{duration:.3f}",
    }.items():
        ET.SubElement(head, k).text = v
    ET.SubElement(head, "imageDir")
    ET.SubElement(root, "nextid").text = "1"

    palettes = ET.SubElement(root, "ColorPalettes")
    ET.SubElement(palettes, "ColorPalette").text = (
        "C_BUTTON_Palette1=#FFFFFF,C_BUTTON_Palette2=#FF0000,"
        "C_BUTTON_Palette3=#00FF00,C_BUTTON_Palette4=#0000FF,"
        "C_CHECKBOX_Palette1=1,C_CHECKBOX_Palette2=1"
    )
    effect_db = ET.SubElement(root, "EffectDB")
    ET.SubElement(effect_db, "Effect").text = "E_TEXTCTRL_Eff_On_End=0,E_TEXTCTRL_Eff_On_Start=100"

    dl = ET.SubElement(root, "DataLayers")
    ET.SubElement(
        dl, "DataLayer", lor_params="0", channel_offset="0", num_channels="0",
        num_frames="0", data="<rendered: erase-mode>", source="<auto-generated>", name="Nutcracker"
    )

    de = ET.SubElement(root, "DisplayElements")
    for t_name, active in [("Beats", "1"), ("Drums", "0"), ("Bass", "0"), (track_name, "0")]:
        ET.SubElement(de, "Element", collapsed="0", type="timing", name=t_name, visible="1", views="Master View", active=active)
    ET.SubElement(de, "Element", collapsed="0", type="model", name="All", visible="1")

    ee = ET.SubElement(root, "ElementEffects")

    def add_timing(name: str, layers: List[List[TimingItem]]):
        el = ET.SubElement(ee, "Element", type="timing", name=name)
        for layer in layers:
            el_layer = ET.SubElement(el, "EffectLayer")
            for item in layer:
                ET.SubElement(el_layer, "Effect", label=item.label, startTime=str(item.start), endTime=str(item.end))

    add_timing("Beats", [beats])
    add_timing("Drums", [drums])
    add_timing("Bass", [bass])
    add_timing(track_name, lyric_layers)

    m_all = ET.SubElement(ee, "Element", type="model", name="All")
    m_layer = ET.SubElement(m_all, "EffectLayer")
    for b in beats:
        if b.label == "1":
            ET.SubElement(m_layer, "Effect", ref="0", name="On", startTime=str(b.start), endTime=str(b.end), palette="0")

    return prettify_xml(root)


def patch_existing_xsq_xml(
    xsq_path: str, mp3_filename: str, lyric_layers: List[List[TimingItem]],
    beats: List[TimingItem], drums: List[TimingItem], bass: List[TimingItem], track_name: str
) -> str:
    tree = ET.parse(xsq_path)
    root = tree.getroot()

    media_node = root.find("./head/mediaFile")
    if media_node is not None:
        media_node.text = mp3_filename

    de = root.find("DisplayElements")
    ee = root.find("ElementEffects")

    def upsert_timing(name: str, layers: List[List[TimingItem]]):
        if de is not None and de.find(f"./Element[@type='timing'][@name='{name}']") is None:
            ET.SubElement(de, "Element", collapsed="0", type="timing", name=name, visible="1", views="Master View", active="0")
        existing = ee.find(f"./Element[@type='timing'][@name='{name}']")
        if existing is not None:
            ee.remove(existing)
        el = ET.SubElement(ee, "Element", type="timing", name=name)
        for layer in layers:
            el_layer = ET.SubElement(el, "EffectLayer")
            for item in layer:
                ET.SubElement(el_layer, "Effect", label=item.label, startTime=str(item.start), endTime=str(item.end))

    upsert_timing(track_name, lyric_layers)
    upsert_timing("Beats (Auto)", [beats])
    if drums:
        upsert_timing("Drums (Auto)", [drums])
    if bass:
        upsert_timing("Bass (Auto)", [bass])
    return prettify_xml(root)


@app.post("/api/inspect-xsq")
async def inspect_xsq(xsq: UploadFile = File(...)):
    try:
        content = await xsq.read()
        root = ET.fromstring(content)
        return inspect_xsq_root(root)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse .xsq: {e}")


@app.post("/api/analyze")
async def analyze_audio(
    mp3: UploadFile = File(...),
    xsq: Optional[UploadFile] = File(None),
    model_size: str = Form("base"),
    track_name: str = Form("Auto"),
    use_demucs: bool = Form(True),
    beats_per_bar: int = Form(0),
):
    job_id = str(uuid.uuid4())[:8]
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    orig_base = os.path.splitext(mp3.filename or "song.mp3")[0]
    raw_mp3 = os.path.join(job_dir, "raw.mp3")
    cbr_mp3 = os.path.join(job_dir, f"{orig_base}_CBR.mp3")

    with open(raw_mp3, "wb") as f:
        shutil.copyfileobj(mp3.file, f)

    frame_ms = 50
    has_xsq = False
    resolved_track_name = track_name.strip()

    if xsq and xsq.filename:
        xsq_path = os.path.join(job_dir, "original.xsq")
        with open(xsq_path, "wb") as f:
            shutil.copyfileobj(xsq.file, f)
        has_xsq = True
        try:
            root = ET.parse(xsq_path).getroot()
            info = inspect_xsq_root(root)
            frame_ms = info["frame_ms"]
            if not resolved_track_name or resolved_track_name.lower() == "auto":
                resolved_track_name = info["recommended_track"]
        except Exception as e:
            logger.warning(f"Could not parse .xsq metadata: {e}")
            frame_ms = 50

    if not resolved_track_name or resolved_track_name.lower() == "auto":
        resolved_track_name = "Lyrics"

    with open(os.path.join(job_dir, "meta.txt"), "w") as f:
        f.write(f"{orig_base}\n{frame_ms}\n{has_xsq}")

    init_job(job_id, f"Upload received ({mp3.filename}). Target lyric track: '{resolved_track_name}'.", use_demucs)

    thread = threading.Thread(
        target=process_job,
        args=(
            job_id, job_dir, orig_base, raw_mp3, cbr_mp3,
            frame_ms, has_xsq, model_size, resolved_track_name,
            use_demucs, max(0, beats_per_bar)
        ),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]


@app.get("/api/audio/{job_id}")
async def get_audio(job_id: str):
    job_dir = os.path.join(JOBS_DIR, job_id)
    for fname in os.listdir(job_dir):
        if fname.endswith("_CBR.mp3"):
            return FileResponse(os.path.join(job_dir, fname), media_type="audio/mpeg")
    raise HTTPException(status_code=404, detail="Audio not found")


@app.post("/api/export/{job_id}")
async def export_project(job_id: str, payload: ExportPayload):
    job_dir = os.path.join(JOBS_DIR, job_id)
    if not os.path.exists(job_dir):
        raise HTTPException(status_code=404, detail="Job expired or not found")

    with open(os.path.join(job_dir, "meta.txt")) as f:
        lines = f.read().splitlines()
    song_name = lines[0]
    has_xsq = lines[2] == "True"
    cbr_filename = f"{song_name}_CBR.mp3"
    cbr_path = os.path.join(job_dir, cbr_filename)

    duration = float(librosa.get_duration(path=cbr_path))
    phonemes = build_phonemes(payload.words, payload.frame_ms)
    lyric_layers = [payload.phrases, payload.words, phonemes]

    beats_xml = build_xtiming_xml("Beats", [payload.beats])
    drums_xml = build_xtiming_xml("Drums", [payload.drums])
    bass_xml = build_xtiming_xml("Bass", [payload.bass])
    lyrics_xml = build_xtiming_xml(payload.track_name, lyric_layers)
    lyrics_txt = "\n".join([p.label for p in payload.phrases])

    if has_xsq:
        xsq_filename = f"{song_name}_resynced.xsq"
        xsq_xml = patch_existing_xsq_xml(
            os.path.join(job_dir, "original.xsq"), cbr_filename,
            lyric_layers, payload.beats, payload.drums, payload.bass, payload.track_name
        )
    else:
        xsq_filename = f"{song_name}.xsq"
        xsq_xml = build_new_xsq_xml(
            song_name, cbr_filename, duration, payload.frame_ms,
            payload.beats, payload.drums, payload.bass, lyric_layers, payload.track_name
        )

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("beats.xtiming", beats_xml)
        if payload.drums:
            zf.writestr("drums.xtiming", drums_xml)
        if payload.bass:
            zf.writestr("bass.xtiming", bass_xml)
        zf.writestr("lyrics.xtiming", lyrics_xml)
        zf.writestr(f"{song_name}_lyrics.txt", lyrics_txt)
        zf.writestr(xsq_filename, xsq_xml)
        zf.write(cbr_path, arcname=cbr_filename)

    zip_buf.seek(0)
    return StreamingResponse(
        zip_buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{song_name}_xlights.zip"'},
    )


app.mount("/", StaticFiles(directory="static", html=True), name="static")
