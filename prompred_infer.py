import os
import argparse
import math
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join("/tmp", "numba_cache"))
import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
from scipy.interpolate import interp1d
from sklearn.preprocessing import StandardScaler
from transformers import Wav2Vec2Processor, Wav2Vec2Model, AutoConfig

# ------------------------------------------------------------
# Model definitions (PARAMETERIZED, not using globals)
# ------------------------------------------------------------
class ConfigurablePooling(nn.Module):
    def __init__(self, input_dim, use_attn=True, use_max=True):
        super().__init__()
        self.use_attn = use_attn
        self.use_max = use_max
        if self.use_attn:
            self.W = nn.Linear(input_dim, 128)
            self.v = nn.Linear(128, 1)
            self.tanh = nn.Tanh()
            self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        outputs = []
        if self.use_attn:
            u = self.tanh(self.W(x))
            scores = self.v(u)
            weights = self.softmax(scores)
            outputs.append(torch.sum(weights * x, dim=1))
        else:
            outputs.append(torch.mean(x, dim=1))
        if self.use_max:
            outputs.append(torch.max(x, dim=1)[0])
        return torch.cat(outputs, dim=1)

class ProminencePredictor(nn.Module):
    def __init__(
        self,
        frame_dim,
        scalar_dim,
        hidden_dim=64,
        num_layers=1,
        dropout=0.3,
        use_attn=True,
        use_max=True,
        output_scale=3.0,
        output_dim=1,
        target_mode="regression",
        use_ssl=True,
    ):
        super().__init__()
        self.target_mode = target_mode
        self.use_ssl = use_ssl
        if self.use_ssl:
            self.pooling = ConfigurablePooling(frame_dim, use_attn=use_attn, use_max=use_max)
            pooling_multiplier = 1 + (1 if use_max else 0)
            lstm_input_dim = (frame_dim * pooling_multiplier) + scalar_dim
        else:
            self.pooling = None
            lstm_input_dim = scalar_dim

        self.lstm = nn.LSTM(
            lstm_input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        self.activation = nn.Sigmoid()
        self.output_scale = float(output_scale)

    def forward(self, frames, scalars, lengths):
        """
        frames:  [B, SeqLen, MaxFrames, FrameDim]
        scalars: [B, SeqLen, ScalarDim]
        lengths: [B] (number of tokens/windows)
        """
        if self.use_ssl:
            B, S, T, F = frames.shape
            flat_frames = frames.view(-1, T, F)              # [B*S, T, F]
            pooled = self.pooling(flat_frames)               # [B*S, pooled_dim]
            word_emb = pooled.view(B, S, -1)                 # [B, S, pooled_dim]
            x = torch.cat([word_emb, scalars], dim=2)        # [B, S, pooled_dim+scalar_dim]
        else:
            x = scalars

        # Pack/pad (optional). For inference, simplest: just run as-is if you want.
        # But we keep consistent with training, using pack.
        lengths_cpu = lengths.detach().cpu()
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            x, lengths_cpu, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        out, _ = torch.nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)

        logits = self.fc(out)
        if self.target_mode == "regression":
            y = self.activation(logits) * self.output_scale
            return y.squeeze(-1)  # [B, S]
        return logits  # [B, S, C]

def labels_to_classes(labels, class_config):
    labels = np.asarray(labels, dtype=np.float32)
    return np.digitize(labels, class_config["thresholds"]).astype(np.int64)

def probs_to_classes(probs, target_mode, class_config):
    probs = np.asarray(probs, dtype=np.float32)
    if class_config.get("decision_method") != "proportion_threshold":
        return np.argmax(probs, axis=-1).astype(np.int64)
    if target_mode == "binary":
        threshold = float(class_config["prom_threshold"])
        return (probs[:, 1] >= threshold).astype(np.int64)
    if target_mode == "ternary":
        prom_prob = probs[:, 1] + probs[:, 2]
        strong_prob = probs[:, 2]
        prom_threshold = float(class_config["prom_threshold"])
        strong_threshold = float(class_config["strong_threshold"])
        out = np.zeros((len(probs),), dtype=np.int64)
        out[prom_prob >= prom_threshold] = 1
        out[strong_prob >= strong_threshold] = 2
        return out
    raise ValueError(f"Unsupported class target mode: {target_mode}")

def ordinal_probs_to_classes(probs, target_mode, class_config=None):
    probs = np.asarray(probs, dtype=np.float32)
    if target_mode == "binary":
        threshold = 0.5
        if class_config and class_config.get("decision_method") == "proportion_threshold":
            threshold = float(class_config.get("prom_threshold", threshold))
        return (probs[:, 0] >= threshold).astype(np.int64)
    if target_mode == "ternary":
        prom_threshold = 0.5
        strong_threshold = 0.5
        if class_config and class_config.get("decision_method") == "proportion_threshold":
            prom_threshold = float(class_config.get("prom_threshold", prom_threshold))
            strong_threshold = float(class_config.get("strong_threshold", strong_threshold))
        out = np.zeros((len(probs),), dtype=np.int64)
        out[probs[:, 0] >= prom_threshold] = 1
        out[probs[:, 1] >= strong_threshold] = 2
        return out
    raise ValueError(f"Unsupported class target mode: {target_mode}")

def ordinal_probs_to_class_probs(probs, target_mode):
    probs = np.asarray(probs, dtype=np.float32)
    if target_mode == "binary":
        return np.concatenate([1.0 - probs[:, 0:1], probs[:, 0:1]], axis=1).clip(0.0, 1.0)
    if target_mode == "ternary":
        p_gt0 = probs[:, 0]
        p_gt1 = np.minimum(probs[:, 1], p_gt0)
        p0 = 1.0 - p_gt0
        p1 = p_gt0 - p_gt1
        p2 = p_gt1
        return np.stack([p0, p1, p2], axis=1).clip(0.0, 1.0)
    raise ValueError(f"Unsupported class target mode: {target_mode}")

# ------------------------------------------------------------
# Pitch shape feature
# ------------------------------------------------------------
def get_pitch_shape_coeffs(f0_seq):
    valid_mask = ~np.isnan(f0_seq)
    if np.sum(valid_mask) < 3:
        return [0.0, 0.0, 0.0, 0.0]

    idx = np.arange(len(f0_seq))
    valid_idx = idx[valid_mask]
    valid_vals = f0_seq[valid_mask]

    interp_func = interp1d(valid_idx, valid_vals, kind="linear", fill_value="extrapolate")
    f0_interp = interp_func(idx)

    t_norm = np.linspace(-1, 1, len(f0_interp))
    coeffs, residuals, _, _, _ = np.polyfit(t_norm, f0_interp, 2, full=True)
    mse_error = (residuals[0] / len(f0_interp)) if len(residuals) > 0 else 0.0

    return [float(coeffs[0]), float(coeffs[1]), float(coeffs[2]), float(mse_error)]

# ------------------------------------------------------------
# Praat writers
# ------------------------------------------------------------
def write_praat_sound(frame_values, dx, sound_path):
    nx = len(frame_values)
    xmin = 0.0
    xmax = nx * dx
    x1 = dx / 2.0

    lines = []
    lines.append('File type = "ooTextFile"')
    lines.append('Object class = "Sound 2"')
    lines.append("")
    lines.append(f"xmin = {xmin}")
    lines.append(f"xmax = {xmax}")
    lines.append(f"nx = {nx}")
    lines.append(f"dx = {dx}")
    lines.append(f"x1 = {x1}")
    lines.append("ymin = 1")
    lines.append("ymax = 1")
    lines.append("ny = 1")
    lines.append("dy = 1")
    lines.append("y1 = 1")
    lines.append("z [] []:")
    lines.append("    z [1]:")
    for i, v in enumerate(frame_values, start=1):
        lines.append(f"        z [1] [{i}] = {float(v)}")

    with open(sound_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def write_textgrid_interval_tier(intervals, tg_path, xmax, tier_name="labels"):
    """
    intervals: list of (start,end,text), must be non-overlapping. We will fill gaps with empty intervals.
    """
    intervals = sorted(intervals, key=lambda x: x[0])
    filled = []
    cur = 0.0
    for s, e, txt in intervals:
        s = float(s); e = float(e)
        if s > cur:
            filled.append((cur, s, ""))
        filled.append((s, e, str(txt).replace('"', '""')))
        cur = e
    if cur < xmax:
        filled.append((cur, xmax, ""))

    n = len(filled)
    lines = []
    lines.append('File type = "ooTextFile"')
    lines.append('Object class = "TextGrid"')
    lines.append("")
    lines.append("xmin = 0")
    lines.append(f"xmax = {xmax}")
    lines.append("tiers? <exists>")
    lines.append("size = 1")
    lines.append("item []:")
    lines.append("    item [1]:")
    lines.append('        class = "IntervalTier"')
    lines.append(f'        name = "{tier_name}"')
    lines.append("        xmin = 0")
    lines.append(f"        xmax = {xmax}")
    lines.append(f"        intervals: size = {n}")

    for i, (s, e, txt) in enumerate(filled, start=1):
        lines.append(f"        intervals [{i}]:")
        lines.append(f"            xmin = {s}")
        lines.append(f"            xmax = {e}")
        lines.append(f'            text = "{txt}"')

    with open(tg_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def write_textgrid_point_tier(points, tg_path, xmax, tier_name="segments"):
    """
    points: list of (time, label)
    Useful when windows overlap (IntervalTier can't represent overlaps).
    """
    points = sorted(points, key=lambda x: x[0])
    n = len(points)
    lines = []
    lines.append('File type = "ooTextFile"')
    lines.append('Object class = "TextGrid"')
    lines.append("")
    lines.append("xmin = 0")
    lines.append(f"xmax = {xmax}")
    lines.append("tiers? <exists>")
    lines.append("size = 1")
    lines.append("item []:")
    lines.append("    item [1]:")
    lines.append('        class = "TextTier"')
    lines.append(f'        name = "{tier_name}"')
    lines.append("        xmin = 0")
    lines.append(f"        xmax = {xmax}")
    lines.append(f"        points: size = {n}")

    for i, (t, lab) in enumerate(points, start=1):
        lab = str(lab).replace('"', '""')
        lines.append(f"        points [{i}]:")
        lines.append(f"            number = {float(t)}")
        lines.append(f'            mark = "{lab}"')

    with open(tg_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# ------------------------------------------------------------
# Feature extraction for arbitrary segments
# ------------------------------------------------------------
def extract_segment_features(
    wav_path,
    segments,
    processor,
    w2v_model,
    use_ssl,
    use_raw_pitch,
    use_pitch_shape,
    use_scalars,
    max_frames_per_word,
    device,
):
    """
    segments: list of (start,end,label,obs_rating_or_None)
    returns:
      frames_arr:  [N, max_frames_per_word, frame_dim]
      scalars_arr: [N, scalar_dim]
      labels:      list of labels (strings)
      starts, ends lists
      obs_ratings  list (float or np.nan)
      T_frames: total w2v frames in file
    """

    y, sr = librosa.load(wav_path, sr=16000)
    duration = float(librosa.get_duration(y=y, sr=sr))

    # Assume ~50 fps for wav2vec2 (20ms). Keep consistent with your training.
    MODEL_FPS = 50.0
    FRAME_DUR = 1.0 / MODEL_FPS

    # Acoustic features aligned to same hop (HOP=320 @16kHz => 50 fps)
    HOP = 320
    f0_raw, _, _ = librosa.pyin(
        y, fmin=50, fmax=600, sr=sr, frame_length=1024, hop_length=HOP
    )
    rms_raw = librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0]
    cent_raw = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=1024, hop_length=HOP)[0]

    if use_ssl:
        inputs = processor(y, sampling_rate=16000, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = w2v_model(**inputs)
        w2v_frames = outputs.last_hidden_state.squeeze(0).cpu().numpy()  # [T, D]
        min_len = min(len(w2v_frames), len(f0_raw), len(rms_raw), len(cent_raw))
        w2v_frames = w2v_frames[:min_len]
    else:
        w2v_frames = None
        min_len = min(len(f0_raw), len(rms_raw), len(cent_raw))
    f0_raw = f0_raw[:min_len]
    rms_raw = rms_raw[:min_len]
    cent_raw = cent_raw[:min_len]

    T_total = min_len
    frame_dim = (w2v_frames.shape[1] + (1 if use_raw_pitch else 0)) if use_ssl else 1

    frames_out = []
    scalars_out = []
    starts_out, ends_out = [], []
    labels_out = []
    obs_out = []

    for (start, end, label, obs) in segments:
        start = max(0.0, float(start))
        end = min(duration, float(end))
        if end <= start:
            continue

        si = int(start * MODEL_FPS)
        ei = int(end * MODEL_FPS)

        if si >= min_len:
            continue
        if ei > min_len:
            ei = min_len
        if si >= ei:
            si = min(si, min_len - 1)
            ei = si + 1

        # Frames slice
        if use_ssl:
            curr_w2v = w2v_frames[si:ei]
        else:
            curr_w2v = np.zeros((ei - si, frame_dim), dtype=np.float32)

        if use_raw_pitch and use_ssl:
            f0_seg = f0_raw[si:ei]
            f0_num = np.nan_to_num(f0_seg).reshape(-1, 1)
            curr_frames = np.concatenate([curr_w2v, f0_num], axis=1)
        else:
            curr_frames = curr_w2v

        # Pad/crop to fixed length
        if len(curr_frames) > max_frames_per_word:
            s = (len(curr_frames) - max_frames_per_word) // 2
            curr_frames = curr_frames[s : s + max_frames_per_word]
        else:
            pad = max_frames_per_word - len(curr_frames)
            curr_frames = np.pad(curr_frames, ((0, pad), (0, 0)), mode="constant")

        # Scalars
        dur = end - start
        log_dur = math.log(dur + 1e-6)

        rms_seg = rms_raw[si:ei]
        cent_seg = cent_raw[si:ei]
        rms_mean = float(np.mean(rms_seg)) if len(rms_seg) else 0.0
        rms_max = float(np.max(rms_seg)) if len(rms_seg) else 0.0
        cent_mean = float(np.mean(cent_seg)) if len(cent_seg) else 0.0

        # Pitch features
        f0_seg = f0_raw[si:ei]
        if use_pitch_shape:
            pitch_feats = get_pitch_shape_coeffs(f0_seg)
        else:
            if len(f0_seg) == 0 or np.all(np.isnan(f0_seg)):
                pitch_feats = [0.0, 0.0, 0.0]
            else:
                pitch_feats = [
                    float(np.nanmean(f0_seg)),
                    float(np.nanstd(f0_seg)),
                    float(np.nanmax(f0_seg) - np.nanmin(f0_seg)),
                ]

        if use_scalars:
            scalar_vec = [log_dur, rms_mean, rms_max, cent_mean] + pitch_feats
        else:
            scalar_vec = [log_dur]  # minimal

        frames_out.append(curr_frames.astype(np.float32))
        scalars_out.append(np.array(scalar_vec, dtype=np.float32))
        starts_out.append(start)
        ends_out.append(end)
        labels_out.append(str(label))
        obs_out.append(np.nan if obs is None else float(obs))

    return (
        np.array(frames_out, dtype=np.float32),
        np.array(scalars_out, dtype=np.float32),
        labels_out,
        np.array(starts_out, dtype=np.float32),
        np.array(ends_out, dtype=np.float32),
        np.array(obs_out, dtype=np.float32),
        min_len,
        FRAME_DUR,
    )

# ------------------------------------------------------------
# Build segments
# ------------------------------------------------------------
def segments_from_csv(csv_path):
    """
    Robust CSV loader.

    Accepts:
      - With header:
          start,end,word,rating
          start_time,end_time,word
          start_time,end_time,word,rating
      - Without header:
          start,end,word,rating
          start,end,word
    """

    # First try reading with header detection
    df = pd.read_csv(csv_path)

    # Normalize column names (lowercase, strip spaces)
    df.columns = [c.strip().lower() for c in df.columns]

    # Case 1: header exists and uses start_time / end_time
    if "start_time" in df.columns and "end_time" in df.columns:
        df = df.rename(columns={
            "start_time": "start",
            "end_time": "end"
        })

    # Case 2: header exists and uses start / end already
    if "start" in df.columns and "end" in df.columns and "word" in df.columns:
        # rating may or may not exist
        if "rating" not in df.columns:
            df["rating"] = np.nan
        segs = []
        for _, r in df.iterrows():
            segs.append((
                float(r["start"]),
                float(r["end"]),
                str(r["word"]),
                None if pd.isna(r["rating"]) else float(r["rating"])
            ))
        return segs, df

    # If we reach here, likely no header → reload without header
    df = pd.read_csv(csv_path, header=None)

    if df.shape[1] == 4:
        df.columns = ["start", "end", "word", "rating"]
    elif df.shape[1] == 3:
        df.columns = ["start", "end", "word"]
        df["rating"] = np.nan
    else:
        raise ValueError("CSV format not recognized. Expect 3 or 4 columns.")

    segs = []
    for _, r in df.iterrows():
        segs.append((
            float(r["start"]),
            float(r["end"]),
            str(r["word"]),
            None if pd.isna(r["rating"]) else float(r["rating"])
        ))

    return segs, df

def _segments_from_csv(csv_path):
    df = pd.read_csv(csv_path, header=None, names=["start", "end", "word", "rating"])
    segs = []
    for _, r in df.iterrows():
        segs.append((float(r["start"]), float(r["end"]), str(r["word"]), float(r["rating"])))
    return segs, df

def segments_from_windows(duration, interval=0.4, overlap=0.1):
    step = max(1e-6, interval - overlap)
    segs = []
    t = 0.0
    k = 1
    while t < duration:
        s = t
        e = min(duration, t + interval)
        segs.append((s, e, str(k), None))
        k += 1
        t += step
        if e >= duration:
            break
    return segs

def _find_matching_csv_for_wav(wav_path):
    base_no_ext = os.path.splitext(wav_path)[0]
    csv_path = base_no_ext + ".csv"
    if os.path.exists(csv_path):
        return csv_path

    # Fallback for case variants like .CSV
    folder = os.path.dirname(wav_path) or "."
    target = os.path.basename(base_no_ext).lower()
    for name in os.listdir(folder):
        stem, ext = os.path.splitext(name)
        if stem.lower() == target and ext.lower() == ".csv":
            return os.path.join(folder, name)
    return None

def discover_wav_csv_pairs(input_dir):
    pairs = []
    missing_csv = []

    for root, _, files in os.walk(input_dir):
        for name in files:
            if not name.lower().endswith(".wav"):
                continue
            wav_path = os.path.join(root, name)
            csv_path = _find_matching_csv_for_wav(wav_path)
            if csv_path is None:
                missing_csv.append(wav_path)
            else:
                pairs.append((wav_path, csv_path))

    pairs.sort()
    missing_csv.sort()
    return pairs, missing_csv

def _moving_average_1d(x, win):
    if win <= 1:
        return x
    kernel = np.ones((win,), dtype=np.float32) / float(win)
    return np.convolve(x, kernel, mode="same")

def _frame_energy_mask(
    y,
    sr,
    total_frames,
    frame_length=1024,
    hop_length=320,
    rms_db_thresh=None,
    rms_db_percentile=20.0,
):
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    rms = np.maximum(rms, 1e-10)
    rms_db = 20.0 * np.log10(rms)

    if len(rms_db) < total_frames:
        if len(rms_db) == 0:
            rms_db = np.full((total_frames,), -120.0, dtype=np.float32)
        else:
            pad = np.full((total_frames - len(rms_db),), float(rms_db[-1]), dtype=np.float32)
            rms_db = np.concatenate([rms_db.astype(np.float32), pad], axis=0)
    else:
        rms_db = rms_db[:total_frames].astype(np.float32)

    if rms_db_thresh is None:
        thresh = float(np.percentile(rms_db, rms_db_percentile))
    else:
        thresh = float(rms_db_thresh)

    return (rms_db >= thresh), rms_db, thresh

def _librosa_vad_mask(
    y,
    sr,
    total_frames,
    top_db=35.0,
    frame_length=1024,
    hop_length=320,
):
    intervals = librosa.effects.split(
        y,
        top_db=float(top_db),
        frame_length=frame_length,
        hop_length=hop_length,
    )

    mask = np.zeros((total_frames,), dtype=bool)
    model_fps = float(sr) / float(hop_length)  # 50fps for 16k/320
    for s, e in intervals:
        i0 = int((float(s) / float(sr)) * model_fps)
        i1 = int(np.ceil((float(e) / float(sr)) * model_fps))
        i0 = max(0, min(i0, total_frames))
        i1 = max(0, min(i1, total_frames))
        if i1 > i0:
            mask[i0:i1] = True
    return mask


@torch.no_grad()
def average_predictions(frames, scalars, members, device, use_raw_pitch, target_mode, class_head):
    shared_frames = torch.tensor(frames, dtype=torch.float32, device=device).unsqueeze(0)
    lengths = torch.tensor([len(frames)], dtype=torch.long, device=device)
    predictions = []
    for model, scalar_scaler, frame_scaler in members:
        scalars_norm = scalar_scaler.transform(scalars.copy()).astype(np.float32)
        scalars_t = torch.tensor(scalars_norm, dtype=torch.float32, device=device).unsqueeze(0)
        frames_t = shared_frames
        if use_raw_pitch and frame_scaler is not None:
            frames_norm = frames.copy()
            frames_norm[:, :, -1] = frame_scaler.transform(
                frames_norm[:, :, -1].reshape(-1, 1)
            ).reshape(frames.shape[:2])
            frames_t = torch.tensor(frames_norm, dtype=torch.float32, device=device).unsqueeze(0)

        outputs = model(frames_t, scalars_t, lengths).squeeze(0)
        if target_mode != "regression":
            outputs = torch.sigmoid(outputs) if class_head == "ordinal" else torch.softmax(outputs, dim=-1)
        predictions.append(outputs.cpu().numpy())

    return predictions[0] if len(predictions) == 1 else np.mean(np.stack(predictions), axis=0)


def run_inference_for_file(
    wav_path,
    csv_path,
    args,
    processor,
    w2v_model,
    model,
    scalar_scaler,
    frame_scaler,
    use_ssl,
    use_raw_pitch,
    use_pitch_shape,
    use_scalars,
    max_frames_per_word,
    scalar_dim,
    device,
    target_mode="regression",
    class_config=None,
    class_head="softmax",
    out_csv_override=None,
    inplace=False,
    batch_mode=False,
    ensemble_members=(),
):
    # ----- Build segments -----
    if csv_path:
        segs, _ = segments_from_csv(csv_path)
        mode = "csv"
    else:
        duration = float(librosa.get_duration(path=wav_path))
        segs = segments_from_windows(duration, args.interval, args.overlap)
        mode = "windows"

    # ----- Extract features for segments -----
    frames_arr, scalars_arr, labels, starts, ends, obs, T_total, frame_dur = extract_segment_features(
        wav_path,
        segs,
        processor,
        w2v_model,
        use_ssl,
        use_raw_pitch,
        use_pitch_shape,
        use_scalars,
        max_frames_per_word,
        device,
    )

    if len(labels) == 0:
        raise RuntimeError(f"No valid segments extracted: {wav_path}")

    members = ((model, scalar_scaler, frame_scaler), *ensemble_members)
    averaged = average_predictions(
        frames_arr, scalars_arr[:, :scalar_dim], members, device, use_ssl and use_raw_pitch,
        target_mode, class_head,
    )
    if target_mode == "regression":
        preds = averaged
        probs = None
        pred_class = None
    elif class_head == "ordinal":
        pred_class = ordinal_probs_to_classes(averaged, target_mode, class_config)
        probs = ordinal_probs_to_class_probs(averaged, target_mode)
        preds = pred_class.astype(np.float32)
    else:
        probs = averaged
        pred_class = probs_to_classes(probs, target_mode, class_config)
        preds = pred_class.astype(np.float32)

    # ----- Optional non-speech mitigation (energy mask / VAD / smoothing) -----
    final_mask = np.ones((T_total,), dtype=bool)
    mitigation_used = False

    if args.suppress_silence or args.use_vad:
        y_mask, sr_mask = librosa.load(wav_path, sr=16000)

        if args.suppress_silence:
            energy_mask, _, used_thresh = _frame_energy_mask(
                y=y_mask,
                sr=sr_mask,
                total_frames=T_total,
                frame_length=1024,
                hop_length=320,
                rms_db_thresh=args.rms_db_thresh,
                rms_db_percentile=args.rms_db_percentile,
            )
            final_mask &= energy_mask
            mitigation_used = True
            print(f"[Info] Energy mask threshold for {wav_path}: {used_thresh:.2f} dB")

        if args.use_vad:
            vad_mask = _librosa_vad_mask(
                y=y_mask,
                sr=sr_mask,
                total_frames=T_total,
                top_db=args.vad_top_db,
                frame_length=1024,
                hop_length=320,
            )
            final_mask &= vad_mask
            mitigation_used = True
            print(f"[Info] VAD mask applied for {wav_path} (top_db={args.vad_top_db})")

        # Segment-level suppression so CSV predictions match masked curve behavior.
        model_fps = 50.0
        for i, (s, e) in enumerate(zip(starts, ends)):
            i0 = int(float(s) * model_fps)
            i1 = int(float(e) * model_fps)
            i0 = max(0, min(i0, T_total))
            i1 = max(0, min(i1, T_total))
            if i1 <= i0:
                i1 = min(T_total, i0 + 1)
            seg_mask = final_mask[i0:i1]
            speech_ratio = float(np.mean(seg_mask)) if len(seg_mask) else 0.0
            if speech_ratio < args.silence_zero_thresh:
                preds[i] = 0.0
                if pred_class is not None:
                    pred_class[i] = 0
                    probs[i, :] = 0.0
                    probs[i, 0] = 1.0
            else:
                if target_mode == "regression":
                    preds[i] = preds[i] * speech_ratio

    # ----- Output CSV -----
    if inplace:
        if mode != "csv":
            raise RuntimeError("--inplace requires CSV-based inference.")
        out_csv = csv_path
        if target_mode == "regression":
            out_df = pd.DataFrame({
                "start": starts,
                "end": ends,
                "word": labels,
                "predicted_rating": preds,
            })
        else:
            class_names = class_config.get("class_names", [str(i) for i in range(probs.shape[1])])
            out_df = pd.DataFrame({
                "start": starts,
                "end": ends,
                "word": labels,
                "predicted_class": pred_class,
                "predicted_label": [class_names[int(c)] for c in pred_class],
                "predicted_prob": np.max(probs, axis=1),
            })
    else:
        out_csv = out_csv_override
        if out_csv is None:
            out_csv = f"{os.path.splitext(wav_path)[0]}_pred.csv"
        if target_mode == "regression":
            out_df = pd.DataFrame({
                "start": starts,
                "end": ends,
                "label": labels,
                "pred": preds,
            })
        else:
            class_names = class_config.get("class_names", [str(i) for i in range(probs.shape[1])])
            out_df = pd.DataFrame({
                "start": starts,
                "end": ends,
                "label": labels,
                "pred_class": pred_class,
                "pred_label": [class_names[int(c)] for c in pred_class],
                "pred_prob": np.max(probs, axis=1),
            })
            for class_idx, class_name in enumerate(class_names):
                out_df[f"prob_{class_idx}_{class_name}"] = probs[:, class_idx]
        if mode == "csv":
            out_df["obs"] = obs
            if target_mode != "regression" and class_config.get("thresholds") is not None:
                valid_obs = np.isfinite(obs)
                obs_class = np.full(obs.shape, np.nan, dtype=np.float32)
                obs_class[valid_obs] = labels_to_classes(obs[valid_obs], class_config)
                out_df["obs_class"] = obs_class

    out_df.to_csv(out_csv, index=False, header=not args.no_header)
    print(f"[Wrote] {out_csv}")

    # ----- Build full frame curve (for Praat Sound) -----
    acc = np.zeros((T_total,), dtype=np.float32)
    cnt = np.zeros((T_total,), dtype=np.float32)

    model_fps = 50.0
    for s, e, p in zip(starts, ends, preds):
        i0 = int(float(s) * model_fps)
        i1 = int(float(e) * model_fps)
        i0 = max(0, min(i0, T_total))
        i1 = max(0, min(i1, T_total))
        if i1 <= i0:
            i1 = min(T_total, i0 + 1)
        acc[i0:i1] += float(p)
        cnt[i0:i1] += 1.0

    curve = np.zeros_like(acc)
    np.divide(acc, cnt, out=curve, where=cnt > 0)
    if mitigation_used:
        curve = curve * final_mask.astype(np.float32)

    if args.smooth_ms > 0:
        win = int(round((args.smooth_ms / 1000.0) / frame_dur))
        if win > 1:
            if win % 2 == 0:
                win += 1
            curve = _moving_average_1d(curve, win).astype(np.float32)
            if mitigation_used:
                curve = curve * final_mask.astype(np.float32)

    # ----- Praat output -----
    if args.praat:
        wavroot = os.path.splitext(wav_path)[0]
        if args.out_prefix:
            prefix = args.out_prefix
            if batch_mode:
                prefix = f"{args.out_prefix}_{os.path.basename(wavroot)}"
        else:
            prefix = wavroot
        xmax = float(T_total) * frame_dur

        tg_path = f"{prefix}_pred.TextGrid"
        snd_path = f"{prefix}_prom.Sound"

        if mode == "csv":
            intervals = [(s, e, lab) for s, e, lab in zip(starts, ends, labels)]
            write_textgrid_interval_tier(intervals, tg_path, xmax, tier_name="words")
        else:
            points = [((float(s) + float(e)) / 2.0, lab) for s, e, lab in zip(starts, ends, labels)]
            write_textgrid_point_tier(points, tg_path, xmax, tier_name="segments")

        write_praat_sound(curve.tolist(), frame_dur, snd_path)
        print(f"[Wrote] {tg_path}")
        print(f"[Wrote] {snd_path}")

# ------------------------------------------------------------
# Main inference
# ------------------------------------------------------------
def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})

    W2V_MODEL_NAME = cfg.get("W2V_MODEL_NAME", "facebook/wav2vec2-base-960h")
    USE_SSL = bool(cfg.get("USE_SSL", True))
    USE_RAW_PITCH = bool(cfg.get("USE_RAW_PITCH", False))
    USE_PITCH_SHAPE = bool(cfg.get("USE_PITCH_SHAPE", True))
    USE_SCALARS = bool(cfg.get("USE_SCALARS", True))
    USE_ATTENTION = bool(cfg.get("USE_ATTENTION", True))
    USE_MAX_POOLING = bool(cfg.get("USE_MAX_POOLING", True))

    MAX_FRAMES_PER_WORD = int(cfg.get("MAX_FRAMES_PER_WORD", 50))
    if "FRAME_DIM" in cfg:
        FRAME_DIM = int(cfg["FRAME_DIM"])
    elif not USE_SSL:
        FRAME_DIM = 1
    else:
        FRAME_DIM = int(AutoConfig.from_pretrained(W2V_MODEL_NAME).hidden_size + (1 if USE_RAW_PITCH else 0))
    SCALAR_DIM = int(cfg.get("SCALAR_DIM", 8))
    HIDDEN_DIM = int(cfg.get("HIDDEN_DIM", 64))
    NUM_LAYERS = int(cfg.get("NUM_LAYERS", 1))
    DROPOUT = float(cfg.get("DROPOUT", 0.3))
    OUTPUT_SCALE = float(cfg.get("OUTPUT_SCALE", cfg.get("output_scale", 3.0)))  # default matches your current training
    TARGET_MODE = cfg.get("TARGET_MODE", "regression")
    CLASS_CONFIG = cfg.get("CLASS_CONFIG", None)
    CLASS_HEAD = cfg.get("CLASS_HEAD", "softmax")

    if TARGET_MODE != "regression" and not CLASS_CONFIG:
        raise SystemExit(f"{path}: classifier checkpoint is missing CLASS_CONFIG.")
    if TARGET_MODE == "regression":
        default_output_dim = 1
    elif CLASS_HEAD == "ordinal":
        default_output_dim = int(CLASS_CONFIG["num_classes"]) - 1
    else:
        default_output_dim = int(CLASS_CONFIG["num_classes"])
    OUTPUT_DIM = int(cfg.get("OUTPUT_DIM", default_output_dim))

    scalar_scaler = ckpt["scalar_scaler"]
    frame_scaler = ckpt.get("frame_scaler", None)

    model = ProminencePredictor(
        frame_dim=FRAME_DIM,
        scalar_dim=SCALAR_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        use_attn=USE_ATTENTION,
        use_max=USE_MAX_POOLING,
        output_scale=OUTPUT_SCALE,
        output_dim=OUTPUT_DIM,
        target_mode=TARGET_MODE,
        use_ssl=USE_SSL,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    settings = {
        "w2v_model_name": W2V_MODEL_NAME if USE_SSL else None,
        "frame_dim": FRAME_DIM,
        "output_dim": OUTPUT_DIM,
        "output_scale": OUTPUT_SCALE if TARGET_MODE == "regression" else None,
        "use_ssl": USE_SSL,
        "use_raw_pitch": USE_RAW_PITCH,
        "use_pitch_shape": USE_PITCH_SHAPE,
        "use_scalars": USE_SCALARS,
        "max_frames_per_word": MAX_FRAMES_PER_WORD,
        "scalar_dim": SCALAR_DIM,
        "target_mode": TARGET_MODE,
        "class_config": CLASS_CONFIG if TARGET_MODE != "regression" else None,
        "class_head": CLASS_HEAD if TARGET_MODE != "regression" else "softmax",
    }
    return (model, scalar_scaler, frame_scaler), settings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint", action="append", required=True,
        help="Saved .pt checkpoint from training (--mode all); repeat to average predictions",
    )
    ap.add_argument("--wav", default=None, help="Single wav file")
    ap.add_argument("--input_dir", default=None, help="Recursively process wav/csv pairs under this directory")
    ap.add_argument("--csv", default=None, help="Optional CSV: start,end,word,rating (no header)")
    ap.add_argument("--interval", type=float, default=0.4, help="Window length if no CSV")
    ap.add_argument("--overlap", type=float, default=0.1, help="Window overlap if no CSV")
    ap.add_argument("--out_csv", default=None, help="Output CSV path (default: <wavbase>_pred.csv)")
    ap.add_argument("--inplace", action="store_true", help="Directory mode only: overwrite input CSVs with start,end,word,predicted_rating")
    ap.add_argument("--no_header", action="store_true", help="Write output CSV without a header row")
    ap.add_argument("--suppress_silence", action="store_true", help="Apply energy-based masking of non-speech regions")
    ap.add_argument("--rms_db_thresh", type=float, default=None, help="Absolute RMS threshold in dB for --suppress_silence (default: adaptive percentile)")
    ap.add_argument("--rms_db_percentile", type=float, default=20.0, help="Adaptive RMS threshold percentile for --suppress_silence when --rms_db_thresh is not set")
    ap.add_argument("--use_vad", action="store_true", help="Apply optional librosa-based VAD mask")
    ap.add_argument("--vad_top_db", type=float, default=35.0, help="VAD top_db for --use_vad (higher = stricter silence rejection)")
    ap.add_argument("--silence_zero_thresh", type=float, default=0.2, help="Zero segment prediction if speech-mask ratio falls below this value")
    ap.add_argument("--smooth_ms", type=float, default=0.0, help="Optional moving-average smoothing in milliseconds for output prominence curve")
    ap.add_argument("--praat", action="store_true", help="Write Praat TextGrid + prominence Sound")
    ap.add_argument("--out_prefix", default=None, help="Output prefix for Praat files (default: <wavbase>)")
    args = ap.parse_args()

    if bool(args.wav) == bool(args.input_dir):
        raise SystemExit("Specify exactly one of --wav or --input_dir.")
    if args.inplace and not args.input_dir:
        raise SystemExit("--inplace is only supported with --input_dir.")
    if args.input_dir and args.csv:
        raise SystemExit("--csv is only supported with --wav.")
    if args.input_dir and args.out_csv:
        raise SystemExit("--out_csv is only supported with --wav.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    first, *extra_paths = args.checkpoint
    member, settings = load_checkpoint(first, device)
    extra_members = []
    for path in extra_paths:
        other_member, other_settings = load_checkpoint(path, device)
        mismatches = [key for key, value in settings.items() if other_settings[key] != value]
        if mismatches:
            raise SystemExit(f"Cannot ensemble {path} with {first}: different {', '.join(mismatches)}.")
        extra_members.append(other_member)
    if extra_members:
        print(f"[Info] Averaging predictions from {1 + len(extra_members)} checkpoints.")

    # ----- Load wav2vec2 -----
    if settings["use_ssl"]:
        W2V_MODEL_NAME = settings["w2v_model_name"]
        print(f"[Info] Loading W2V: {W2V_MODEL_NAME}")
        processor = Wav2Vec2Processor.from_pretrained(W2V_MODEL_NAME)
        w2v_model = Wav2Vec2Model.from_pretrained(W2V_MODEL_NAME).to(device)
        w2v_model.eval()
    else:
        print("[Info] No SSL backbone: using scalar PiSh features only.")
        processor = None
        w2v_model = None

    model, scalar_scaler, frame_scaler = member
    inference_options = {
        key: value
        for key, value in settings.items()
        if key not in {"w2v_model_name", "frame_dim", "output_dim", "output_scale"}
    }
    inference_options.update(
        args=args,
        processor=processor,
        w2v_model=w2v_model,
        model=model,
        scalar_scaler=scalar_scaler,
        frame_scaler=frame_scaler,
        device=device,
        ensemble_members=extra_members,
    )

    if args.input_dir:
        pairs, missing_csv = discover_wav_csv_pairs(args.input_dir)
        if len(pairs) == 0:
            raise SystemExit(f"No wav/csv pairs found under: {args.input_dir}")

        print(f"[Info] Found {len(pairs)} wav/csv pairs under {args.input_dir}")
        if missing_csv:
            print(f"[Info] Skipping {len(missing_csv)} wav file(s) without matching CSV.")
            for path in missing_csv:
                print(f"  [Skip] {path}")

        if args.inplace:
            print("[Info] --inplace enabled: matched CSV files will be overwritten.")

        ok = 0
        failed = 0
        for wav_path, csv_path in pairs:
            try:
                run_inference_for_file(
                    wav_path=wav_path,
                    csv_path=csv_path,
                    out_csv_override=None,
                    inplace=args.inplace,
                    batch_mode=True,
                    **inference_options,
                )
                ok += 1
            except Exception as exc:
                failed += 1
                print(f"[Error] {wav_path}: {exc}")

        print(f"[Summary] processed={ok}, failed={failed}, skipped_no_csv={len(missing_csv)}")
    else:
        run_inference_for_file(
            wav_path=args.wav,
            csv_path=args.csv,
            out_csv_override=args.out_csv,
            inplace=False,
            batch_mode=False,
            **inference_options,
        )

if __name__ == "__main__":
    main()
