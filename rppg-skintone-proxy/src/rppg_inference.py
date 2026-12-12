"""
rPPG Skin-Tone Bias Study — Zero-cache inference script (v3)
Runs DeepPhys, PhysNet, EfficientPhys on GPU with no disk cache.
Skips models already completed (checks for existing CSV).

"""

import os, sys, glob, inspect
import cv2
import numpy as np
import pandas as pd
import torch
import scipy.signal
from scipy.signal import butter, filtfilt
from tqdm import tqdm

FS         = 15
IMG_SIZE   = 72     # confirmed via configs/train_configs/PURE_PURE_*_BASIC.yaml
                     # RESIZE H/W is 72 for DeepPhys, PhysNet, and EfficientPhys alike
CHUNK_LEN  = 180    # was 160 — toolbox's actual PURE configs use ClipLength180
                     # (confirmed via cache-path naming in real inference runs:
                     # SizeW72_SizeH72_ClipLength180, matching IMG_SIZE=72)
FRAME_DEPTH = 10     # EfficientPhys TSM requirement
LOW_PASS   = 0.75   # was 0.6 — toolbox's own source recommends 0.75 over the default
HIGH_PASS  = 2.5    # was 3.3 — toolbox's own source recommends 2.5 over the default
COUNTRIES  = ["India", "Sierra_Leone"]
REGIONS    = ["forehead", "leftcheek", "rightcheek"]
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# ── Preprocessing: use the toolbox's own tested functions ──────────────────
sys.path.insert(0, TOOLBOX_PATH)
from dataset.data_loader.BaseLoader import BaseLoader

_diff_fn = getattr(BaseLoader, 'diff_normalize_data', None)
_std_fn  = getattr(BaseLoader, 'standardized_data', None)

if _diff_fn is not None and _std_fn is not None:
    print("Using toolbox's own BaseLoader.diff_normalize_data / standardized_data")
    print("  diff signature:", inspect.signature(_diff_fn))
    print("  std  signature:", inspect.signature(_std_fn))

    def diff_normalize(frames):
        # frames expected as float32 array (N, H, W, C), 0-255 scale
        return _diff_fn(frames)

    def standardize(frames):
        return _std_fn(frames)
else:
    print("WARNING: could not find BaseLoader.diff_normalize_data / "
          "standardized_data under those exact names.")
    print("  Available BaseLoader attrs:",
          [a for a in dir(BaseLoader) if not a.startswith('_')])
    print("  Falling back to a corrected manual implementation — "
          "VERIFY this matches BaseLoader's actual logic before trusting results.")

    def diff_normalize(frames):
        """Corrected fallback: matches toolbox's diff_normalize_data —
        (f2-f1)/(f2+f1+eps), rescaled by global std, padded to preserve
        frame count."""
        n = frames.shape[0]
        d = np.zeros_like(frames, dtype=np.float32)
        for j in range(n - 1):
            d[j] = (frames[j+1] - frames[j]) / (frames[j+1] + frames[j] + 1e-7)
        d = d / (np.std(d) + 1e-7)
        d[np.isnan(d)] = 0
        return d

    def standardize(frames):
        """Corrected fallback: global mean/std (not per-channel)."""
        frames = frames - np.mean(frames)
        frames = frames / (np.std(frames) + 1e-7)
        frames[np.isnan(frames)] = 0
        return frames


def load_video_frames(path, img_size=IMG_SIZE):
    """Returns raw float32 frames, 0-255 scale (NOT divided by 255 —
    toolbox's preprocessing functions expect raw pixel-value scale)."""
    cap = cv2.VideoCapture(path)
    frames = []
    success, frame = cap.read()
    while success:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_AREA)
        frames.append(frame.astype(np.float32))
        success, frame = cap.read()
    cap.release()
    return np.array(frames, dtype=np.float32)


# ── HR extraction: use the toolbox's own evaluation pipeline ───────────────
from evaluation.post_process import _detrend, _calculate_fft_hr, _calculate_SNR

def extract_hr_and_snr(pred_signal, gt_hr, fs=FS, diff_flag=True,
                        low_pass=LOW_PASS, high_pass=HIGH_PASS):
    """Toolbox-correct HR extraction for a single chunk's raw model output.

    """
    sig = np.cumsum(pred_signal) if diff_flag else pred_signal
    sig = _detrend(sig, 100)

    nyq = fs / 2
    b, a = butter(1, [low_pass / nyq, high_pass / nyq], btype='bandpass')
    sig = filtfilt(b, a, np.double(sig))

    hr = _calculate_fft_hr(sig, fs=fs, low_pass=low_pass, high_pass=high_pass)
    snr = _calculate_SNR(sig, gt_hr, fs=fs, low_pass=low_pass, high_pass=high_pass)
    return float(hr), float(snr)


def load_deepphys(weights_path):
    from neural_methods.model.DeepPhys import DeepPhys
    model = DeepPhys(img_size=IMG_SIZE).to(DEVICE)
    state = torch.load(weights_path, map_location=DEVICE)
    if any(k.startswith('module.') for k in state.keys()):
        state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


def load_physnet(weights_path):
    from neural_methods.model.PhysNet import PhysNet_padding_Encoder_Decoder_MAX as PhysNet
    model = PhysNet(frames=CHUNK_LEN).to(DEVICE)
    state = torch.load(weights_path, map_location=DEVICE)
    if any(k.startswith('module.') for k in state.keys()):
        state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


def load_efficientphys(weights_path):
    from neural_methods.model.EfficientPhys import EfficientPhys
    model = EfficientPhys(frame_depth=FRAME_DEPTH, img_size=IMG_SIZE).to(DEVICE)
    state = torch.load(weights_path, map_location=DEVICE)
    if any(k.startswith('module.') for k in state.keys()):
        state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


def infer_deepphys(model, frames):
    """Returns a list of raw per-chunk model outputs (NOT concatenated —
    HR is now extracted per-chunk, see run_inference)."""
    diff = diff_normalize(frames)[:-1]      # drop the padding frame added by diff_normalize
    raw  = standardize(frames)[:-1]
    inp  = np.concatenate([
        diff.transpose(0, 3, 1, 2),
        raw.transpose(0, 3, 1, 2)
    ], axis=1)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(inp) - CHUNK_LEN + 1, CHUNK_LEN):
            chunk = torch.tensor(inp[i:i+CHUNK_LEN], dtype=torch.float32).to(DEVICE)
            out = model(chunk.contiguous())
            out = out[0] if isinstance(out, tuple) else out
            chunks.append(out.cpu().detach().numpy().flatten())
    return chunks


def infer_physnet(model, frames):
    diff = diff_normalize(frames)[:-1]
    chunks = []
    with torch.no_grad():
        for i in range(0, len(diff) - CHUNK_LEN + 1, CHUNK_LEN):
            chunk = diff[i:i+CHUNK_LEN].transpose(3, 0, 1, 2)
            chunk = torch.tensor(chunk[np.newaxis], dtype=torch.float32).to(DEVICE)
            out = model(chunk)
            out = out[0] if isinstance(out, tuple) else out
            chunks.append(out.cpu().detach().numpy().flatten())
    return chunks


def infer_efficientphys(model, frames, frame_depth=FRAME_DEPTH):
    std = standardize(frames)
    inp = std.transpose(0, 3, 1, 2)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(inp) - CHUNK_LEN + 1, CHUNK_LEN):
            chunk = inp[i:i+CHUNK_LEN]
            # EfficientPhys.forward() does torch.diff(inputs, dim=0) as its
            # very first op, BEFORE the TSM reshape — so it consumes one
            # frame. Feeding a chunk whose length is already a multiple of
            # frame_depth leaves (multiple - 1) frames after the diff, which
            # fails the TSM .view(). Truncate to a multiple of frame_depth,
            # then repeat the last frame once more (same trick the official
            # EfficientPhysTrainer uses) so post-diff length is (multiple).
            usable_len = (len(chunk) // frame_depth) * frame_depth
            if usable_len < frame_depth:
                continue
            chunk = chunk[:usable_len]
            chunk = np.concatenate([chunk, chunk[-1:]], axis=0)
            chunk_t = torch.tensor(chunk, dtype=torch.float32).to(DEVICE)
            out = model(chunk_t.contiguous())
            out = out[0] if isinstance(out, tuple) else out
            chunks.append(out.cpu().detach().numpy().flatten())
    return chunks


def load_gt(dataset_path):
    gt = {}
    for country in COUNTRIES:
        gt_path = os.path.join(dataset_path, 'Ground_Truth', f'{country}_GT.csv')
        df = pd.read_csv(gt_path)
        df.columns = [c.strip() for c in df.columns]
        gt[country] = dict(zip(df['Subject'].str.strip(), df['Heart_Rate(BPM)']))
    return gt


def run_inference(model_name, model, infer_fn, dataset_path, gt_lookup_all, diff_flag):
    all_clips = []
    for country in COUNTRIES:
        for region in REGIONS:
            pattern = os.path.join(dataset_path, 'Data', country, f'*_{region}.avi')
            for vf in sorted(glob.glob(pattern)):
                subject = os.path.splitext(os.path.basename(vf))[0].split('_')[0]
                gt_hr = gt_lookup_all[country].get(subject)
                if gt_hr is None:
                    continue
                all_clips.append((country, subject, region, vf, gt_hr))

    print(f"\n{model_name}: running on {len(all_clips)} clips...")
    records = []
    for country, subject, region, vf, gt_hr in tqdm(all_clips):
        frames = load_video_frames(vf)
        if len(frames) < CHUNK_LEN:
            continue
        chunks = infer_fn(model, frames)
        if not chunks:
            continue

        chunk_hrs, chunk_snrs = [], []
        for chunk_signal in chunks:
            try:
                hr, snr = extract_hr_and_snr(chunk_signal, gt_hr, diff_flag=diff_flag)
                if not np.isnan(hr):
                    chunk_hrs.append(hr)
                    chunk_snrs.append(snr)
            except Exception:
                continue

        if not chunk_hrs:
            continue

        pred_hr = float(np.median(chunk_hrs))
        pred_snr = float(np.median(chunk_snrs))
        records.append({
            'model': model_name, 'country': country, 'subject': subject,
            'region': region, 'predict_hr': pred_hr, 'label_hr': gt_hr,
            'error': pred_hr - gt_hr, 'abs_error': abs(pred_hr - gt_hr),
            'snr': pred_snr, 'n_chunks': len(chunk_hrs),
        })
    return pd.DataFrame(records)


def run_model(name, loader_fn, infer_fn, weights_file, diff_flag):
    csv_path = os.path.join(OUTPUT_PATH, f'{name}_predictions.csv')
    if os.path.exists(csv_path):
        print(f'\n{name}: already done — loading from CSV')
        return pd.read_csv(csv_path)
    print(f'\nLoading {name}...')
    weights = os.path.join(TOOLBOX_PATH, 'final_model_release', weights_file)
    model = loader_fn(weights)
    df = run_inference(name, model, infer_fn, DATASET_PATH, gt_lookup_all, diff_flag)
    df.to_csv(csv_path, index=False)
    backup_to_drive(csv_path)
    del model
    torch.cuda.empty_cache()
    print(f'{name} MAE: {df["abs_error"].mean():.2f} bpm ({len(df)} clips)')
    return df


# ── Main ───────────────────────────────────────────────────────────────
print("=" * 60)
print("rPPG Inference — zero-cache, GPU-native (v3, toolbox HR extraction)")
print("=" * 60)

os.makedirs(OUTPUT_PATH, exist_ok=True)
gt_lookup_all = load_gt(DATASET_PATH)
all_results = []

all_results.append(run_model('DeepPhys', load_deepphys, infer_deepphys,
                              'PURE_DeepPhys.pth', diff_flag=True))
all_results.append(run_model('PhysNet', load_physnet, infer_physnet,
                              'PURE_PhysNet_DiffNormalized.pth', diff_flag=True))
all_results.append(run_model('EfficientPhys', load_efficientphys, infer_efficientphys,
                              'PURE_EfficientPhys.pth', diff_flag=True))   

combined = pd.concat(all_results, ignore_index=True)
combined.to_csv(os.path.join(OUTPUT_PATH, 'all_predictions.csv'), index=False)
backup_to_drive(os.path.join(OUTPUT_PATH, 'all_predictions.csv'))

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(combined.groupby('model')['abs_error'].agg(['mean', 'std', 'median']).round(2))
print(f"\nAll results saved to {OUTPUT_PATH}")