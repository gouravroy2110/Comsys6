import os
import librosa
import soundfile as sf
import pandas as pd
from tqdm import tqdm
import numpy as np

def segment_audio_dataset(
    csv_path: str,
    audio_root: str,
    out_dir: str,
    target_sr: int = 16000,
    clip_duration: int = 3,
    padding_mode: str = "silence"
):
    """
    Segments audio files into fixed-length clips and saves them.

    Parameters
    ----------
    csv_path : str
        Path to CSV containing 'filename' and 'target' columns.
    audio_root : str
        Root directory containing audio files organized by label folders.
    out_dir : str
        Output directory to save segmented clips.
    target_sr : int, default=16000
        Target sampling rate.
    clip_duration : int, default=3
        Duration of each clip in seconds.
    padding_mode : str, default="silence"
        How to pad short clips:
        - "silence": pad with zeros (librosa.fix_length).
        - "repeat": tile audio until length is reached (like pad_random).

    Returns
    -------
    pd.DataFrame
        DataFrame containing segmented filenames and labels.
    """
    os.makedirs(out_dir, exist_ok=True)
    clip_samples = target_sr * clip_duration

    df = pd.read_csv(csv_path)
    segmented_rows = []

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        file_name = row["filename"]
        label = row["target"]

        folder_path = os.path.join(audio_root, str(label))
        audio_path = os.path.join(folder_path, file_name)

        # Try alternative extensions if missing
        if not os.path.exists(audio_path):
            base = os.path.splitext(file_name)[0]
            found = False
            for ext in ["wav", "mp3", "m4a"]:
                alt = os.path.join(folder_path, f"{base}.{ext}")
                if os.path.exists(alt):
                    audio_path = alt
                    found = True
                    break
            if not found:
                print("MISSING:", file_name)
                continue

        try:
            audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)
        except Exception as e:
            print("ERROR LOADING FILE:", audio_path, e)
            continue

        total_samples = len(audio)
        num_segments = total_samples // clip_samples

        if num_segments == 0:
            # Handle short clips
            if padding_mode == "silence":
                padded = librosa.util.fix_length(audio, clip_samples)
            elif padding_mode == "repeat":
                num_repeats = int(clip_samples / total_samples) + 1
                padded = np.tile(audio, num_repeats)[:clip_samples]
            else:
                raise ValueError("padding_mode must be 'silence' or 'repeat'")

            out_name = f"{os.path.splitext(file_name)[0]}_seg0.wav"
            out_path = os.path.join(out_dir, out_name)
            sf.write(out_path, padded, target_sr)
            segmented_rows.append([out_name, label])
        else:
            # Regular segmentation
            for seg_id in range(num_segments):
                start = seg_id * clip_samples
                end = start + clip_samples
                clip = audio[start:end]

                out_name = f"{os.path.splitext(file_name)[0]}_seg{seg_id}.wav"
                out_path = os.path.join(out_dir, out_name)
                sf.write(out_path, clip, target_sr)
                segmented_rows.append([out_name, label])

    seg_df = pd.DataFrame(segmented_rows, columns=["filename", "target"])
    seg_df.to_csv(os.path.join(out_dir, "train_audio_segmented.csv"), index=False)

    return seg_df