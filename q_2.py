from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np

SR, WINDOW, HOP_SIZE, N_MELS = 16000, 400, 160, 80

DATA = Path(__file__).resolve().parent / "data"
INPUT_DIR = DATA / "chunks_16k"
OUTPUT_DIR = DATA / "mels_spect"


def save_all_spectrograms():
    """Compute the mel spectrogram of every chunk and save it as PNG and CSV."""
    for wav in sorted(INPUT_DIR.glob("*/*.wav")):
        y, _ = librosa.load(wav, sr=SR)

        spect = librosa.feature.melspectrogram(
            y=y,
            sr=SR,
            n_fft=WINDOW,
            hop_length=HOP_SIZE,
            n_mels=N_MELS
        )
        spect = librosa.power_to_db(spect)

        # Plot
        fig, ax = plt.subplots(figsize=(10, 4))
        img = librosa.display.specshow(
            spect,
            x_axis="time",
            y_axis="mel",
            sr=SR,
            hop_length=HOP_SIZE,
            cmap="magma", vmin=-70, vmax=20,  # same colors and dB range in every image
            ax=ax
        )
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        ax.set(title=f"Mel-Frequency Spectrogram - {wav.parent.name}/{wav.stem}")
        fig.tight_layout()

        # Save as mels_spect/<same folder>/<same number>.png and .csv
        out = OUTPUT_DIR / wav.parent.name / f"{wav.stem}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
        plt.close(fig)
        # CSV: one row per mel band (low to high), one column per time frame, in dB
        np.savetxt(out.with_suffix(".csv"), spect, delimiter=",", fmt="%.4f")
        print(f"Saved {out.relative_to(DATA)} + .csv")


def load_all_speakers():
    """Load the saved spectrograms into a numpy array of shape (speakers, words).

    speakers[s, w] is the (80, frames) array of word w+1 by speaker s+1.
    dtype is object because the words have different numbers of frames.
    """
    folders = sorted(f for f in OUTPUT_DIR.iterdir() if f.is_dir())
    n_words = len(list(folders[0].glob("*.csv")))
    speakers = np.empty((len(folders), n_words), dtype=object)
    for s, folder in enumerate(folders):
        csvs = sorted(folder.glob("*.csv"))
        assert len(csvs) == n_words, f"{folder.name}: {len(csvs)} words, expected {n_words}"
        for w, csv in enumerate(csvs):
            speakers[s, w] = np.loadtxt(csv, delimiter=",")
    return speakers



def DTW(x,y):
    n = len(x)
    m = len(y)
    x = np.array(x)
    y = np.array(y)
    
    dp = np.zeros((n,m))
    dist = (x[:,None] - y[None, :]) ** 2
    
    dp[0][0] = dist[0][0]

    for i in range(1,n):
        dp[i][0] = dp[i-1][0] + dist[i][0]
    
    for j in range(1,m):
        dp[0][j] = dp[0][j-1] + dist[0][j]

    for i in range(1,n):
        for j in range(1,m):
            dp[i,j] = dist[i,j] + min(dp[i-1,j-1], dp[i-1,j], dp[i,j-1])

    return dp[n-1][m-1]

if __name__ == "__main__":
    '''
     save_all_spectrograms()
        speakers = load_all_speakers()
        print(f"Loaded speakers array of shape {speakers.shape}")
    '''
    assert DTW([1], [1, 2, 3]) == 5
    assert DTW([1, 2, 3], [1]) == 5
    assert DTW([1, 2, 3], [1, 2, 2, 3]) == 0
    print("done")
    
   
