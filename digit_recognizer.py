"""Spoken digit recognition with DTW, starting from saved mel spectrogram CSVs."""
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np


class DigitRecognizer:
    """Holds the three data sets and compares spoken words to the reference speaker.

    reference  shape (11,)            the class representative (the DB)
    train      shape (n_speakers, 11)
    test       shape (n_speakers, 11)

    Each item is one word: a (80, time) mel spectrogram in dB.
    Words 0-9 are the digits and word 10 is the random word.
    """

    SR = 16000
    WINDOW = 400
    HOP_SIZE = 160
    N_MELS = 80
    WORDS = [str(digit) for digit in range(10)] + ["random"]

    # ---------- Loading ----------

    def __init__(self, reference, train, test, agc=False, dtw_normalize=True,
                 data_dir="data/mels_spect", audio_dir="data/chunks_16k"):
        """reference is one folder name; train and test are lists of folder names.

        agc=False  load the saved spectrogram CSVs from data_dir
        agc=True   load the audio from audio_dir, even out its volume with AGC,
                   and compute the spectrograms from that

        dtw_normalize=True   divide every DTW cost by the lengths of the two words,
                             so long words are not "farther" just for being long
        dtw_normalize=False  use the total DTW cost
        """
        everyone = [reference, *train, *test]
        if len(set(everyone)) != len(everyone):
            raise ValueError(f"A speaker appears more than once: {everyone}")

        self.agc = agc
        self.dtw_normalize = dtw_normalize
        self.data_dir = Path(data_dir)
        self.audio_dir = Path(audio_dir)
        self.reference_name = reference
        self.train_names = list(train)
        self.test_names = list(test)

        self.reference = self.load_speaker(reference)
        self.train = self.load_speakers(train)
        self.test = self.load_speakers(test)

    def load_speaker(self, name):
        """Load the 11 words of one speaker."""
        words = np.empty(len(self.WORDS), dtype=object)  # object: words differ in length
        for i in range(len(self.WORDS)):
            if self.agc:
                audio, _ = librosa.load(self.audio_dir / name / f"{i + 1:02d}.wav", sr=self.SR)
                words[i] = self.mel_spectrogram(self.apply_agc(audio, self.SR))
            else:
                words[i] = np.loadtxt(self.data_dir / name / f"{i + 1:02d}.csv", delimiter=",")
        return words

    def load_speakers(self, names):
        """Load several speakers into an array of shape (n_speakers, 11)."""
        speakers = np.empty((len(names), len(self.WORDS)), dtype=object)
        for i, name in enumerate(names):
            speakers[i] = self.load_speaker(name)
        return speakers

    # ---------- AGC ----------

    @staticmethod
    def apply_agc(audio, sr, target_rms=0.1, frame_ms=20, attack_ms=50, release_ms=500,
                  max_gain=10.0, silence_rms=0.005):
        """Automatic gain control: bring every word to a similar volume.

        The gain follows the level of each short frame: it goes down fast (attack) and
        up slowly (release), and does not change during silence.
        """
        frame_len = int(sr * frame_ms / 1000)
        starts = range(0, len(audio), frame_len)
        levels = np.array([np.sqrt(np.mean(audio[i:i + frame_len] ** 2)) for i in starts])
        is_sound = levels > silence_rms

        # Smoothing factors: closer to 1 = slower
        alpha_attack = np.exp(-frame_ms / attack_ms)
        alpha_release = np.exp(-frame_ms / release_ms)

        # Start from the gain that fits the whole word. The clips are about 1 second long,
        # so starting from 1 would leave no time to reach the right gain.
        gain = 1.0
        if is_sound.any():
            gain = min(target_rms / np.sqrt(np.mean(levels[is_sound] ** 2)), max_gain)

        output = np.zeros_like(audio)
        for start, level, sound in zip(starts, levels, is_sound):
            target_gain = min(target_rms / level, max_gain) if sound else gain
            alpha = alpha_attack if target_gain < gain else alpha_release
            new_gain = alpha * gain + (1 - alpha) * target_gain

            # Change the gain gradually inside the frame, to avoid clicks
            frame = audio[start:start + frame_len]
            output[start:start + frame_len] = frame * np.linspace(gain, new_gain, len(frame))
            gain = new_gain
        return np.clip(output, -1.0, 1.0)

    def mel_spectrogram(self, audio):
        """Mel spectrogram in dB, with the same settings as the saved CSVs."""
        mel = librosa.feature.melspectrogram(y=audio, sr=self.SR, n_fft=self.WINDOW,
                                             hop_length=self.HOP_SIZE, n_mels=self.N_MELS)
        return librosa.power_to_db(mel)

    # ---------- DTW ----------

    def dtw(self, X, Y):
        """Cost of the best alignment between two spectrograms of shape (80, time).

        With dtw_normalize the cost is divided by the total number of frames, Tx + Ty.
        """
        diff = X[:, :, None] - Y[:, None, :]
        C = np.sqrt((diff ** 2).sum(axis=0))  # distance between every pair of frames
        Tx, Ty = C.shape
        D = np.full((Tx + 1, Ty + 1), np.inf)
        D[0, 0] = 0
        for i in range(1, Tx + 1):
            for j in range(1, Ty + 1):
                D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
        if self.dtw_normalize:
            return D[Tx, Ty] / (Tx + Ty)
        return D[Tx, Ty]

    def distance_matrix(self, speakers, include_random=False):
        """DTW cost of every spoken word against every reference word.

        Returns shape (n_speakers, 10, 11): speaker, spoken digit, reference word.
        With include_random=True the speakers' random word is added: (n_speakers, 11, 11).
        """
        n_spoken = 11 if include_random else 10
        distances = np.zeros((len(speakers), n_spoken, len(self.reference)))
        for speaker in range(len(speakers)):
            for spoken in range(n_spoken):
                for ref in range(len(self.reference)):
                    distances[speaker, spoken, ref] = self.dtw(
                        speakers[speaker][spoken], self.reference[ref])
        return distances

    # ---------- Threshold and classification ----------

    @staticmethod
    def digit_distances(distances):
        """Keep only the distances to the 10 reference digits.

        The reference's random word is not used to classify: a word is random when it is
        far from every digit, not when it sounds like one specific random word.
        """
        return distances[:, :, :10]

    def fit(self):
        """Find the threshold with the highest accuracy on the training set.

        Accuracy goes up and down as the threshold grows, so binary search can miss the
        best value. The result only changes when the threshold passes one of the closest
        distances, so it is enough to try one threshold between every two of them.
        """
        self.train_distances = self.distance_matrix(self.train, include_random=True)

        closest = np.unique(self.digit_distances(self.train_distances).min(axis=2))  # sorted
        between = (closest[:-1] + closest[1:]) / 2
        candidates = [closest[0] - 1, *between, closest[-1] + 1]

        accuracies = [self.accuracy(self.predict(self.train_distances, threshold))
                      for threshold in candidates]
        self.threshold = candidates[np.argmax(accuracies)]
        return self

    def predict(self, distances, threshold=None):
        """Label every spoken word: 0-9 for a digit, 10 for random.

        The label is the closest reference digit, or random (= not a digit) if even
        that one is farther than the threshold.
        """
        if threshold is None:
            threshold = self.threshold
        distances = self.digit_distances(distances)
        predictions = distances.argmin(axis=2)
        predictions[distances.min(axis=2) > threshold] = self.WORDS.index("random")
        return predictions

    @staticmethod
    def accuracy(predictions):
        """Fraction of correct labels. The true label of a word is its column number."""
        return (predictions == np.arange(predictions.shape[1])).mean()

    def confusion_matrix(self, predictions):
        """Count the words: rows are the true word, columns are the predicted word."""
        matrix = np.zeros((len(self.WORDS), len(self.WORDS)), dtype=int)
        for speaker in predictions:
            for true_word, predicted_word in enumerate(speaker):
                matrix[true_word, predicted_word] += 1
        return matrix

    # ---------- Evaluation ----------

    def evaluate_train(self):
        """Results on the training set. Optimistic: the threshold was chosen on these words."""
        self._require_fit()
        return self._evaluate(self.train_distances, self.train_names, "Training set")

    def evaluate_test(self):
        """Results on the test set, with the threshold found on the training set."""
        self._require_fit()
        self.test_distances = self.distance_matrix(self.test, include_random=True)
        return self._evaluate(self.test_distances, self.test_names, "Test set")

    def _require_fit(self):
        if not hasattr(self, "threshold"):
            raise RuntimeError("Call fit() first, to find the threshold")

    def _evaluate(self, distances, names, title):
        """Print and plot the results of one set. Returns its confusion matrix."""
        predictions = self.predict(distances)
        matrix = self.confusion_matrix(predictions)
        outcomes = self.outcomes(predictions)

        print(f"{title}: accuracy {self.accuracy(predictions):.1%} "
              f"({np.trace(matrix)} of {matrix.sum()} words), threshold {self.threshold:.1f}")
        print(f"  digits recognized:     {np.trace(matrix[:10, :10])} of {matrix[:10].sum()}")
        print(f"  random words caught:   {matrix[10, 10]} of {matrix[10].sum()}")
        for outcome, (label, _) in enumerate(self.OUTCOMES):
            print(f"  {label}: {(outcomes == outcome).sum()}")

        self.plot_confusion(matrix, title)
        self.plot_answers(predictions, names, title)
        self.plot_threshold(distances, predictions, names, title)
        return matrix

    # What can happen to a word, and its color in the plots
    OUTCOMES = [("correct", "#2a78d6"),
                ("wrong word", "#eb6834"),
                ("digit labeled random", "#4a3aa7")]

    def outcomes(self, predictions):
        """Outcome of every word, as an index into OUTCOMES."""
        random = self.WORDS.index("random")
        true_words = np.arange(predictions.shape[1])
        outcomes = np.where(predictions == random, 2, 1)
        outcomes[predictions == true_words] = 0
        return outcomes

    # ---------- Plots ----------

    def plot_confusion(self, matrix, title):
        """How often each true word (row) got each answer (column)."""
        n_speakers = matrix[0].sum()
        fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
        img = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=n_speakers)
        for true_word, answer in zip(*np.nonzero(matrix)):
            count = matrix[true_word, answer]
            ax.text(answer, true_word, count, ha="center", va="center", fontsize=13,
                    color="white" if count > n_speakers / 2 else "black")
        for i in range(len(self.WORDS)):  # outline the diagonal = the correct answers
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="0.6"))
        ax.set_xticks(range(len(self.WORDS)), self.WORDS)
        ax.set_yticks(range(len(self.WORDS)), self.WORDS)
        ax.set(title=f"{title}: confusion matrix (outlined diagonal = correct)",
               xlabel="Model's answer", ylabel="Word that was said")
        fig.colorbar(img, ax=ax, label="Number of speakers", ticks=range(n_speakers + 1))
        plt.show()

    def plot_answers(self, predictions, names, title):
        """The model's answer for every word of every speaker, colored by outcome."""
        outcomes = self.outcomes(predictions)
        correct = outcomes == 0
        fig, ax = plt.subplots(figsize=(14, 1.8 + 0.8 * len(names)), layout="constrained")
        for speaker, word in np.ndindex(predictions.shape):
            color = self.OUTCOMES[outcomes[speaker, word]][1]
            ax.add_patch(plt.Rectangle((word - 0.47, speaker - 0.46), 0.94, 0.92, color=color))
            ax.text(word, speaker, self.WORDS[predictions[speaker, word]],
                    ha="center", va="center", color="white", fontsize=13, fontweight="bold")
        ax.set_xlim(-0.5, len(self.WORDS) - 0.5)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xticks(range(len(self.WORDS)),
                      [f"{word}\n{n}/{len(names)}" for word, n in zip(self.WORDS, correct.sum(axis=0))])
        ax.set_yticks(range(len(names)),
                      [f"{name}  {n}/{len(self.WORDS)}" for name, n in zip(names, correct.sum(axis=1))])
        ax.tick_params(length=0, labelsize=12)
        ax.spines[:].set_visible(False)
        ax.set_title(f"{title}: the model's answer for every word", fontsize=14)
        ax.set_xlabel("Word that was said (and how many were correct)", fontsize=12)
        handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, color in self.OUTCOMES]
        fig.legend(handles, [label for label, _ in self.OUTCOMES],
                   loc="outside lower center", ncols=3, frameon=False, fontsize=12)
        plt.show()

    def plot_threshold(self, distances, predictions, names, title):
        """Distance of every word to its closest reference digit, compared to the threshold."""
        closest = self.digit_distances(distances).min(axis=2)
        outcomes = self.outcomes(predictions)
        speaker, word = np.indices(closest.shape)
        row = speaker + (word - 5) * 0.075  # spread the words so the points don't overlap

        fig, ax = plt.subplots(figsize=(14, 1.5 + 2 * len(names)), layout="constrained")
        ax.axvspan(self.threshold, max(closest.max(), self.threshold) * 1.1, color="0.94")
        ax.axvline(self.threshold, color="black", ls="--")
        ax.annotate("too far = random \u2192", (self.threshold, 1), xycoords=("data", "axes fraction"),
                    xytext=(6, -14), textcoords="offset points", fontsize=11)
        for outcome, marker in enumerate("oXs"):
            mask = outcomes == outcome
            label, color = self.OUTCOMES[outcome]
            ax.scatter(closest[mask], row[mask], s=70, color=color, marker=marker, label=label)
        for x, y, said, answer in zip(closest.flat, row.flat, word.flat, predictions.flat):
            text = self.WORDS[said] if said == answer else f"{self.WORDS[said]}\u2192{self.WORDS[answer]}"
            ax.annotate(text, (x, y), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9)
        for boundary in range(1, len(names)):
            ax.axhline(boundary - 0.5, color="0.85", lw=1)
        ax.set_xlim(closest.min() * 0.95, max(closest.max(), self.threshold) * 1.08)
        ax.set_ylim(len(names) - 0.4, -0.65)
        ax.set_yticks(range(len(names)), names, fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{title}: distance to the closest digit (3\u21929 = said 3, answered 9)",
                     fontsize=14)
        unit = "DTW cost per frame" if self.dtw_normalize else "DTW cost"
        ax.set_xlabel(f"{unit} (lower = more similar)", fontsize=12)
        fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=12)
        plt.show()

    def plot_word(self, spectrogram, title=""):
        """Show one mel spectrogram."""
        fig, ax = plt.subplots(figsize=(10, 4))
        img = librosa.display.specshow(
            spectrogram, sr=self.SR, hop_length=self.HOP_SIZE, x_axis="time", y_axis="mel",
            cmap="magma", vmin=-70, vmax=20, ax=ax)
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        ax.set_title(title)
        plt.show()

    def plot_distances(self, distances, names):
        """Show one distance table per speaker. The red box is the closest reference."""
        fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 6),
                                 squeeze=False, layout="constrained")
        for ax, table, name in zip(axes[0], distances, names):
            img = ax.imshow(table, cmap="Blues", vmin=distances.min(), vmax=distances.max())
            for spoken, ref in enumerate(table.argmin(axis=1)):
                ax.add_patch(plt.Rectangle((ref - 0.5, spoken - 0.5), 1, 1,
                                           fill=False, edgecolor="red", lw=2))
            ax.set_xticks(range(table.shape[1]), self.WORDS[:table.shape[1]])
            ax.set_yticks(range(table.shape[0]), self.WORDS[:table.shape[0]])
            ax.set(title=name, xlabel=f"Reference word ({self.reference_name})",
                   ylabel="Spoken word")
        fig.colorbar(img, ax=axes, label="DTW cost")
        plt.show()
