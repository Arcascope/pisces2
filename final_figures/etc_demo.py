from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.ndimage import gaussian_filter1d
import matplotlib
from PIL import Image, ImageDraw, ImageFont
import random

FILE_DIR = Path(__file__).parent

matplotlib.rcParams["font.family"] = "Arial"

# Parameters
total_sleep_minutes = 8 * 60  # 8 hours
sampling_rate = 1  # 1 sample per minute
sleep_length = total_sleep_minutes
# in minutes, every 20 minutes from 0 to 120
wake_lengths = list(range(0, 121, 30))

# Generate base sleep probability vector (lower values = more likely asleep)
np.random.seed(42)
sleep_prob = np.zeros(sleep_length)
print(np.shape(sleep_prob))
# Add sparse random "wake blips" (mostly zeros, some random nonzeros)
blip_prob = 0.05  # low chance of a blip at each position
blip_indices = np.random.rand(sleep_length) < blip_prob

blip_values = np.zeros(sleep_length)
blip_values[blip_indices] = np.random.uniform(3, 8, size=blip_indices.sum())
sleep_prob += blip_values

# Generate fake activity for wakeful period (higher values = more likely awake)
wake_activity_length = max(wake_lengths)
wake_activity = np.random.poisson(8, wake_activity_length).astype(float)


print(np.shape(wake_activity))

# Threshold for "wake" in sleep period
wake_threshold = 1.75

roc_aucs = []

for wake_len in wake_lengths:
    # Prepend wake activity
    prepended_activity = wake_activity[:wake_len]
    full_prob = np.concatenate([prepended_activity, sleep_prob])

    # Create true wake vector
    smoothed_sleep_prob = gaussian_filter1d(full_prob, sigma=2)

    scalar = 3
    fake_wake_prob = np.zeros_like(full_prob)
    # fake_wake_prob[:wake_len] = 1  # All wake during prepended period
    fake_wake_prob = smoothed_sleep_prob / scalar
    fake_wake_prob = np.clip(fake_wake_prob, 0, 1)
    # Add a few random blips to smoothed_sleep_prob
    num_blips = 3
    blip_positions = np.random.choice(
        len(smoothed_sleep_prob), num_blips, replace=False
    )
    blip_magnitudes = np.random.uniform(3, 8, size=num_blips)
    smoothed_sleep_prob[blip_positions] += blip_magnitudes

    true_wake = np.zeros_like(full_prob)
    # true_wake[:wake_len] = 1  # All wake during prepended period
    # true_wake[wake_len:] = (smoothed_sleep_prob > wake_threshold).astype(float)
    true_wake = (smoothed_sleep_prob > wake_threshold).astype(float)

    # Calculate ROC AUC
    roc_auc = roc_auc_score(true_wake, full_prob)
    roc_aucs.append(roc_auc)

    # Create a 3x1 plot: top = full_prob, middle = fake_wake_prob, bottom = true_wake
    fig, axs = plt.subplots(3, 1, figsize=(10, 6), sharex=True)

    # Complementary probability
    fake_sleep_prob = 1 - fake_wake_prob

    # Plot full_prob as a step function in the top subplot
    axs[0].step(np.arange(len(full_prob)), full_prob, where="mid", color="teal")
    axs[0].set_ylabel("Activity", fontsize=16)

    # Move previous plots down by one index
    axs[1].stackplot(
        np.arange(len(fake_wake_prob)),
        fake_wake_prob,
        fake_sleep_prob,
        colors=["#fC72B0", "#2284FF"],  # blue and warm tan
    )
    axs[1].legend(loc="upper right", fontsize=12, frameon=False)
    axs[1].set_ylabel("Wake\nprobability", fontsize=16)

    axs[2].step(np.arange(len(true_wake)), true_wake, where="mid", color="purple")
    axs[2].set_ylabel("", fontsize=16)
    axs[2].set_yticks([0, 1])
    axs[2].set_yticklabels(["True Sleep", "True Wake"])
    axs[2].set_xlabel("Time (minutes)", fontsize=16)

    # Set tick label font sizes
    for ax in axs:
        ax.tick_params(axis="both", labelsize=14)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(left=0)

    plt.tight_layout()
    plt.savefig(FILE_DIR / f"wake_prepended_{wake_len}_min.png", dpi=300)
    plt.close()


# Plot
plt.figure(figsize=(8, 6))
plt.plot(
    wake_lengths, roc_aucs, marker="o", color="#FF6F61", linewidth=2
)  # coral/red, thicker line
plt.xlabel("Amount of easy-to-classify wake prepended (minutes)", fontsize=18)
plt.ylabel("ROC AUC", fontsize=18)
ax = plt.gca()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tick_params(axis="both", labelsize=14)
plt.tight_layout()
plt.savefig(FILE_DIR / "roc_auc_vs_wake_prepended.png", dpi=300)

plt.close()


# Load images
img1 = Image.open(FILE_DIR / "wake_prepended_90_min.png")
img2 = Image.open(FILE_DIR / "roc_auc_vs_wake_prepended.png")
img3 = Image.open(FILE_DIR / "auroc_etc.png")

# Resize images to the same height
height = max(img1.height, img2.height)
img1 = img1.resize((int(img1.width * height / img1.height), height), Image.LANCZOS)
img2 = img2.resize((int(img2.width * height / img2.height), height), Image.LANCZOS)

# Add 50 pixels of padding on all sides
pad = 150
new_width = max(img1.width + img2.width + 3 * pad, img3.width + 2 * pad)
new_height = height + img3.height + 3 * pad
combined = Image.new("RGB", (new_width, new_height), (255, 255, 255))

# Paste images
combined.paste(img1, (pad, pad))
combined.paste(img2, (img1.width + 2 * pad, pad))
combined.paste(img3, (pad, height + 2 * pad))

draw = ImageDraw.Draw(combined)


def load_font(size: int):
    # Fonts to try in order of preference
    candidates = [
        "Helvetica.ttf",  # macOS default
        "Arial.ttf",  # Windows default
        "LiberationSans-Regular.ttf",  # common on Linux
        "FreeSans.ttf",  # GNU FreeFont
        "DejaVuSans.ttf",  # Pillow’s bundled font
    ]
    for font_name in candidates:
        try:
            return ImageFont.truetype(font_name, size)
        except IOError:
            continue
    # Last resort (tiny, not scalable)
    return ImageFont.load_default()


# Usage
font_large = load_font(200)
font_text = load_font(60)


wiggle_room = 100
# Add "A" and "B" labels
draw.text((pad - wiggle_room, pad - wiggle_room), "A", font=font_large, fill=(0, 0, 0))
draw.text(
    (img1.width + 2 * pad - wiggle_room, pad - wiggle_room),
    "B",
    font=font_large,
    fill=(0, 0, 0),
)
draw.text(
    (pad - wiggle_room, height + 2 * pad - wiggle_room),
    "C",
    font=font_large,
    fill=(0, 0, 0),
)

# Add "Easy-to-classify wake" at a random x,y in upper left of first image
text = "Easy-to-classify wake"
bbox = font_text.getbbox(text)
text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
max_x = pad + img1.width // 3 - text_w
max_y = pad + img1.height // 4 - text_h

x = 415
y = 15
draw.text((x, y), text, font=font_text, fill=(0, 0, 0))

# Draw a very large bracket (facing up) immediately above the text
bracket_width = text_w // 1.5
bracket_height = 50  # height of the bracket
bracket_thickness = 10  # thickness of the bracket lines

# Center the bracket horizontally below the text
bracket_x0 = x + (text_w - bracket_width) // 2
bracket_x1 = bracket_x0 + bracket_width
bracket_y_top = y + text_h + 50  # just below the text
bracket_y_bottom = bracket_y_top + bracket_height

# Draw left vertical line
draw.line(
    [(bracket_x0, bracket_y_bottom), (bracket_x0, bracket_y_top)],
    fill=(0, 0, 0),
    width=bracket_thickness,
)
# Draw right vertical line
draw.line(
    [(bracket_x1, bracket_y_bottom), (bracket_x1, bracket_y_top)],
    fill=(0, 0, 0),
    width=bracket_thickness,
)
# Draw top horizontal line (the "base" of the bracket)
draw.line(
    [(bracket_x0, bracket_y_top), (bracket_x1, bracket_y_top)],
    fill=(0, 0, 0),
    width=bracket_thickness,
)

# Save combined image
combined.save("final_figures/etc_demo.png")
