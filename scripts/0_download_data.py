"""Download the rps-cv image dataset (2,188 images, CC BY-SA 4.0) into data/.

The dataset is by Julien de la Bruère-Terreault (https://github.com/DrGFreeman/rps-cv)
and is also on Kaggle as "drgfreeman/rockpaperscissors". This script fetches a
public mirror of the Kaggle archive; if it is unavailable, download the Kaggle
dataset manually and put its rock/, paper/ and scissors/ folders in
data/rps-cv-images/.
"""

import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rpsvision.data import CLASSES  # noqa: E402
from rpsvision.paths import DATA_DIR  # noqa: E402

URL = "https://github.com/dicodingacademy/assets/releases/download/release/rockpaperscissors.zip"


def main():
    if all((DATA_DIR / c).is_dir() for c in CLASSES):
        print(f"Dataset already present in {DATA_DIR}")
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "rps.zip"
        print(f"Downloading {URL} (~320 MB)...")
        urllib.request.urlretrieve(URL, archive)
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                parts = Path(member).parts
                # keep rockpaperscissors/rps-cv-images/<class>/<file>.png only
                if len(parts) == 4 and parts[1] == "rps-cv-images" and parts[2] in CLASSES \
                        and parts[3].endswith(".png") and not member.startswith("__MACOSX"):
                    target = DATA_DIR / parts[2] / parts[3]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
    counts = {c: len(list((DATA_DIR / c).glob("*.png"))) for c in CLASSES}
    print("Done:", counts)


if __name__ == "__main__":
    main()
