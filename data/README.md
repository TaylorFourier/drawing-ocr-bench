# Recognition inputs

Each row in `labels.csv` identifies a grayscale rectangle in `crops.png`. Coordinates start at the upper left. The SHA-256 covers the uncompressed grayscale bytes in row-major order. Read the text column as UTF-8 strings to preserve signs, trailing zeros and spaces.

The three columns show regular, small and faint renderings. Use `python fixtures.py --out rerun/data` from the repository root to regenerate the sheet.
