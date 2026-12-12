# Brand files

The PyPlasmode mark and the pictures built from it. Each one is a field of grey dots, the observed
data, in which a figure has been planted in purple, with an outline marking where it is.

The step pictures show the data as a table: one row of dots per observation and one column per
feature. Dot size is the measured value and a small hollow ring is a missing value. Generating
features are purple with a navy outline, the simulated outcome is teal, and a navy ring marks a
selected feature.

## Colours

The same code is used in these files, the documentation theme and the figures.

| Colour | Hex | Used for |
|---|---|---|
| Grey | `#8E96A3` to `#D6DADF` | Observed data, and anything with no signal |
| Purple | `#7A2FB8` | The generating signal, and nothing else |
| Navy | `#15224A` | Text, the outline of a planted figure, what a method returned |
| Teal | `#2A9D8F` | The simulated outcome |
| Blue | `#2A4FA8` | Links |

## Files

| File | Used in |
|---|---|
| `pyplasmode-mark.svg` | The mark at large sizes |
| `pyplasmode-mark-small.svg` | The mark below about 150 pixels, with larger dots; used in the lockups |
| `pyplasmode-mark-flat.svg` | The mark below about 32 pixels; `docs/img/favicon.ico` is made from it |
| `pyplasmode-lockup-light.svg` | README header on light pages |
| `pyplasmode-lockup-dark.svg` | README header on dark pages, and the documentation sidebar |
| `how-it-works.svg` | README and documentation home page: the five steps |
| `signal-structures.svg` | README, under what can be varied |
| `score-to-outcome.svg` | Documentation home page, beside the definitions |
| `whole-rows.svg` | Methods page, correlation and missingness |
| `above-chance.svg` | Evaluation page, matched chance recovery |
| `planted-and-null.svg` | Coding agents page |
| `social-card.png` | The repository's social preview image, set in the repository settings; carries the one-line description |
| `pyplasmode.css` | Documentation theme colours and heading font |
| `archivo-800.woff2` | Heading font: Archivo ExtraBold, Latin subset, under `archivo-OFL.txt` |

The SVG files need no fonts: the lettering is drawn as outlines of Archivo.
