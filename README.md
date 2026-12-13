<p align="center"><img src="docs/demarrage_apercu.gif" width="640" alt="Graviton"></p>

# Graviton — Astrophotography Station

*English · [Français](README.fr.md)*

Desktop application that drives the [Graviton](https://github.com/nktrois/graviton) motorized focuser, the Graviton EQ5 mount and a ZWO camera. CAD files and firmware: [graviton-hardware](https://github.com/nktrois/graviton-hardware).

![Graviton interface](docs/interface.png)

| EQ5 declination axis | Direct-drive train | EQ5 right-ascension axis |
| :---: | :---: | :---: |
| ![DEC axis](docs/figures/materiel_axe_dec.jpg) | ![Drive train](docs/figures/materiel_eclate.jpg) | ![RA axis](docs/figures/materiel_axe_ad.jpg) |

*The [Graviton hardware](https://github.com/nktrois/graviton-hardware): NEMA 17 motors driving the EQ5 worm shafts directly, 3D-printed in ASA (renders of the actual CAD files).*

> [!NOTE]
> **Used on the real telescope** (Maksutov 150/1800, Graviton EQ5, Graviton focuser, ZWO ASI585MC), on the bench and
> in daylight, not yet under the night sky. Everything else runs on simulators (318 automated tests, including
> mount tests that drive the real ESP32 firmware compiled for the PC). **The EQ5 has no mechanical end-stops: do
> not leave a GOTO unattended.**

## What works on the real hardware

- **Mount**: LX200 driver for the Graviton EQ5 firmware, both axes; hand controller, GOTO, tracking, STOP.
- **Focuser**: Moonlite driver, manual moves and **full contrast autofocus**, with a daytime mode for scenes that
  fill the frame (field log in French: [`docs/ESSAIS_TERRAIN.md`](docs/ESSAIS_TERRAIN.md)).
- **Camera**: ZWO ASI585MC, live preview, SER video and FITS captures.
- **Travel limits survey**: [`outils/releve_butees.py`](outils/releve_butees.py), the mount moves only while a key
  is held.
- **Plugins**: Python files dropped in `Documents\Graviton\plugins` get their own panel and see the target,
  profile, camera, mount and focuser. Two offline plugins come with Graviton, *Muon Planetary* (planet size in
  pixels, sampling, suggested Barlow and capture window) and *Muon Deep Sky* (object size against the field,
  mosaic). A crashing plugin is stopped without taking the app down (`plugins.py`).

The application also holds tools that have only run on simulators and on NASA/HST FITS files (plate solving
with ASTAP, star autofocus, polar alignment, guiding, periodic error correction, stacking, wavelets, mosaics,
sequencer, ASCOM Alpaca client). They stay in the code but are hidden in this public version, together with the Science page and the lab journal;
set `GRAVITON_EDITION_COMPLETE=1` to show them.

Full French user manual: [`docs/GUIDE_UTILISATION.md`](docs/GUIDE_UTILISATION.md) · Scientific models & equations: [`docs/METHODOLOGIE_SCIENTIFIQUE.md`](docs/METHODOLOGIE_SCIENTIFIQUE.md).

## Run

```bash
pip install -r requirements.txt
python -m graviton_planetaire
```

Add `--sans-intro` to skip the startup animation. Select **Simulation complète** then click **Connecter** to test the entire pipeline without physical hardware. For real hardware, choose the focuser and EQ5 mount COM ports plus your ZWO SDK library (`ASICamera2.dll`).

### As a Windows program (Graviton.exe)

```bash
pip install pyinstaller
python outils/construire_exe.py
```

Produces `dist/Graviton/Graviton.exe`, a self-contained folder (about 260 MB) that runs without Python and can be copied as is to another PC or a USB stick. Captures go to `Documents\Graviton`. ASTAP and the ZWO SDK (ASIStudio) are installed separately.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Citing

Graviton is a pre-release (version 0.9.0, see `CHANGELOG.md`). Citation metadata is in `CITATION.cff`; the
**About** button in the app shows the version and copies the reference.

## License

Open plans and code, **free for non-commercial use**. Software under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) (`LICENSE`). Build it, modify it and share it for personal, educational or research use. **Selling it, or using it in a commercial product, needs my written permission: for commercial use, contact me.**
