<p align="center"><img src="docs/demarrage_apercu.gif" width="640" alt="Graviton"></p>

# Graviton software

*English · [Français](README.fr.md)*

Desktop application that drives the [Graviton](https://github.com/nktrois/graviton) motorized focuser, the Graviton EQ5 mount and a ZWO camera. CAD files and firmware: [graviton-hardware](https://github.com/nktrois/graviton-hardware).

![Graviton interface](docs/interface.png)

| EQ5 declination axis | Direct-drive train | EQ5 right-ascension axis |
| :---: | :---: | :---: |
| ![DEC axis](docs/figures/materiel_axe_dec.jpg) | ![Drive train](docs/figures/materiel_eclate.jpg) | ![RA axis](docs/figures/materiel_axe_ad.jpg) |

*The [Graviton hardware](https://github.com/nktrois/graviton-hardware): NEMA 17 motors driving the EQ5 worm shafts directly, 3D-printed in ASA (renders of the actual CAD files).*

> [!NOTE]
> Used on the real telescope (Maksutov 150/1800, Graviton EQ5, Graviton focuser, ZWO ASI585MC) on the bench and in
> daylight, plus one night on the Moon with the telescope pointed by hand. Tracking and autofocus are not validated at
> night yet. The 171 automated tests run on simulators; the mount tests drive the real ESP32 firmware compiled for
> the PC. **The EQ5 has no mechanical end-stops and the travel limits of the firmware
> are the ones of my mount: do not leave a GOTO unattended.**

## What works on the real hardware

- **Mount**: LX200 driver for the Graviton EQ5 firmware, both axes; hand controller, GOTO, tracking, STOP.
- **Focuser**: Moonlite driver, manual moves and contrast autofocus, with a daytime mode for scenes that
  fill the frame (field log in French: [`docs/ESSAIS_TERRAIN.md`](docs/ESSAIS_TERRAIN.md)).
- **Camera**: ZWO ASI585MC, live preview, SER video and FITS captures.
- **Travel limits survey**: [`outils/releve_butees.py`](outils/releve_butees.py), the mount moves only while a key
  is held. With firmware 0.4.0 the board has its own [travel limits](https://github.com/nktrois/graviton-hardware/blob/main/hardware/monture/eq5/butees/README.md): Graviton asks you to confirm the home position before the first move (tested on a PC only).
- **Plugins**: Python files dropped in `Documents\Graviton\plugins` get their own panel and see the target,
  profile, camera, mount and focuser. Two offline plugins come with Graviton, *Muon Planetary* (planet size in
  pixels, sampling, suggested Barlow and capture window) and *Muon Deep Sky* (object size against the field,
  mosaic). A crashing plugin is stopped without taking the app down (`plugins.py`).

The rest has only run on simulators and on sample files: plate solving with ASTAP, star autofocus, polar alignment,
guiding, stacking, wavelets, mosaics and capture sequences.

Full French user manual: [`docs/GUIDE_UTILISATION.md`](docs/GUIDE_UTILISATION.md).

## Run

```bash
pip install -r requirements.txt
python -m graviton_planetaire
```

Add `--sans-intro` to skip the startup animation. Select **Simulation complète** then click **Connecter** to try everything without hardware. For real hardware, choose the focuser and EQ5 mount COM ports plus your ZWO SDK library (`ASICamera2.dll`).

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

About five minutes. The mount tests need `g++` and a copy of graviton-hardware next to this folder, otherwise they are
skipped.

## Citing

Graviton is a pre-release (version 0.9.2, see `CHANGELOG.md`). Citation metadata is in `CITATION.cff`; the
**About** button in the app shows the version and copies the reference.

## License

Free for non-commercial use, under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) (`LICENSE`). Build it, modify it and share it for personal, educational or research use. Selling it, or using it in a commercial product, needs my written permission: contact me.
