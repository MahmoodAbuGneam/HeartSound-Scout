# HeartSound Scout

An educational Python tool for analyzing heart sound recordings (phonocardiograms) to detect anomalies and pathological patterns.

## Features

- **Band-pass filtering** (20-200 Hz) of heart sound recordings
- **Automatic segmentation** of cardiac cycles (S1/S2 detection)
- **Anomaly detection** using statistical analysis
- **Pattern classification** (holosystolic murmurs, S3/S4-like patterns, etc.)
- **Visual reports** with waveforms, spectrograms, and RR intervals
- **Automatic output** with timestamped folders

## Requirements

```bash
pip install numpy scipy matplotlib soundfile jinja2 pandas
```

## Usage

### Basic Analysis
```bash
python heartsound_scout.py data/a0001.wav
```

### Live Microphone Input
```bash
python heartsound_scout.py --live
```

### Interactive Plots
```bash
python heartsound_scout.py data/a0001.wav --show
```

## Output

Each analysis creates a timestamped folder: `out/filename_YYYYMMDD_HHMMSS/`

**Files generated:**
- `report.html` - Main analysis report (auto-opens in browser)
- `wave_envelope.png` - Filtered signal and envelope
- `spectrogram.png` - Frequency analysis
- `rr_plot.png` - RR interval analysis
- `clean.wav` - Processed audio file

## Data Format

Place your `.wav` files in the `data/` folder. The tool works with:
- Mono audio files
- Any sampling rate (automatically resampled to 2 kHz)
- PhysioNet Challenge 2016 dataset format (`.wav`, `.dat`, `.hea` files)

## Educational Purpose

⚠️ **This tool is for educational purposes only and should not be used for medical diagnosis.**

## License

Open source - feel free to modify and improve!
