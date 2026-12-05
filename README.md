# AI-Powered Spatial Audio Navigation System for Visually Impaired People

An indoor environmental awareness prototype that combines **YOLOv11n** object detection, **MiDaS Small** monocular depth estimation, and **3D spatial audio synthesis** to communicate surrounding object locations through stereo headphones—reducing the cognitive load of continuous voice instructions.

## How It Works
1. **Object Detection (`YOLOv11n`):** Detects indoor objects (confidence threshold `0.35`) and extracts bounding-box centroids.
2. **Monocular Depth Estimation (`MiDaS Small`):** Generates a dense depth map and computes the median depth inside each bounding box to estimate relative distance (`Z`).
3. **Spatial Coordinate Mapping:** Converts each detection into normalized azimuth (`X ∈ [-1, 1]`), elevation (`Y ∈ [-1, 1]`), and estimated depth (`Z`).
4. **3D Spatial Audio Synthesis:**
   - **X (Azimuth) → Stereo Panning:** Equal-power left/right channel panning.
   - **Y (Elevation) → Pitch:** Maps vertical position to a `300 Hz – 850 Hz` tone.
   - **Z (Depth) → Volume & Muffling:** Applies distance-based gain attenuation and low-pass smoothing for distant objects (`Z > 1.2 m`).
5. **Visual Tagging (In Progress):** Custom fiducial visual tags (`TAG #0: Personal Item`, `TAG #1: Secondary Item`) designed for personal object identification and prioritization.

## Sample Spatial Output (Indoor Scene)
| Detected Object | Azimuth (X) | Elevation (Y) | Estimated Depth (Z) |
| :--- | :---: | :---: | :---: |
| Cup | `+0.20` | `-0.36` | `1.22 m` |
| Dining Table | `-0.00` | `-0.33` | `1.51 m` |
| Bowl (Near) | `-0.24` | `-0.19` | `1.78 m` |
| Vase | `-0.08` | `+0.45` | `3.23 m` |
| Bowl (Far) | `-0.61` | `+0.48` | `3.46 m` |

## Tech Stack
- **Computer Vision & Depth:** Python, PyTorch, Ultralytics YOLOv11n, Intel MiDaS Small, OpenCV
- **Spatial Audio & Visualization:** NumPy, SoundDevice, Pygame

## Repository Structure
```text
spatial-audio-navigation/
├── perception.py        # YOLOv11n + MiDaS Small detection & 3D coordinate extraction
├── spatial_audio.py     # 3D spatial audio cue synthesis (panning, pitch, muffling)
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

## Quickstart
```bash
git clone [https://github.com/praphulc/spatial-audio-navigation.git](https://github.com/praphulc/spatial-audio-navigation.git)
cd spatial-audio-navigation
pip install -r requirements.txt
```

## Collaborators
Built with Basil Kuriakose and Pranavan Karthik under the guidance of Dr. Sahaaya Arul Mary S A — Department of AI and Data Science Engineering, CHRIST (Deemed to be University), Bengaluru (Sept 2026).
