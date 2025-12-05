# Image Morpher (GPU Accelerated)

A high-performance particle simulation that morphs one image into
another using an approximation of Optimal Transport theory. Built with
Python and Taichi, leveraging GPU acceleration via Metal (macOS),
Vulkan, or CUDA.

![Demo GIF](assets/demo.gif) 

------------------------------------------------------------------------

## 🚀 Features

-   Massive Particle Count: Supports 160,000+ particles (400×400 grid)
    at real-time speeds.
-   GPU Accelerated: All particle physics are compiled to the GPU via
    Taichi.
-   Optimal Transport Approximation: Particles are sorted and matched by
    luminance, approximating the Monge--Kantorovich transport solution.
-   Fluid-like Motion: Particles move with sine-wave modulation for
    organic, fluid transitions.
-   Auto-Loop Behavior: Simulation holds the starting image for a few
    seconds before beginning the morph.

------------------------------------------------------------------------

## 🧠 How It Works

Instead of fading pixels like a typical cross-dissolve, each pixel
becomes an independent particle:

1.  Pixel Extraction: Luminance is calculated for every pixel in the
    source and destination images.

2.  Sorting: Particles are sorted from darkest → brightest in both
    images.

3.  Matching: The *i-th darkest* pixel in Image A moves to the *i-th
    darkest* pixel in Image B. This approximates Optimal Transport
    without solving expensive linear-programming problems.

4.  Movement / Interpolation: Using linear interpolation (lerp) + sine
    modulation, particles travel smoothly to their assigned positions.

The result is a visually striking, physics-inspired image morphing
animation.

------------------------------------------------------------------------

## 🛠️ Installation

### Prerequisites

-   Python 3.8+
-   Any GPU supported by Taichi:
    -   Metal (macOS)
    -   Vulkan (Windows/Linux)
    -   CUDA (NVIDIA GPUs)

------------------------------------------------------------------------

### Steps

#### 1. Clone the repository

``` bash
git clone https://github.com/YOUR_USERNAME/image-morpher.git
cd image-morpher
```

#### 2. Install dependencies

``` bash
pip install -r requirements.txt
```

#### 3. Run the simulation

``` bash
python morph.py
```

------------------------------------------------------------------------

## ⚙️ Configuration

You can customize the simulation by editing variables at the top of
`morph.py`:

  ----------------------------------------------------------------------------
  Variable      Default   Description
  ------------- --------- ----------------------------------------------------
  IMAGE_SIZE    (400,     Resolution of the particle grid. Higher values
                400)      increase GPU/CPU load.

  SPEED         0.005     Speed of particle transitions. Lower values produce
                          slower, smoother motion.

  HOLD_FRAMES   300       Number of frames to wait (approx. 5 seconds) before
                          starting the morph.
  ----------------------------------------------------------------------------

------------------------------------------------------------------------

## 📂 Project Structure

    image-morpher/
    ├── assets/
    │   ├── start.jpg      # Source image
    │   ├── end.jpg        # Destination image
    │   └── demo.gif       # Demo recording (optional)
    ├── morph.py           # Main GPU simulation
    ├── requirements.txt   # Python dependencies
    └── README.md          # Documentation (this file)

You may replace `start.jpg` and `end.jpg` with any pair of same-sized
images.

------------------------------------------------------------------------

## 📜 License

This project is distributed under the MIT License. See the `LICENSE`
file for details.
