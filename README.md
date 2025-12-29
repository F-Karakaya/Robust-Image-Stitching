# Robust Image Stitching
### Homography-Based Panorama Stitching with Distance Blending and Maximum Valid Rectangle Cropping

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg)
![Stitching](https://img.shields.io/badge/Task-Image%20Stitching-orange.svg)
![Panorama](https://img.shields.io/badge/Output-Panorama-purple.svg)

---

## 📌 Project Overview

**Robust Image Stitching** is a practical and production-oriented image stitching pipeline that
automatically aligns, blends, and crops pairs of overlapping images to generate clean panoramas.

Unlike naïve stitching approaches, this repository focuses on **robustness** and **visual correctness**
by combining:

- Feature-based homography estimation
- Distance-transform-based blending
- Maximum valid rectangle cropping (no black borders)

The goal is to provide a **reliable, fast, and explainable** stitching solution that works well for
both **research** and **industrial computer vision** workflows.

---

## 🎯 Key Features

- Automatic left–right image pairing
- SIFT + RANSAC-based homography estimation
- Seamless blending using distance transforms
- Robust post-processing crop that removes all invalid canvas regions
- Batch processing support
- Minimal dependencies (pure OpenCV + NumPy + Numba)

---

## 🧠 Pipeline Summary

The stitching pipeline consists of four main stages:

1. **Feature Matching & Homography**
   - Detects SIFT keypoints
   - Matches features using Lowe’s ratio test
   - Estimates a robust homography via RANSAC

2. **Warping & Blending**
   - Warps the right image onto the left image canvas
   - Uses distance transform weighting to avoid visible seams

3. **Maximum Valid Rectangle Cropping**
   - Detects valid (non-black) regions
   - Finds the largest axis-aligned rectangle fully inside valid pixels
   - Removes all black borders introduced by warping

4. **Batch Execution**
   - Automatically pairs `_left.png` and `_right.png` images
   - Saves both raw stitched and cropped results

---

## 📁 Repository Structure

```text
Robust-Image-Stitching/
├── input/
│   ├── ballon_left.png        (left view of the scene)
│   ├── ballon_right.png       (right view of the same scene)
│   ├── city_left.png          (left view of city scene)
│   ├── city_right.png         (right view of city scene)
│   ├── park_left.png          (left view of park scene)
│   └── park_right.png         (right view of park scene)
│
├── output/
│   ├── ballon_smart_stitched_result.png            (raw stitched panorama)
│   ├── ballon_smart_stitched_result_cropped.png    (final cropped panorama)
│   ├── city_smart_stitched_result.png
│   ├── city_smart_stitched_result_cropped.png
│   ├── park_smart_stitched_result.png
│   └── park_smart_stitched_result_cropped.png
│
└── overlap_combine.py          (main stitching pipeline)
```

---

## 🖼️ Visual Examples

Below are three complete examples demonstrating the full pipeline:
**left image → right image → stitched → cropped**.

---

### 🎈 Example 1: Ballon Scene

**Input Images**

![Ballon Left](input/ballon_left.png)
![Ballon Right](input/ballon_right.png)

**Stitched Result**

![Ballon Stitched](output/ballon_smart_stitched_result.png)

**Final Cropped Output**

![Ballon Cropped](output/ballon_smart_stitched_result_cropped.png)

---

### 🏙️ Example 2: City Scene

**Input Images**

![City Left](input/city_left.png)
![City Right](input/city_right.png)

**Stitched Result**

![City Stitched](output/city_smart_stitched_result.png)

**Final Cropped Output**

![City Cropped](output/city_smart_stitched_result_cropped.png)

---

### 🌳 Example 3: Park Scene

**Input Images**

![Park Left](input/park_left.png)
![Park Right](input/park_right.png)

**Stitched Result**

![Park Stitched](output/park_smart_stitched_result.png)

**Final Cropped Output**

![Park Cropped](output/park_smart_stitched_result_cropped.png)

---

## ⚙️ How to Run

1. Place your `_left.png` and `_right.png` image pairs inside the `input/` directory  
2. Run the main script:

```bash
python overlap_combine.py
```

3. Results will be saved automatically to the `output/` directory.

No manual filename changes are required.

---

## 📌 Typical Use Cases

- Panorama generation
- Aerial / drone image stitching
- Industrial inspection imaging
- Multi-camera vision systems
- Academic computer vision experiments
- Benchmarking feature-matching pipelines

---

## 🧪 Why Maximum Valid Rectangle Cropping?

Most stitching pipelines leave black borders after warping.
This repository explicitly solves that problem by:

- Detecting valid pixel regions
- Computing the **largest possible clean rectangle**
- Ensuring the final output contains **only meaningful image content**

This makes the results immediately usable for downstream tasks.

---

## ⚙️ Design Philosophy

- Deterministic behavior
- Fast execution
- Readable and maintainable code
- No deep learning dependency
- Practical engineering focus

---

## 👤 Author

**Furkan Karakaya**  
AI & Computer Vision Engineer  
📧 se.furkankarakaya@gmail.com  

---

⭐ If you find this project useful, feel free to star the repository or contribute improvements.
