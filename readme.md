# 🧩 Explainable CV for Torn Edge Verification

## 📝 Overview

In certain covert operations, such as **hawala money transfers**, or **legally binding agreements**, documents are often torn in half intentionally. Each half is transported or stored separately for security, privacy, or proof. The ability to verify whether two such torn halves were once part of the same original document is vital in:

- 🕵️‍♂️ Criminal Investigations (e.g. Hawala transactions)
- 🧾 Legal Contract Validation
- 🔍 Forensic Document Examination

This project builds a **visually explainable computer vision application** to verify whether two torn parts **belong to the same A4 document**.

---

## 🎯 Objective

🔹 Allow a user to **upload two torn halves** through a simple interface  
🔹 Automatically **extract contours**, isolate **torn edges**, and **match** them  
🔹 Display **step-by-step visualizations** of all intermediate steps  
🔹 Finally, **declare** whether the two halves match (`Good`) or not (`Bad`)

---

## 📸 Dataset Collection

✅ **39 A4 sheets** torn by hand  
✅ Each half photographed with **two different cameras**  
✅ Background and lighting conditions kept **identical**  
✅ Ensures diversity in orientation, resolution, and texture

---

## 🧪 Challenges Addressed

- ⚠️ **Camera inconsistencies** (angle, resolution, lighting)
- 🎨 **Texture noise** and document tampering
- 🔄 Torn edge alignment under **different transformations**
- 👀 Need for **explainability** and **intermediate verification**

---

## 🧠 Approach

### 🖼️ Image Preprocessing Pipeline
1. 📷 **Grayscale Conversion**
2. ✨ **Image Smoothing**
    - Gaussian Filter (3×3 & 5×5)
    - Bilateral Filter
    - Adaptive filtering based on noise levels
3. 🎯 **Edge Detection** (e.g. Canny)
4. 🔍 **Contour Extraction** (retaining largest contour)

### ✂️ Torn Edge Isolation (from contour)
- Step 1: Filter points along **X-axis**
- Step 2: Further refine along **Y-axis**
- ➕ Stored as `.npy` arrays for later use

### 🧭 Edge Matching with GICP
- Uses **Generalized Iterative Closest Point (GICP)** to align edge contours
- Handles **non-uniform sampling** and **partial deformations**
- Outputs matching score and transformation

---
