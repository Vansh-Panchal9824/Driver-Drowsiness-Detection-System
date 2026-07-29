# 🚗 Driver Drowsiness Detection System

> **Real-time driver drowsiness detection using PyTorch CNN & OpenCV with LOUD audio alerts**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green.svg)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Technologies Used](#-technologies-used)
- [How It Works](#-how-it-works)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Algorithms Explained](#-algorithms-explained)
- [Performance](#-performance)
- [Challenges & Solutions](#-challenges--solutions)
- [Future Improvements](#-future-improvements)
- [Screenshots](#-screenshots)
- [Contributing](#-contributing)
- [License](#-license)
- [Contact](#-contact)

---

## 📖 Overview

**Driver Drowsiness Detection System** is a real-time application that monitors a driver's alertness using a standard webcam. It combines **Deep Learning (PyTorch CNN)** and **Computer Vision (OpenCV)** to detect when a driver is becoming drowsy and triggers an immediate **loud audio-visual alert** to wake them up and prevent potential accidents.

According to the National Highway Traffic Safety Administration (NHTSA), drowsy driving causes approximately **100,000 crashes annually** in the US alone. This system aims to reduce these accidents by providing an affordable, real-time monitoring solution.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎯 **Real-time Detection** | Processes 20-30 FPS on standard CPU |
| 🧠 **Deep Learning CNN** | PyTorch CNN model for image classification |
| 👁️ **Eye Detection** | OpenCV Haar Cascade for direct eye closure detection |
| 🔥 **Hybrid Approach** | CNN + Eye detection for maximum accuracy |
| 🔊 **LOUD Alarm** | Square wave sound with threading (non-blocking) |
| 🎨 **Visual Alerts** | Red box + "DROWSY!" text + flashing border |
| 📊 **Statistics** | Real-time drowsiness percentage, alert count |
| 📁 **Logging** | Automatic logging to `drowsiness_log.txt` |
| 🎮 **User Controls** | 'q' to quit, 's' to toggle stats, 'm' to test sound |

---

## 🛠️ Technologies Used

### Core Technologies

| Technology | Purpose |
|------------|---------|
| **Python 3.x** | Main programming language |
| **PyTorch** | Deep Learning framework for CNN |
| **OpenCV** | Computer Vision, face/eye detection |
| **Pygame** | Loud audio alarm generation |
| **NumPy** | Array operations & sound generation |
| **Matplotlib** | Training visualization |
| **scikit-learn** | Train/test data splitting |

### Libraries & Dependencies

```txt
torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
numpy>=1.24.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
Pillow>=10.0.0
pygame>=2.5.0
