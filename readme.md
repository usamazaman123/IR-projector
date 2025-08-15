# Art Gallery Projector System - Depth Map and Canvas Detection

This project involves the development of a custom system to detect and project art pieces (like paintings and canvases) in art galleries. The system utilizes Kinect v2 to gather depth data, processes the data to generate depth maps, and detects the artwork for projection purposes.

## Project Overview

The system includes:
- Depth map generation from RGB images.
- Canvas detection using depth frames.
- Calculation of distance and size of detected canvases.
- Visualization of results with distance and size annotations.

The system is implemented using OpenCV and is designed to run on Raspberry Pi with Kinect v2 for depth sensing.

## Features

- **Depth Map Generation**: Converts RGB images to simulated depth maps based on grayscale conversion and edge detection.
- **Canvas Detection**: Identifies flat, square canvases in depth frames using contours.
- **Distance and Size Calculation**: Measures the distance from the Kinect camera to the canvas and calculates the size of the detected canvas.
- **Visualization**: Generates a side-by-side visualization of the original image and depth map, with detected contours and calculated values.

## Technologies Used

- **OpenCV**: For image processing and computer vision tasks.
- **NumPy**: For numerical operations and handling depth data.
- **Matplotlib**: For plotting and visualizing data (optional).
- **Kinect v2**: For depth sensing and canvas detection.
- **Raspberry Pi OS**: The development environment for this project.

## Setup Instructions

1. **Install Dependencies**:
   Ensure that you have the required libraries installed:
   ```bash
   pip install opencv-python numpy matplotlib

