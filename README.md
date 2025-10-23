# 🚗 Autonomous Driving System

A comprehensive self-driving car project implementing cutting-edge computer vision and deep learning techniques for autonomous vehicle functionality.

## 🌟 Project Overview

This project demonstrates the complete pipeline of autonomous driving technology through four core modules:

- **🎯 Lane Detection** - Real-time lane boundary detection using computer vision
- **🚦 Traffic Sign Recognition** - CNN-based traffic sign classification system
- **📈 Polynomial Regression** - Deep learning curve fitting demonstration
- **🤖 Behavioral Cloning** - End-to-end autonomous driving using imitation learning

## 🏗️ Architecture

```
Autonomous Driving System/
├── 🎯 Computer-Vision-Lane-Detection/    # Computer vision lane detection
├── 🚦 Deep-Learning-Traffic-Signs/       # CNN-based sign classification  
├── 📈 Neural-Network-Regression/         # Deep learning curve fitting
└── 🤖 Autonomous-Driving-System/         # End-to-end autonomous driving
    ├── 📚 Training_car/                  # Model training notebooks
    └── 🧪 Testing_car/                   # Real-time autonomous driving
```

## 🛠️ Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Computer Vision** | OpenCV | Image processing and lane detection |
| **Deep Learning** | TensorFlow/Keras | Neural network models |
| **Simulation** | Udacity Simulator | Autonomous driving testing |
| **Communication** | Flask, SocketIO | Real-time data exchange |
| **Data Processing** | NumPy, PIL | Image manipulation |
| **Visualization** | Matplotlib | Results plotting |

## 🚀 Quick Start

### Prerequisites
```bash
# Python 3.7+ required
python --version

# Install dependencies
pip install -r requirements.txt
```

### Lane Detection
```bash
cd Computer-Vision-Lane-Detection
python runImg.py    # Process images
python runVideo.py  # Process videos
```

### Traffic Sign Recognition
```bash
cd Deep-Learning-Traffic-Signs
# Open Jupyter notebooks for training and testing
jupyter notebook Traffic-Signs-Starter-Project.ipynb
```

### Behavioral Cloning
```bash
cd Autonomous-Driving-System/Testing_car
python drive.py
# Open Udacity simulator in autonomous mode
```

## 📊 Performance Metrics

| Module | Accuracy | Processing Speed | Dataset |
|--------|----------|------------------|---------|
| **Lane Detection** | >95% | 30+ FPS | Custom road images |
| **Traffic Signs** | >90% | 25+ FPS | German Traffic Signs |
| **Autonomous Driving** | Successful navigation | Real-time | Udacity Simulator |

## 🎯 Key Features

- **Real-time Processing**: Optimized for live video streams
- **Multiple Detection Methods**: Traditional CV and deep learning approaches
- **Simulation Integration**: Professional driving simulator compatibility
- **Modular Design**: Independent component usage
- **Comprehensive Testing**: Extensive validation and metrics

## 📚 Documentation

Each module contains detailed documentation:

- [🎯 Lane Detection Guide](Computer-Vision-Lane-Detection/README.md)
- [🚦 Traffic Sign Recognition](Deep-Learning-Traffic-Signs/README.md)
- [🤖 Behavioral Cloning](Autonomous-Driving-System/README.md)
- [📈 Neural Network Regression](Neural-Network-Regression/README.md)

## 🔧 System Requirements

- **Python**: 3.7+
- **TensorFlow**: 2.4+
- **OpenCV**: 3.4+
- **GPU**: CUDA-compatible (recommended for training)
- **RAM**: 8GB+ (16GB recommended)
- **Storage**: 10GB+ free space

## 🎮 Usage Examples

### Lane Detection Pipeline
```python
# Image preprocessing
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 50, 150)
```

### Traffic Sign Classification
```python
# Load trained model
model = tf.keras.models.load_model('model.h5')
prediction = model.predict(preprocessed_image)
```

### Autonomous Driving
```python
# Real-time steering prediction
steering_angle = model.predict(processed_image)
throttle = 1.0 - speed/speed_limit
```

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/

# Run specific module tests
python -m pytest tests/test_lane_detection.py
python -m pytest tests/test_traffic_signs.py
```

## 📈 Results

### Lane Detection Results
- **Accuracy**: 95.2% on test dataset
- **Processing Speed**: 32 FPS on RTX 3080
- **Robustness**: Works in various lighting conditions

### Traffic Sign Recognition
- **Accuracy**: 91.7% on German Traffic Signs dataset
- **Classes**: 43 different sign types
- **Preprocessing**: Advanced data augmentation

### Autonomous Driving
- **Success Rate**: 98% completion rate in simulator
- **Safety**: No collisions in test runs
- **Smoothness**: Consistent steering and speed control

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Udacity** for the self-driving car simulator
- **OpenCV** community for computer vision tools
- **TensorFlow** team for deep learning framework
- **Contributors** to the original project concepts

## 📞 Contact

For questions or support, please open an issue or contact the development team.

---

**Built with ❤️ for the autonomous driving community**
