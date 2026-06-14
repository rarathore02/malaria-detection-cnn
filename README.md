# 🔬 End-to-End Malaria Diagnostic Pipeline with CNN & Grad-CAM

A high-performance Computer Vision system developed locally to automate the detection of malaria parasites (*Plasmodium*) in thin blood smear cell images. Built using custom Convolutional Neural Networks (CNN) and optimized explicitly for **Apple Silicon (M1/M2) GPU hardware acceleration**. Features **Grad-CAM (Gradient-weighted Class Activation Mapping)** for clinical interpretability and visual explainability.

## 🚀 Key Engineering Highlights
* **Hardware Acceleration:** Discovered and resolved TensorFlow optimization bugs on Apple Silicon by implementing the `tf.keras.optimizers.legacy.Adam` engine, dropping training iteration latency down significantly.
* **Explainable AI (XAI):** Developed an internal `tf.GradientTape` sub-model pipeline to extract final convolutional layer activations, mapping the precise geometric pixel regions triggering infection diagnoses.
* **Production Deployment:** Modularized experimental notebook steps into an isolated, parameter-driven terminal interface (`predict.py`) for automated batch integration.

---

## 📊 Performance Metrics
* **Final Training Accuracy:** 93.92%
* **Final Validation Accuracy:** 94.36%
* **Loss Function:** Binary Crossentropy (`0.1700` validation loss)
* **Optimization Speed:** ~19ms per step utilizing local M1 GPU Metal plugins.

---

## 🏗️ System Architecture
The network processes data using an efficient, memory-safe streaming design to prevent local RAM bottlenecks:
1. **Rescaling Layer:** Normalizes pixel feature vectors from `[0, 255]` to `[0, 1]`.
2. **Feature Extraction:** Three consecutive `Conv2D` layers (16, 32, and 64 filters respectively using ReLU activation) paired with `MaxPooling2D` layers to capture spatial abnormalities.
3. **Classification Head:** A `Flatten` layer transitioning into a 64-node dense network, capped with a final single-neuron `Sigmoid` layer calculating the target infection probability.

---

## 💻 Technical Usage

### 1. Environment Activation
```bash
source venv/bin/activate
