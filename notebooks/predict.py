import os
import sys
import argparse
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

def preprocess_image(image_path, target_size=(96, 96)):
    """Loads a raw cell image, handles color channels, and resizes it."""
    if not os.path.exists(image_path):
        print(f"\n[Error] Image file not found at: {image_path}")
        print("Please check your file path alignment.")
        sys.exit(1)
        
    raw_bgr = cv2.imread(image_path)
    rgb_img = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    resized_img = cv2.resize(rgb_img, target_size)
    input_batch = np.expand_dims(resized_img, axis=0)
    return resized_img, input_batch

def generate_gradcam(model, input_batch, original_resized, layer_name="conv2d_2"):
    """Generates a Grad-CAM heatmap and overlays it onto the resized image."""
    try:
        grad_model = tf.keras.models.Model(
            inputs=[model.inputs],
            outputs=[model.get_layer(layer_name).output, model.output]
        )
        
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(input_batch)
            loss_value = predictions[0]

        grads = tape.gradient(loss_value, conv_outputs)
        
        cast_conv_outputs = tf.cast(conv_outputs > 0, "float32")
        cast_grads = tf.cast(grads > 0, "float32")
        guided_grads = cast_conv_outputs * cast_grads * grads
        weights = tf.reduce_mean(guided_grads[0], axis=(0, 1))
        
        cam = np.ones(conv_outputs[0].shape[0:2], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * conv_outputs[0][:, :, i]
            
        cam = np.maximum(cam, 0)
        heatmap = (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-10)
        heatmap = cv2.resize(heatmap, (96, 96))
        heatmap = np.uint8(255 * heatmap)
        
        jet_heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        jet_heatmap = cv2.cvtColor(jet_heatmap, cv2.COLOR_BGR2RGB)
        superimposed_img = cv2.addWeighted(original_resized, 0.6, jet_heatmap, 0.4, 0)
        
        return cv2.cvtColor(superimposed_img, cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"\n[Warning] Grad-CAM generation failed: {e}")
        return None

def main():
    print("\n=============================================")
    print("[System] Initializing Malaria Diagnostic Utility")
    print("=============================================")
    
    parser = argparse.ArgumentParser(description="Malaria Prediction Tool")
    parser.add_argument("--image", type=str, required=True, help="Path to image")
    args = parser.parse_args()

    # Look for model in current directory or parent directory
    model_name = 'malaria_cnn_model.h5'
    model_path = model_name
    if not os.path.exists(model_path):
        model_path = os.path.join('..', model_name)
        
    if not os.path.exists(model_path):
        print(f"[Error] Trained model file '{model_name}' not found.")
        print("Please ensure your saved model file is in your root or notebooks folder.")
        sys.exit(1)

    print(f"[System] Loading neural network layers from: {model_path}")
    model = load_model(model_path, compile=False)

    print("[System] Processing cell sample geometry...")
    original_resized, processed_image = preprocess_image(args.image)

    print("[System] Executing feature prediction matrices...")
    prediction = model.predict(processed_image, verbose=0)
    confidence = prediction[0][0]

    print("\n=============================================")
    print("         MALARIA DIAGNOSTIC REPORT          ")
    print("=============================================")
    print(f"Target Image: {os.path.basename(args.image)}")
    print(f"Raw Output Probability Score: {confidence:.4f}")
    print("---------------------------------------------")

    if confidence > 0.5:
        print(f"DIAGNOSIS: PARASITIZED (Malaria Detected)")
        print(f"CONFIDENCE: {confidence * 100:.2f}%")
        print("\n[Grad-CAM] Extracting activation maps...")
        
        output_heatmap = generate_gradcam(model, processed_image, original_resized)
        if output_heatmap is not None:
            output_name = f"diag_explain_{os.path.basename(args.image)}"
            cv2.imwrite(output_name, output_heatmap)
            print(f"[Grad-CAM] Map saved locally as: '{output_name}'")
    else:
        print(f"DIAGNOSIS: UNINFECTED (Healthy Cell)")
        print(f"CONFIDENCE: {(1 - confidence) * 100:.2f}%")
        print("\n[Grad-CAM] Analysis complete: No parasitic cell markers found.")
    print("=============================================\n")

# This explicit execution hook must sit completely flush against the left margin!
if __name__ == "__main__":
    main()