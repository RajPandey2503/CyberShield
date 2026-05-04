import numpy as np
import tensorflow as tf
from PIL import Image
import cv2
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base64

IMG_SIZE = 224

class DeepfakeDetector:
    def __init__(self, model_path='models/deepfake_model.h5'):
        self.model = tf.keras.models.load_model(model_path)
        self.preprocess = tf.keras.applications.efficientnet.preprocess_input
        self.invert = True  # fake=0, real=1 → invert so high prob = fake

    def _load_image(self, source) -> np.ndarray:
        if isinstance(source, bytes):
            img = Image.open(io.BytesIO(source)).convert('RGB')
        else:
            img = Image.open(source).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        return np.array(img)

    def predict(self, source) -> dict:
        img_array = self._load_image(source)
        x = self.preprocess(img_array.astype(np.float32))
        x = np.expand_dims(x, axis=0)

        prob = float(self.model.predict(x, verbose=0)[0][0])
        if self.invert:
            prob = 1.0 - prob  # high prob now means fake

        label = 'deepfake' if prob >= 0.5 else 'real'

        return {
            'label':      label,
            'confidence': round(prob, 4),
            'risk_score': round(prob * 100, 1),
            'is_fake':    label == 'deepfake'
        }

    def gradcam(self, source) -> str:
        """Returns base64-encoded Grad-CAM heatmap image."""
        img_array = self._load_image(source)
        x = self.preprocess(img_array.astype(np.float32))
        x = np.expand_dims(x, axis=0)

        # Find last conv layer
        last_conv = None
        for layer in reversed(self.model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv = layer.name
                break

        if last_conv is None:
            return None

        grad_model = tf.keras.models.Model(
            inputs=self.model.input,
            outputs=[self.model.get_layer(last_conv).output, self.model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(x)
            loss = predictions[:, 0]

        grads = tape.gradient(loss, conv_outputs)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap).numpy()
        heatmap = np.maximum(heatmap, 0)
        heatmap /= (heatmap.max() + 1e-8)

        # Overlay on original image
        heatmap_resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
        heatmap_color = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
        )
        overlay = cv2.addWeighted(
            cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR), 0.6,
            heatmap_color, 0.4, 0
        )

        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(img_array)
        axes[0].set_title('Original', fontsize=11)
        axes[0].axis('off')
        axes[1].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        axes[1].set_title('Grad-CAM Heatmap', fontsize=11)
        axes[1].axis('off')
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=120, bbox_inches='tight')
        plt.close()
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')