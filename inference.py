"""
Inference script for prediction on new images
"""
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
import os
import argparse
from model import create_model


class ObjectDetector:
    """Object detection inference class"""
    
    def __init__(self, model_path, class_names, device='cuda', img_size=512):
        self.device = device
        self.img_size = img_size
        self.class_names = class_names
        self.num_classes = len(class_names)
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Reverse transforms for visualization
        self.reverse_transform = transforms.Compose([
            transforms.Normalize(mean=[0., 0., 0.], 
                               std=[1/0.229, 1/0.224, 1/0.225]),
            transforms.Normalize(mean=[-0.485, -0.456, -0.406], 
                               std=[1., 1., 1.])
        ])
    
    def _load_model(self, model_path):
        """Load trained model"""
        print(f"Loading model from {model_path}")
        
        # Create model
        model = create_model(num_classes=self.num_classes)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Set to evaluation mode
        model.eval()
        model.to(self.device)
        
        print(f"Model loaded successfully!")
        print(f"Trained for {checkpoint['epoch']} epochs")
        print(f"Best validation loss: {checkpoint['best_val_loss']:.4f}")
        
        return model
    
    def preprocess_image(self, image_path):
        """Preprocess image for inference"""
        # Load image
        if isinstance(image_path, str):
            image = Image.open(image_path).convert('RGB')
        else:
            image = image_path  # Assume it's already a PIL Image
        
        original_size = image.size  # (width, height)
        
        # Apply transforms
        input_tensor = self.transform(image)
        input_batch = input_tensor.unsqueeze(0)  # Add batch dimension
        
        return input_batch, image, original_size
    
    def postprocess_predictions(self, outputs, confidence_threshold=0.5, nms_threshold=0.5):
        """Post-process model outputs"""
        class_logits = outputs['class_logits']  # [1, num_queries, num_classes+1]
        bbox_coords = outputs['bbox_coords']    # [1, num_queries, 4]
        
        # Apply softmax to get probabilities
        class_probs = F.softmax(class_logits, dim=-1)
        
        # Get foreground probabilities (exclude background class)
        foreground_probs = class_probs[0, :, :-1]  # [num_queries, num_classes]
        max_probs, max_classes = torch.max(foreground_probs, dim=-1)
        
        # Filter by confidence threshold
        valid_mask = max_probs > confidence_threshold
        
        if valid_mask.sum() == 0:
            return {
                'scores': torch.tensor([]),
                'labels': torch.tensor([]),
                'boxes': torch.tensor([]).reshape(0, 4)
            }
        
        valid_probs = max_probs[valid_mask]
        valid_classes = max_classes[valid_mask]
        valid_boxes = bbox_coords[0, valid_mask]  # [N, 4]
        
        # Apply Non-Maximum Suppression
        if len(valid_probs) > 0:
            keep_indices = self.nms(valid_boxes, valid_probs, nms_threshold)
            
            final_scores = valid_probs[keep_indices]
            final_classes = valid_classes[keep_indices]
            final_boxes = valid_boxes[keep_indices]
        else:
            final_scores = torch.tensor([])
            final_classes = torch.tensor([])
            final_boxes = torch.tensor([]).reshape(0, 4)
        
        return {
            'scores': final_scores,
            'labels': final_classes,
            'boxes': final_boxes
        }
    
    def nms(self, boxes, scores, threshold):
        """Non-Maximum Suppression"""
        if len(boxes) == 0:
            return torch.tensor([], dtype=torch.long)
        
        # Convert to [x1, y1, x2, y2] format
        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2
        
        # Compute areas
        areas = (x2 - x1) * (y2 - y1)
        
        # Sort by scores
        _, indices = scores.sort(descending=True)
        keep = []
        
        while len(indices) > 0:
            # Pick the box with highest score
            current = indices[0]
            keep.append(current.item())
            
            if len(indices) == 1:
                break
            
            # Compute IoU with remaining boxes
            remaining = indices[1:]
            
            # Intersection coordinates
            xx1 = torch.max(x1[current], x1[remaining])
            yy1 = torch.max(y1[current], y1[remaining])
            xx2 = torch.min(x2[current], x2[remaining])
            yy2 = torch.min(y2[current], y2[remaining])
            
            # Intersection area
            w = torch.clamp(xx2 - xx1, min=0)
            h = torch.clamp(yy2 - yy1, min=0)
            intersection = w * h
            
            # Union area
            union = areas[current] + areas[remaining] - intersection
            
            # IoU
            iou = intersection / union
            
            # Keep boxes with IoU less than threshold
            mask = iou <= threshold
            indices = remaining[mask]
        
        return torch.tensor(keep, dtype=torch.long)
    
    def predict(self, image_path, confidence_threshold=0.5, nms_threshold=0.5):
        """Run inference on a single image"""
        # Preprocess image
        input_batch, original_image, original_size = self.preprocess_image(image_path)
        input_batch = input_batch.to(self.device)
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(input_batch)
        
        # Post-process predictions
        predictions = self.postprocess_predictions(
            outputs, confidence_threshold, nms_threshold
        )
        
        return predictions, original_image, original_size
    
    def predict_batch(self, image_paths, confidence_threshold=0.5, nms_threshold=0.5):
        """Run inference on multiple images"""
        results = []
        
        for image_path in image_paths:
            predictions, original_image, original_size = self.predict(
                image_path, confidence_threshold, nms_threshold
            )
            results.append({
                'image_path': image_path,
                'predictions': predictions,
                'original_image': original_image,
                'original_size': original_size
            })
        
        return results
    
    def visualize_predictions(self, image_path, predictions, original_image, 
                            original_size, save_path=None, show=True):
        """Visualize predictions on image"""
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        # Display original image
        ax.imshow(original_image)
        
        # Draw prediction boxes
        if len(predictions['scores']) > 0:
            for score, box, label in zip(predictions['scores'], predictions['boxes'], predictions['labels']):
                # Convert normalized coordinates to image coordinates
                cx, cy, w, h = box
                x1 = (cx - w/2) * original_size[0]
                y1 = (cy - h/2) * original_size[1]
                width = w * original_size[0]
                height = h * original_size[1]
                
                # Draw bounding box
                rect = patches.Rectangle(
                    (x1, y1), width, height,
                    linewidth=2, edgecolor='red', facecolor='none'
                )
                ax.add_patch(rect)
                
                # Draw label
                label_text = f"{self.class_names[label]} ({score:.2f})"
                ax.text(x1, y1 - 5, label_text,
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="red", alpha=0.7),
                       fontsize=10, color='white')
        
        ax.set_title(f"Object Detection Results - {os.path.basename(image_path)}")
        ax.axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
            print(f"Results saved to {save_path}")
        
        if show:
            plt.show()
    
    def detect_and_visualize(self, image_path, confidence_threshold=0.5, 
                           nms_threshold=0.5, save_path=None, show=True):
        """Complete detection and visualization pipeline"""
        # Run prediction
        predictions, original_image, original_size = self.predict(
            image_path, confidence_threshold, nms_threshold
        )
        
        # Print results
        print(f"\nDetection results for {os.path.basename(image_path)}:")
        print(f"Found {len(predictions['scores'])} objects")
        
        if len(predictions['scores']) > 0:
            for i, (score, label) in enumerate(zip(predictions['scores'], predictions['labels'])):
                print(f"  {i+1}. {self.class_names[label]}: {score:.3f}")
        
        # Visualize
        self.visualize_predictions(
            image_path, predictions, original_image, original_size, save_path, show
        )
        
        return predictions


def main():
    """Main inference function"""
    parser = argparse.ArgumentParser(description='Object Detection Inference')
    parser.add_argument('--model', required=True, help='Path to trained model')
    parser.add_argument('--image', required=True, help='Path to input image')
    parser.add_argument('--confidence', type=float, default=0.5, 
                       help='Confidence threshold')
    parser.add_argument('--nms', type=float, default=0.5, 
                       help='NMS threshold')
    parser.add_argument('--save', help='Path to save visualization')
    parser.add_argument('--no-show', action='store_true', 
                       help='Do not display image')
    parser.add_argument('--device', default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    # VOC class names
    class_names = [
        'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat',
        'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person',
        'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]
    
    # Create detector
    detector = ObjectDetector(
        model_path=args.model,
        class_names=class_names,
        device=args.device
    )
    
    # Run detection
    detector.detect_and_visualize(
        image_path=args.image,
        confidence_threshold=args.confidence,
        nms_threshold=args.nms,
        save_path=args.save,
        show=not args.no_show
    )


def demo_inference():
    """Demo inference function"""
    # Example usage
    model_path = "checkpoints/best_model.pth"
    
    # VOC class names
    class_names = [
        'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat',
        'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person',
        'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]
    
    # Create detector
    detector = ObjectDetector(model_path, class_names)
    
    # Example image path (you can change this)
    image_path = "sample_image.jpg"  # Replace with your image
    
    if os.path.exists(image_path):
        # Run detection
        detector.detect_and_visualize(
            image_path=image_path,
            confidence_threshold=0.5,
            save_path="detection_result.jpg"
        )
    else:
        print(f"Image {image_path} not found. Please provide a valid image path.")


if __name__ == "__main__":
    # Run demo
    demo_inference()
    
    # Or run with command line arguments
    # main()
