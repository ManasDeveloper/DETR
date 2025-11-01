"""
Evaluation metrics and testing pipeline for object detection
"""
import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import cv2


class AveragePrecision:
    """Compute Average Precision (AP) for object detection"""
    
    def __init__(self, iou_threshold=0.5):
        self.iou_threshold = iou_threshold
    
    def compute_ap(self, predictions, targets, num_classes):
        """Compute AP for all classes"""
        aps = {}
        
        for class_id in range(num_classes):
            # Filter predictions and targets for this class
            class_preds = []
            class_targets = []
            
            for pred, target in zip(predictions, targets):
                # Predictions
                pred_scores = pred['scores']
                pred_boxes = pred['boxes']
                pred_labels = pred['labels']
                
                # Filter by class
                class_mask = pred_labels == class_id
                if class_mask.sum() > 0:
                    class_preds.append({
                        'scores': pred_scores[class_mask],
                        'boxes': pred_boxes[class_mask]
                    })
                else:
                    class_preds.append({
                        'scores': torch.tensor([]),
                        'boxes': torch.tensor([]).reshape(0, 4)
                    })
                
                # Targets
                target_boxes = target['boxes']
                target_labels = target['labels']
                
                class_mask = target_labels == class_id
                if class_mask.sum() > 0:
                    class_targets.append({
                        'boxes': target_boxes[class_mask]
                    })
                else:
                    class_targets.append({
                        'boxes': torch.tensor([]).reshape(0, 4)
                    })
            
            # Compute AP for this class
            ap = self._compute_class_ap(class_preds, class_targets)
            aps[class_id] = ap
        
        return aps
    
    def _compute_class_ap(self, predictions, targets):
        """Compute AP for a single class"""
        # Collect all predictions with their scores
        all_preds = []
        for i, pred in enumerate(predictions):
            for j, (score, box) in enumerate(zip(pred['scores'], pred['boxes'])):
                all_preds.append((score.item(), i, j, box))
        
        # Sort by confidence score
        all_preds.sort(key=lambda x: x[0], reverse=True)
        
        # Count total ground truth objects
        total_gt = sum(len(target['boxes']) for target in targets)
        
        if total_gt == 0:
            return 0.0
        
        # Compute precision and recall
        tp = 0
        fp = 0
        precision = []
        recall = []
        
        matched_gt = set()
        
        for score, img_idx, box_idx, pred_box in all_preds:
            # Find best matching ground truth
            target = targets[img_idx]
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, gt_box in enumerate(target['boxes']):
                iou = self.compute_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            # Check if prediction is correct
            if best_iou >= self.iou_threshold:
                gt_key = (img_idx, best_gt_idx)
                if gt_key not in matched_gt:
                    tp += 1
                    matched_gt.add(gt_key)
                else:
                    fp += 1
            else:
                fp += 1
            
            # Compute precision and recall
            precision.append(tp / (tp + fp) if (tp + fp) > 0 else 0)
            recall.append(tp / total_gt)
        
        # Compute AP using 11-point interpolation
        ap = self._compute_ap_from_pr(precision, recall)
        return ap
    
    def _compute_ap_from_pr(self, precision, recall):
        """Compute AP from precision-recall curve"""
        if len(precision) == 0:
            return 0.0
        
        # Add sentinel values
        precision = np.array(precision + [0])
        recall = np.array(recall + [1])
        
        # Compute precision envelope
        for i in range(len(precision) - 2, -1, -1):
            precision[i] = max(precision[i], precision[i + 1])
        
        # Find points where recall changes
        indices = np.where(recall[1:] != recall[:-1])[0]
        
        # Sum (\Delta recall) * prec
        ap = np.sum((recall[indices + 1] - recall[indices]) * precision[indices + 1])
        return ap
    
    def compute_iou(self, box1, box2):
        """Compute IoU between two boxes"""
        # Convert to [x1, y1, x2, y2] if needed
        if len(box1) == 4:
            x1_1, y1_1, x2_1, y2_1 = box1
            x1_2, y1_2, x2_2, y2_2 = box2
        else:
            # Assume [cx, cy, w, h] format
            cx1, cy1, w1, h1 = box1
            cx2, cy2, w2, h2 = box2
            x1_1, y1_1 = cx1 - w1/2, cy1 - h1/2
            x2_1, y2_1 = cx1 + w1/2, cy1 + h1/2
            x1_2, y1_2 = cx2 - w2/2, cy2 - h2/2
            x2_2, y2_2 = cx2 + w2/2, cy2 + h2/2
        
        # Compute intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Compute union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0


class Evaluator:
    """Main evaluation class"""
    
    def __init__(self, model, class_names, device='cuda'):
        self.model = model.to(device)
        self.class_names = class_names
        self.device = device
        self.num_classes = len(class_names)
        
        # Evaluation metrics
        self.ap_calculator = AveragePrecision(iou_threshold=0.5)
    
    def evaluate(self, data_loader, confidence_threshold=0.5):
        """Evaluate model on dataset"""
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        
        print("Running evaluation...")
        
        with torch.no_grad():
            for batch_idx, (images, targets) in enumerate(data_loader):
                images = images.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                
                # Post-process predictions
                predictions = self.post_process_predictions(
                    outputs, confidence_threshold, images.shape[0]
                )
                
                # Move targets to device for processing
                device_targets = []
                for target in targets:
                    device_target = {}
                    for key in target:
                        if isinstance(target[key], torch.Tensor):
                            device_target[key] = target[key].to(self.device)
                        else:
                            device_target[key] = target[key]
                    device_targets.append(device_target)
                
                all_predictions.extend(predictions)
                all_targets.extend(device_targets)
                
                if batch_idx % 10 == 0:
                    print(f"Processed {batch_idx}/{len(data_loader)} batches")
        
        # Compute metrics
        print("Computing metrics...")
        metrics = self.compute_metrics(all_predictions, all_targets)
        
        return metrics
    
    def post_process_predictions(self, outputs, confidence_threshold, batch_size):
        """Post-process model outputs to get final predictions"""
        predictions = []
        
        class_logits = outputs['class_logits']  # [B, num_queries, num_classes+1]
        bbox_coords = outputs['bbox_coords']    # [B, num_queries, 4]
        
        # Apply softmax to get probabilities
        class_probs = F.softmax(class_logits, dim=-1)
        
        for i in range(batch_size):
            # Get predictions for this image
            probs = class_probs[i]  # [num_queries, num_classes+1]
            boxes = bbox_coords[i]  # [num_queries, 4]
            
            # Filter out background class (class 0 or last class)
            # Assuming background is the last class (index num_classes)
            foreground_probs = probs[:, :-1]  # [num_queries, num_classes]
            max_probs, max_classes = torch.max(foreground_probs, dim=-1)
            
            # Filter by confidence threshold
            valid_mask = max_probs > confidence_threshold
            
            if valid_mask.sum() > 0:
                valid_probs = max_probs[valid_mask]
                valid_classes = max_classes[valid_mask]
                valid_boxes = boxes[valid_mask]
                
                predictions.append({
                    'scores': valid_probs,
                    'labels': valid_classes,
                    'boxes': valid_boxes
                })
            else:
                predictions.append({
                    'scores': torch.tensor([]),
                    'labels': torch.tensor([]),
                    'boxes': torch.tensor([]).reshape(0, 4)
                })
        
        return predictions
    
    def compute_metrics(self, predictions, targets):
        """Compute evaluation metrics"""
        # Compute AP for each class
        aps = self.ap_calculator.compute_ap(predictions, targets, self.num_classes)
        
        # Compute mAP
        mean_ap = np.mean(list(aps.values()))
        
        # Create detailed metrics
        metrics = {
            'mAP': mean_ap,
            'AP_per_class': aps,
            'class_names': self.class_names
        }
        
        return metrics
    
    def print_metrics(self, metrics):
        """Print evaluation metrics"""
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        
        print(f"Mean Average Precision (mAP): {metrics['mAP']:.4f}")
        print("\nAP per class:")
        print("-" * 30)
        
        for class_id, ap in metrics['AP_per_class'].items():
            class_name = self.class_names[class_id]
            print(f"{class_name:15s}: {ap:.4f}")
        
        print("="*50)
    
    def visualize_predictions(self, image, predictions, targets=None, save_path=None):
        """Visualize predictions on an image"""
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        # Display image
        if isinstance(image, torch.Tensor):
            image = image.permute(1, 2, 0).cpu().numpy()
            # Denormalize if needed
            image = image * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            image = np.clip(image, 0, 1)
        
        ax.imshow(image)
        
        # Draw ground truth boxes
        if targets is not None:
            for box, label in zip(targets['boxes'], targets['labels']):
                x1, y1, x2, y2 = box
                w, h = x2 - x1, y2 - y1
                
                rect = patches.Rectangle(
                    (x1 * image.shape[1], y1 * image.shape[0]),
                    w * image.shape[1], h * image.shape[0],
                    linewidth=2, edgecolor='green', facecolor='none'
                )
                ax.add_patch(rect)
                
                ax.text(x1 * image.shape[1], y1 * image.shape[0] - 5,
                       f"GT: {self.class_names[label]}",
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="green", alpha=0.7),
                       fontsize=8, color='white')
        
        # Draw prediction boxes
        if predictions is not None and len(predictions['scores']) > 0:
            for score, box, label in zip(predictions['scores'], predictions['boxes'], predictions['labels']):
                x1, y1, x2, y2 = box
                w, h = x2 - x1, y2 - y1
                
                rect = patches.Rectangle(
                    (x1 * image.shape[1], y1 * image.shape[0]),
                    w * image.shape[1], h * image.shape[0],
                    linewidth=2, edgecolor='red', facecolor='none'
                )
                ax.add_patch(rect)
                
                ax.text(x1 * image.shape[1], y1 * image.shape[0] - 5,
                       f"Pred: {self.class_names[label]} ({score:.2f})",
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="red", alpha=0.7),
                       fontsize=8, color='white')
        
        ax.set_title("Object Detection Results")
        ax.axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
        
        plt.show()


def evaluate_model(model_path, data_loader, class_names, device='cuda'):
    """Evaluate a trained model"""
    from model import create_model
    
    # Load model
    print(f"Loading model from {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    model = create_model(num_classes=len(class_names))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create evaluator
    evaluator = Evaluator(model, class_names, device)
    
    # Run evaluation
    metrics = evaluator.evaluate(data_loader)
    
    # Print results
    evaluator.print_metrics(metrics)
    
    return metrics


if __name__ == "__main__":
    # Example evaluation
    from data_loader import create_data_loaders
    
    data_dir = "data"
    class_names = [
        'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat',
        'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person',
        'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]
    
    # Create test data loader
    _, test_loader, _ = create_data_loaders(data_dir, batch_size=4)
    
    # Evaluate model
    model_path = "checkpoints/best_model.pth"
    metrics = evaluate_model(model_path, test_loader, class_names)
