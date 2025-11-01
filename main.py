"""
Main script for Hybrid CNN-Transformer Object Detection
"""
import argparse
import torch
import os
import sys
from training import train_model
from evaluation import evaluate_model
from inference import ObjectDetector
from data_loader import create_data_loaders


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Hybrid CNN-Transformer Object Detection')
    
    # General arguments
    parser.add_argument('--mode', choices=['train', 'eval', 'inference'], required=True,
                       help='Mode: train, eval, or inference')
    parser.add_argument('--data_dir', default='data', 
                       help='Path to VOC dataset directory')
    parser.add_argument('--device', default='cuda', 
                       help='Device to use (cuda/cpu)')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for training')
    parser.add_argument('--img_size', type=int, default=512,
                       help='Input image size')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--backbone', default='resnet50',
                       help='CNN backbone (resnet50/resnet34)')
    parser.add_argument('--num_queries', type=int, default=100,
                       help='Number of object queries')
    
    # Model arguments
    parser.add_argument('--d_model', type=int, default=256,
                       help='Transformer model dimension')
    parser.add_argument('--nhead', type=int, default=8,
                       help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=6,
                       help='Number of transformer layers')
    
    # Evaluation arguments
    parser.add_argument('--model_path', default='checkpoints/best_model.pth',
                       help='Path to trained model for evaluation')
    parser.add_argument('--confidence_threshold', type=float, default=0.5,
                       help='Confidence threshold for evaluation')
    
    # Inference arguments
    parser.add_argument('--image_path', help='Path to image for inference')
    parser.add_argument('--save_path', help='Path to save inference results')
    parser.add_argument('--show', action='store_true',
                       help='Show inference results')
    
    return parser.parse_args()


def train(args):
    """Training mode"""
    print("="*60)
    print("TRAINING MODE")
    print("="*60)
    
    # Check if data directory exists
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory '{args.data_dir}' not found!")
        print("Please make sure your Pascal VOC dataset is in the correct location.")
        return
    
    # Check device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if device.type == 'cpu':
        print("Warning: CUDA not available, using CPU. Training will be slow.")
        args.batch_size = min(args.batch_size, 2)  # Reduce batch size for CPU
    
    # Print training configuration
    print("\nTraining Configuration:")
    print(f"  Data directory: {args.data_dir}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Image size: {args.img_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Backbone: {args.backbone}")
    print(f"  Model dimension: {args.d_model}")
    print(f"  Attention heads: {args.nhead}")
    print(f"  Transformer layers: {args.num_layers}")
    print(f"  Object queries: {args.num_queries}")
    
    # Start training
    try:
        train_model(
            data_dir=args.data_dir,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            img_size=args.img_size
        )
        print("\nTraining completed successfully!")
        
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()


def evaluate(args):
    """Evaluation mode"""
    print("="*60)
    print("EVALUATION MODE")
    print("="*60)
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        print(f"Error: Model file '{args.model_path}' not found!")
        print("Please train a model first or provide the correct model path.")
        return
    
    # Check if data directory exists
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory '{args.data_dir}' not found!")
        return
    
    # Check device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create data loader for evaluation
    print("Creating evaluation data loader...")
    _, val_loader, num_classes = create_data_loaders(
        args.data_dir, 
        batch_size=4,  # Smaller batch size for evaluation
        img_size=args.img_size
    )
    
    # VOC class names
    class_names = [
        'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat',
        'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person',
        'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]
    
    # Run evaluation
    try:
        metrics = evaluate_model(
            model_path=args.model_path,
            data_loader=val_loader,
            class_names=class_names,
            device=device
        )
        
        print("\nEvaluation completed successfully!")
        
    except Exception as e:
        print(f"\nEvaluation failed with error: {e}")
        import traceback
        traceback.print_exc()


def inference(args):
    """Inference mode"""
    print("="*60)
    print("INFERENCE MODE")
    print("="*60)
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        print(f"Error: Model file '{args.model_path}' not found!")
        print("Please train a model first or provide the correct model path.")
        return
    
    # Check if image exists
    if not os.path.exists(args.image_path):
        print(f"Error: Image file '{args.image_path}' not found!")
        return
    
    # Check device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # VOC class names
    class_names = [
        'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat',
        'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person',
        'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]
    
    # Create detector
    try:
        detector = ObjectDetector(
            model_path=args.model_path,
            class_names=class_names,
            device=device,
            img_size=args.img_size
        )
        
        # Run inference
        detector.detect_and_visualize(
            image_path=args.image_path,
            confidence_threshold=args.confidence_threshold,
            save_path=args.save_path,
            show=args.show
        )
        
        print("\nInference completed successfully!")
        
    except Exception as e:
        print(f"\nInference failed with error: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Main function"""
    args = parse_args()
    
    # Create checkpoints directory
    os.makedirs('checkpoints', exist_ok=True)
    
    # Run appropriate mode
    if args.mode == 'train':
        train(args)
    elif args.mode == 'eval':
        evaluate(args)
    elif args.mode == 'inference':
        inference(args)


def demo():
    """Demo function for quick testing"""
    print("="*60)
    print("HYBRID CNN-TRANSFORMER OBJECT DETECTION DEMO")
    print("="*60)
    
    # Check if we have a trained model
    model_path = "checkpoints/best_model.pth"
    if not os.path.exists(model_path):
        print("No trained model found. Please train a model first.")
        print("\nTo train a model, run:")
        print("python main.py --mode train --epochs 50 --batch_size 4")
        return
    
    # Demo inference
    class_names = [
        'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat',
        'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person',
        'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]
    
    # Create detector
    detector = ObjectDetector(model_path, class_names)
    
    # Test with a sample image (you can replace this path)
    sample_image = "sample_image.jpg"
    
    if os.path.exists(sample_image):
        print(f"Running inference on {sample_image}")
        detector.detect_and_visualize(
            image_path=sample_image,
            confidence_threshold=0.5,
            save_path="demo_result.jpg",
            show=True
        )
    else:
        print(f"Sample image {sample_image} not found.")
        print("Please provide an image path for inference:")
        print("python main.py --mode inference --model_path checkpoints/best_model.pth --image_path your_image.jpg")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        # No arguments provided, run demo
        demo()
    else:
        # Run with command line arguments
        main()
