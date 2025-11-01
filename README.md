# Hybrid CNN-Transformer for Object Detection

A PyTorch implementation of a Hybrid CNN-Transformer architecture for object detection on the Pascal VOC dataset. This project combines the powerful feature extraction capabilities of CNNs with the global context modeling of Transformers for improved object detection performance.

## Architecture Overview

The Hybrid CNN-Transformer consists of three main components:

1. **CNN Backbone**: ResNet-based feature extractor (ResNet-50 or ResNet-34)
2. **Transformer Encoder**: Multi-head self-attention for global context modeling
3. **Detection Head**: Query-based detection with cross-attention mechanism

### Key Features

- **CNN Backbone**: Extracts hierarchical features from input images
- **Feature Projection**: Projects CNN features to transformer dimension
- **Positional Encoding**: Adds spatial information to transformer inputs
- **Multi-Head Attention**: Captures long-range dependencies
- **Object Queries**: Learnable embeddings for object detection
- **Hungarian Matching**: Optimal assignment between predictions and targets

## Project Structure

```
├── data_loader.py      # Pascal VOC dataset loading and preprocessing
├── model.py           # Hybrid CNN-Transformer architecture
├── training.py        # Training pipeline with loss functions
├── evaluation.py      # Evaluation metrics and testing
├── inference.py       # Inference script for new images
├── main.py           # Main script for training/evaluation/inference
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd Detection\ transformer
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare dataset**:
   - Download Pascal VOC 2012 dataset
   - Place it in the `data/` directory
   - The structure should be:
     ```
     data/
     ├── VOC2012_train_val/
     │   └── VOC2012_train_val/
     │       ├── Annotations/
     │       ├── ImageSets/
     │       └── JPEGImages/
     └── VOC2012_test/
         └── VOC2012_test/
             ├── Annotations/
             ├── ImageSets/
             └── JPEGImages/
     ```

## Usage

### Training

Train the model with default parameters:
```bash
python main.py --mode train --epochs 50 --batch_size 4
```

Custom training configuration:
```bash
python main.py --mode train \
    --epochs 100 \
    --batch_size 8 \
    --img_size 512 \
    --backbone resnet50 \
    --d_model 256 \
    --nhead 8 \
    --num_layers 6
```

### Evaluation

Evaluate a trained model:
```bash
python main.py --mode eval \
    --model_path checkpoints/best_model.pth \
    --confidence_threshold 0.5
```

### Inference

Run inference on a single image:
```bash
python main.py --mode inference \
    --model_path checkpoints/best_model.pth \
    --image_path path/to/your/image.jpg \
    --save_path result.jpg \
    --show
```

### Quick Demo

Run the demo (if you have a trained model):
```bash
python main.py
```

## Model Architecture Details

### CNN Backbone
- **ResNet-50/34**: Pretrained on ImageNet
- **Feature Extraction**: Removes final classification layers
- **Output**: High-resolution feature maps

### Transformer Encoder
- **Input**: Flattened CNN features with positional encoding
- **Architecture**: Multi-head self-attention layers
- **Purpose**: Capture global context and object relationships

### Detection Head
- **Object Queries**: Learnable embeddings (default: 100 queries)
- **Cross-Attention**: Queries attend to transformer features
- **Outputs**: 
  - Classification logits (20 classes + background)
  - Bounding box coordinates (normalized)

### Loss Function
- **Hungarian Matching**: Optimal assignment between predictions and targets
- **Classification Loss**: Cross-entropy with focal loss
- **Bounding Box Loss**: L1 loss
- **GIoU Loss**: Generalized Intersection over Union

## Training Configuration

### Default Parameters
- **Batch Size**: 8
- **Image Size**: 512x512
- **Learning Rate**: 1e-4
- **Optimizer**: AdamW with weight decay
- **Scheduler**: StepLR (step_size=30, gamma=0.1)
- **Gradient Clipping**: max_norm=0.1

### Data Augmentation
- **Resize**: 512x512
- **Normalization**: ImageNet statistics
- **Additional**: Can be extended with more augmentations

## Evaluation Metrics

- **mAP**: Mean Average Precision at IoU=0.5
- **AP per class**: Average Precision for each of the 20 VOC classes
- **Confidence Thresholding**: Filter predictions by confidence
- **Non-Maximum Suppression**: Remove duplicate detections

## Pascal VOC Classes

The model detects 20 object classes:
1. aeroplane
2. bicycle
3. bird
4. boat
5. bottle
6. bus
7. car
8. cat
9. chair
10. cow
11. diningtable
12. dog
13. horse
14. motorbike
15. person
16. pottedplant
17. sheep
18. sofa
19. train
20. tvmonitor

## Performance Tips

### For Training
- **GPU Memory**: Reduce batch size if you encounter OOM errors
- **CPU Training**: Use smaller batch size (1-2) for CPU training
- **Mixed Precision**: Can be added for faster training
- **Data Loading**: Increase num_workers for faster data loading

### For Inference
- **Batch Processing**: The inference script supports batch processing
- **Confidence Threshold**: Adjust based on your precision/recall requirements
- **NMS Threshold**: Tune for optimal duplicate removal

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   - Reduce batch size
   - Reduce image size
   - Use gradient accumulation

2. **Data Loading Errors**:
   - Check dataset path
   - Verify annotation format
   - Ensure sufficient disk space

3. **Training Slow**:
   - Use GPU if available
   - Increase num_workers
   - Use mixed precision training

### Performance Monitoring

- **TensorBoard**: Logs are saved in `runs/` directory
- **Checkpoints**: Saved in `checkpoints/` directory
- **Best Model**: Automatically saved based on validation loss

## Customization

### Adding New Backbones
Modify `CNNBackbone` class in `model.py` to support additional architectures.

### Modifying Architecture
- **Transformer Layers**: Adjust `num_layers` parameter
- **Attention Heads**: Modify `nhead` parameter
- **Model Dimension**: Change `d_model` parameter
- **Object Queries**: Adjust `num_queries` parameter

### Custom Loss Functions
Extend `SetCriterion` class in `training.py` for custom loss implementations.

## Future Improvements

- [ ] Add more data augmentations
- [ ] Implement multi-scale training
- [ ] Add support for other datasets (COCO, etc.)
- [ ] Implement advanced loss functions (Focal Loss, etc.)
- [ ] Add model distillation capabilities
- [ ] Implement real-time inference optimization

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{hybrid-cnn-transformer-detection,
  title={Hybrid CNN-Transformer for Object Detection},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo/hybrid-cnn-transformer-detection}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Pascal VOC dataset creators
- PyTorch team for the excellent framework
- DETR paper for transformer-based detection inspiration
- ResNet authors for the backbone architecture
