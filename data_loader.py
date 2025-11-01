"""
Data loading and preprocessing pipeline for Pascal VOC dataset
"""
import os
import xml.etree.ElementTree as ET
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms


class VOCDataset(Dataset):
    """Pascal VOC Dataset for Object Detection"""
    
    def __init__(self, data_dir, split='train', img_size=512, transform=None):
        """
        Args:
            data_dir: Path to VOC dataset directory
            split: 'train' or 'val' 
            img_size: Input image size
            transform: Optional transforms
        """
        self.data_dir = data_dir
        self.split = split
        self.img_size = img_size
        self.transform = transform
        
        # VOC class names (20 classes)
        self.class_names = [
            'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat',
            'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person',
            'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
        ]
        self.num_classes = len(self.class_names)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        
        # Load image IDs from split file
        self.image_ids = self._load_image_ids()
        
        # Default transforms
        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
    
    def _load_image_ids(self):
        """Load image IDs from split file"""
        split_file = os.path.join(self.data_dir, 'ImageSets', 'Main', f'{self.split}.txt')
        with open(split_file, 'r') as f:
            image_ids = [line.strip() for line in f.readlines()]
        return image_ids
    
    def _parse_annotation(self, image_id):
        """Parse XML annotation file"""
        annotation_path = os.path.join(self.data_dir, 'Annotations', f'{image_id}.xml')
        tree = ET.parse(annotation_path)
        root = tree.getroot()
        
        # Get image dimensions
        size = root.find('size')
        width = int(size.find('width').text)
        height = int(size.find('height').text)
        
        # Parse objects
        boxes = []
        labels = []
        
        for obj in root.findall('object'):
            # Skip difficult objects
            if int(obj.find('difficult').text) == 1:
                continue
                
            # Get class label
            class_name = obj.find('name').text
            if class_name not in self.class_to_idx:
                continue
            label = self.class_to_idx[class_name]
            
            # Get bounding box
            bbox = obj.find('bndbox')
            xmin = float(bbox.find('xmin').text) / width
            ymin = float(bbox.find('ymin').text) / height
            xmax = float(bbox.find('xmax').text) / width
            ymax = float(bbox.find('ymax').text) / height
            
            # Normalize coordinates to [0, 1]
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(label)
        
        return np.array(boxes), np.array(labels)
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        
        # Load image
        image_path = os.path.join(self.data_dir, 'JPEGImages', f'{image_id}.jpg')
        image = Image.open(image_path).convert('RGB')
        original_size = image.size  # (width, height)
        
        # Resize image
        image = image.resize((self.img_size, self.img_size), Image.LANCZOS)
        
        # Parse annotations
        boxes, labels = self._parse_annotation(image_id)
        
        # Convert to tensors
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
        
        # Create target tensor
        target = {
            'boxes': torch.FloatTensor(boxes) if len(boxes) > 0 else torch.zeros((0, 4)),
            'labels': torch.LongTensor(labels) if len(labels) > 0 else torch.zeros(0, dtype=torch.long),
            'image_id': torch.tensor(idx),
            'original_size': torch.tensor(original_size)
        }
        
        return image, target


def collate_fn(batch):
    """Custom collate function for batching"""
    images, targets = zip(*batch)
    images = torch.stack(images, 0)
    return images, list(targets)


def create_data_loaders(data_dir, batch_size=8, img_size=512, num_workers=4):
    """Create train and validation data loaders"""
    
    # Create datasets
    train_dataset = VOCDataset(
        os.path.join(data_dir, 'VOC2012_train_val', 'VOC2012_train_val'),
        split='train',
        img_size=img_size
    )
    
    val_dataset = VOCDataset(
        os.path.join(data_dir, 'VOC2012_train_val', 'VOC2012_train_val'),
        split='val',
        img_size=img_size
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    return train_loader, val_loader, train_dataset.num_classes


if __name__ == "__main__":
    # Test data loading
    data_dir = "data"
    train_loader, val_loader, num_classes = create_data_loaders(data_dir, batch_size=4)
    
    print(f"Number of classes: {num_classes}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Test one batch
    for images, targets in train_loader:
        print(f"Batch shape: {images.shape}")
        print(f"Number of targets: {len(targets)}")
        print(f"First target keys: {targets[0].keys()}")
        break
