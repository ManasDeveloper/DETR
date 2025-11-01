"""
Training pipeline with loss functions and optimization
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import os
import time
from model import create_model
from data_loader import create_data_loaders


class HungarianMatcher(nn.Module):
    """Hungarian algorithm for optimal assignment between predictions and targets"""
    
    def __init__(self, cost_class=1.0, cost_bbox=5.0, cost_giou=2.0):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
    
    @torch.no_grad()
    def forward(self, outputs, targets):
        """Perform optimal assignment"""
        batch_size, num_queries = outputs["class_logits"].shape[:2]
        
        # Flatten predictions
        out_prob = outputs["class_logits"].flatten(0, 1).softmax(-1)  # [batch_size * num_queries, num_classes]
        out_bbox = outputs["bbox_coords"].flatten(0, 1)  # [batch_size * num_queries, 4]
        
        # Concatenate target boxes and labels
        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_bbox = torch.cat([v["boxes"] for v in targets])
        
        # Compute classification cost
        alpha = 0.25
        gamma = 2.0
        neg_cost_class = (1 - alpha) * (out_prob ** gamma) * (-(1 - out_prob + 1e-8).log())
        pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
        cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]
        
        # Compute bbox L1 cost
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
        
        # Compute GIoU cost
        cost_giou = -self.generalized_box_iou(out_bbox, tgt_bbox)
        
        # Final cost matrix
        C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
        C = C.view(batch_size, num_queries, -1).cpu()
        
        # Hungarian algorithm
        indices = [self.linear_sum_assignment(c[i]) for i, c in enumerate(C.split(tgt_bbox.shape[0], -1))]
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]
    
    def linear_sum_assignment(self, cost_matrix):
        """Simplified Hungarian algorithm implementation"""
        from scipy.optimize import linear_sum_assignment
        return linear_sum_assignment(cost_matrix)
    
    def generalized_box_iou(self, boxes1, boxes2):
        """Compute Generalized IoU"""
        # Convert to [x1, y1, x2, y2] format
        boxes1 = self.box_cxcywh_to_xyxy(boxes1)
        boxes2 = self.box_cxcywh_to_xyxy(boxes2)
        
        # Compute intersection
        inter = self.box_iou(boxes1, boxes2)
        
        # Compute union
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        union = area1[:, None] + area2[None, :] - inter
        
        # Compute GIoU
        iou = inter / union
        giou = iou - (union - inter) / union
        return giou
    
    def box_iou(self, boxes1, boxes2):
        """Compute IoU between boxes"""
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        
        lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
        rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
        
        wh = (rb - lt).clamp(min=0)
        inter = wh[:, :, 0] * wh[:, :, 1]
        
        return inter / (area1[:, None] + area2 - inter)
    
    def box_cxcywh_to_xyxy(self, x):
        """Convert boxes from [cx, cy, w, h] to [x1, y1, x2, y2]"""
        x_c, y_c, w, h = x.unbind(-1)
        b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
        return torch.stack(b, dim=-1)


class SetCriterion(nn.Module):
    """Loss computation for object detection"""
    
    def __init__(self, num_classes, matcher, weight_dict, eos_coef=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        
        # Loss functions
        self.loss_labels = nn.CrossEntropyLoss(ignore_index=-1)
        self.loss_bbox = nn.L1Loss()
        self.loss_giou = nn.MSELoss()
    
    def forward(self, outputs, targets):
        """Compute losses"""
        # Get optimal assignment
        indices = self.matcher(outputs, targets)
        
        # Compute losses
        losses = {}
        loss_ce, loss_bbox, loss_giou = self.compute_losses(outputs, targets, indices)
        
        losses['loss_ce'] = loss_ce
        losses['loss_bbox'] = loss_bbox
        losses['loss_giou'] = loss_giou
        
        return losses
    
    def compute_losses(self, outputs, targets, indices):
        """Compute individual losses"""
        # Classification loss
        src_logits = outputs['class_logits']
        target_classes = torch.full(src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device)
        
        for i, (src_idx, tgt_idx) in enumerate(indices):
            if len(tgt_idx) > 0:
                target_classes[i, src_idx] = targets[i]['labels'][tgt_idx]
        
        loss_ce = self.loss_labels(src_logits.transpose(1, 2), target_classes)
        
        # Bbox regression loss
        src_boxes = outputs['bbox_coords']
        target_boxes = torch.zeros_like(src_boxes)
        
        for i, (src_idx, tgt_idx) in enumerate(indices):
            if len(tgt_idx) > 0:
                target_boxes[i, src_idx] = targets[i]['boxes'][tgt_idx]
        
        loss_bbox = self.loss_bbox(src_boxes, target_boxes)
        
        # GIoU loss (simplified)
        loss_giou = torch.tensor(0.0, device=src_logits.device)  # Simplified for now
        
        return loss_ce, loss_bbox, loss_giou


class Trainer:
    """Main training class"""
    
    def __init__(self, model, train_loader, val_loader, num_classes, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_classes = num_classes
        
        # Loss components
        matcher = HungarianMatcher()
        weight_dict = {'loss_ce': 1, 'loss_bbox': 5, 'loss_giou': 2}
        self.criterion = SetCriterion(num_classes, matcher, weight_dict)
        
        # Optimizer
        self.optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=30, gamma=0.1)
        
        # Tensorboard writer
        self.writer = SummaryWriter('runs/hybrid_cnn_transformer')
        
        # Training state
        self.epoch = 0
        self.best_val_loss = float('inf')
        
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = len(self.train_loader)
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.epoch}')
        
        for batch_idx, (images, targets) in enumerate(pbar):
            images = images.to(self.device)
            
            # Move targets to device
            for target in targets:
                for key in target:
                    if isinstance(target[key], torch.Tensor):
                        target[key] = target[key].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # Compute loss
            losses = self.criterion(outputs, targets)
            loss = sum(losses[k] * self.criterion.weight_dict[k] for k in losses.keys())
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.1)
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # Log to tensorboard
            if batch_idx % 10 == 0:
                self.writer.add_scalar('Train/Loss', loss.item(), self.epoch * num_batches + batch_idx)
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for images, targets in tqdm(self.val_loader, desc='Validation'):
                images = images.to(self.device)
                
                # Move targets to device
                for target in targets:
                    for key in target:
                        if isinstance(target[key], torch.Tensor):
                            target[key] = target[key].to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                
                # Compute loss
                losses = self.criterion(outputs, targets)
                loss = sum(losses[k] * self.criterion.weight_dict[k] for k in losses.keys())
                
                total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def train(self, num_epochs=100, save_dir='checkpoints'):
        """Main training loop"""
        os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(num_epochs):
            self.epoch = epoch
            
            # Training
            train_loss = self.train_epoch()
            
            # Validation
            val_loss = self.validate()
            
            # Learning rate scheduling
            self.scheduler.step()
            
            # Logging
            print(f'Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
            self.writer.add_scalar('Epoch/Train_Loss', train_loss, epoch)
            self.writer.add_scalar('Epoch/Val_Loss', val_loss, epoch)
            self.writer.add_scalar('Epoch/Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(save_dir, is_best=True)
                print(f'New best model saved with val loss: {val_loss:.4f}')
            
            # Save regular checkpoint
            if epoch % 10 == 0:
                self.save_checkpoint(save_dir, epoch=epoch)
    
    def save_checkpoint(self, save_dir, is_best=False, epoch=None):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss
        }
        
        if is_best:
            torch.save(checkpoint, os.path.join(save_dir, 'best_model.pth'))
        elif epoch is not None:
            torch.save(checkpoint, os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pth'))
        else:
            torch.save(checkpoint, os.path.join(save_dir, 'latest_checkpoint.pth'))
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f'Loaded checkpoint from epoch {self.epoch}')


def train_model(data_dir, num_epochs=100, batch_size=8, img_size=512):
    """Train the Hybrid CNN-Transformer model"""
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader, num_classes = create_data_loaders(
        data_dir, batch_size=batch_size, img_size=img_size
    )
    
    # Create model
    print("Creating model...")
    model = create_model(num_classes=num_classes, backbone='resnet50')
    
    # Create trainer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    trainer = Trainer(model, train_loader, val_loader, num_classes, device)
    
    # Start training
    print("Starting training...")
    trainer.train(num_epochs=num_epochs)


if __name__ == "__main__":
    # Train model
    data_dir = "data"
    train_model(data_dir, num_epochs=50, batch_size=4)
