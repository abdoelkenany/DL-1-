import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
import copy

class AdvancedFineTuning:
    """
    Advanced fine-tuning strategies for pretrained CNN models
    """
    
    @staticmethod
    def progressive_unfreezing(model, train_loader, val_loader, num_epochs_per_stage=5):
        """
        Progressively unfreeze layers during training
        """
        
        layers = list(model.children())
        num_layers = len(layers)
        
        
        for param in model.parameters():
            param.requires_grad = False
        
        
        for param in layers[-1].parameters():
            param.requires_grad = True
        
        stages = [
            (1.0, "Only classifier"),      
            (0.7, "Last 30%"),             
            (0.4, "Last 60%"),              
            (0.0, "Full network")           
        ]
        
        history = []
        
        for freeze_percentage, stage_name in stages:
            print(f"\n--- Stage: {stage_name} ---")
            
            if freeze_percentage < 1.0:
                
                freeze_until = int(num_layers * freeze_percentage)
                for i, layer in enumerate(layers[freeze_until:]):
                    for param in layer.parameters():
                        param.requires_grad = True
            
           
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001)
            
            for epoch in range(num_epochs_per_stage):
                
                pass
    
    @staticmethod
    def discriminative_learning_rates(model, base_lr=0.001, decay_factor=0.95):
        """
        Apply different learning rates to different layers
        """
        
        parameters = []
        layers = list(model.children())
        
        for i, layer in enumerate(reversed(layers)):
            lr = base_lr * (decay_factor ** i)
            parameters.append({
                'params': layer.parameters(),
                'lr': lr
            })
        
        return optim.Adam(parameters)
    
    @staticmethod
    def gradual_unfreezing_with_warmup(model, train_loader, val_loader, 
                                      warmup_epochs=5, total_epochs=20):
        """
        Gradually unfreeze layers with learning rate warmup
        """
        layers = list(model.children())
        num_layers = len(layers)
        
        
        for param in model.parameters():
            param.requires_grad = False
        
        for param in layers[-1].parameters():
            param.requires_grad = True
        
        
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.00001)
        
        
        for epoch in range(warmup_epochs):
            lr = 0.00001 * (epoch + 1)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
            
            
            pass
        
      
        layers_to_unfreeze_per_epoch = (num_layers - 1) // (total_epochs - warmup_epochs)
        
        for epoch in range(warmup_epochs, total_epochs):
            
            if (epoch - warmup_epochs) * layers_to_unfreeze_per_epoch < num_layers - 1:
                layer_idx = num_layers - 1 - (epoch - warmup_epochs) * layers_to_unfreeze_per_epoch
                for param in layers[max(0, layer_idx)].parameters():
                    param.requires_grad = True
            
            
            pass

class EnsembleFineTuning:
    """
    Ensemble of fine-tuned models
    """
    def __init__(self, model_names, num_classes):
        self.models = []
        self.model_names = model_names
        
        for model_name in model_names:
            model = ModifiedCNNModel(model_name, num_classes).model
            self.models.append(model)
    
    def train_models(self, train_loader, val_loader, num_epochs):
        """Train each model independently"""
        for i, model in enumerate(self.models):
            print(f"\nTraining {self.model_names[i]}...")
            
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=0.0001)
            
            trainer = Trainer(model, train_loader, val_loader, criterion, optimizer)
            trainer.train(num_epochs)
            
           
            torch.save(model.state_dict(), f"{self.model_names[i]}_finetuned.pth")
    
    def ensemble_predict(self, x):
        """Make predictions using ensemble averaging"""
        predictions = []
        
        with torch.no_grad():
            for model in self.models:
                model.eval()
                outputs = model(x)
                probabilities = torch.softmax(outputs, dim=1)
                predictions.append(probabilities)
        
        
        ensemble_pred = torch.stack(predictions).mean(dim=0)
        return ensemble_pred

def create_custom_head(model, num_classes, head_type='mlp'):
    """
    Create custom classification head based on requirements
    """
    if head_type == 'mlp':
       
        if hasattr(model, 'fc'):  
            num_features = model.fc.in_features
            model.fc = nn.Sequential(
                nn.BatchNorm1d(num_features),
                nn.Dropout(0.5),
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Dropout(0.3),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, num_classes)
            )
        elif hasattr(model, 'classifier'):  
            if isinstance(model.classifier, nn.Linear):
                num_features = model.classifier.in_features
                model.classifier = nn.Sequential(
                    nn.BatchNorm1d(num_features),
                    nn.Dropout(0.5),
                    nn.Linear(num_features, 512),
                    nn.ReLU(),
                    nn.BatchNorm1d(512),
                    nn.Dropout(0.3),
                    nn.Linear(512, num_classes)
                )
    
    elif head_type == 'attention':
        
        if hasattr(model, 'fc'):
            num_features = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Linear(num_features, num_features),
                nn.Tanh(),
                nn.Linear(num_features, 1),
                nn.Softmax(dim=1),
                nn.Linear(num_features, num_classes)
            )
    
    return model


if __name__ == "__main__":
    
    models_to_try = ['resnet50', 'densenet121', 'efficientnet_b0']
    
    for model_name in models_to_try:
        print(f"\nConfiguring {model_name}...")
        model_handler = ModifiedCNNModel(model_name, num_classes=3)
        
        
        if model_name == 'resnet50':
            
            model_handler.freeze_layers(freeze_percentage=0.7)
        elif model_name == 'densenet121':
            
            pass
        elif model_name == 'efficientnet_b0':
            
            model_handler.model = create_custom_head(
                model_handler.model, 
                num_classes=3, 
                head_type='mlp'
            )
        
        total_params, trainable_params = model_handler.count_parameters()
        print(f"Total params: {total_params:,}")
        print(f"Trainable params: {trainable_params:,}")
    
    
    print("\nCreating ensemble of models...")
    ensemble = EnsembleFineTuning(
        model_names=['resnet50', 'densenet121', 'efficientnet_b0'],
        num_classes=3
    )