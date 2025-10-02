import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights

class AgeGenderModel(nn.Module):
    def __init__(self):
        super(AgeGenderModel, self).__init__()
       
        base = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        base.fc = nn.Identity() 
        self.base = base
        self.fc_gender = nn.Linear(512, 2)  
        self.fc_age = nn.Linear(512, 1)    

    def forward(self, x):
        features = self.base(x)
        gender_logits = self.fc_gender(features)
        age = self.fc_age(features)
        return gender_logits, age