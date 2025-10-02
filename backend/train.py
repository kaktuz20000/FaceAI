import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from model import AgeGenderModel

class UTKFaceDataset(Dataset):
    def __init__(self, root, transform=None, limit=None):
        self.root = root
        self.files = [f for f in os.listdir(root) if f.endswith(".jpg")]
        if limit: 
            self.files = self.files[:limit]
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        try:
            age, gender, *_ = fname.split("_")
            img = Image.open(os.path.join(self.root, fname)).convert("RGB")
            if self.transform:
                img = self.transform(img)
            gender = int(gender)
            age = torch.tensor(float(age), dtype=torch.float32) 
            return img, gender, age
        except Exception as e:
            print(f"Ошибка с файлом {fname}: {e}")
            return None

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])


dataset = UTKFaceDataset("UTKFace", transform)  
dataset = [d for d in dataset if d is not None]            
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = AgeGenderModel().to(device)

criterion_gender = nn.CrossEntropyLoss()
criterion_age = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

EPOCHS = 10
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for batch in dataloader:
        imgs, genders, ages = batch

        imgs = imgs.to(device)
        genders = genders.to(device).long()   
        ages = ages.to(device)              

        optimizer.zero_grad()
        gender_logits, age_pred = model(imgs)

        loss_g = criterion_gender(gender_logits, genders)
        loss_a = criterion_age(age_pred.squeeze(), ages)
        loss = loss_g + loss_a * 1

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(dataloader):.4f}")

torch.save(model.state_dict(), "age_gender_model.pth")
print("👨‍💻Модель обучена и сохранена в age_gender_model.pth👨‍💻")