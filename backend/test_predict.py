import torch
from torchvision import transforms
from PIL import Image
from model import AgeGenderModel

def load_model(weights="age_gender_model.pth"):
    model = AgeGenderModel()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    return model

def predict(model, img_path):
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    img = Image.open(img_path).convert("RGB")
    img = transform(img).unsqueeze(0)
    with torch.no_grad():
        gender_logits, age_pred = model(img)
        gender = "female" if torch.argmax(gender_logits) == 1 else "male"
        age = int(age_pred.item())
    return {"gender": gender, "age": age}

if __name__ == "__main__":
    model = load_model()
    test_image = "IMG_7464.jpg" 
    result = predict(model, test_image)
    print("🤡⚃Результат⚅🤡:", result)