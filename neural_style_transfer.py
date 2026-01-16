"""
Neural Style Transfer using PyTorch
Applies artistic styles from one image to the content of another.
Based on "A Neural Algorithm of Artistic Style" by Gatys et al.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import matplotlib.pyplot as plt
import copy
import os
import urllib.request

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Image size (smaller for CPU, larger for GPU)
IMG_SIZE = 512 if torch.cuda.is_available() else 256


def load_image(image_path, max_size=IMG_SIZE):
    """Load and preprocess an image."""
    image = Image.open(image_path).convert('RGB')
    
    # Resize while maintaining aspect ratio
    size = max_size
    if max(image.size) > max_size:
        ratio = max_size / max(image.size)
        size = tuple([int(x * ratio) for x in image.size])
    
    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    image = transform(image).unsqueeze(0)
    return image.to(device)


def tensor_to_image(tensor):
    """Convert tensor back to PIL Image."""
    image = tensor.cpu().clone().detach().squeeze(0)
    image = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )(image)
    image = image.clamp(0, 1)
    image = transforms.ToPILImage()(image)
    return image


class ContentLoss(nn.Module):
    """Computes content loss between target and input feature maps."""
    
    def __init__(self, target):
        super(ContentLoss, self).__init__()
        self.target = target.detach()
        self.loss = 0
    
    def forward(self, x):
        self.loss = nn.functional.mse_loss(x, self.target)
        return x


def gram_matrix(tensor):
    """Compute Gram matrix for style representation."""
    batch, channels, height, width = tensor.size()
    features = tensor.view(batch * channels, height * width)
    gram = torch.mm(features, features.t())
    return gram.div(batch * channels * height * width)


class StyleLoss(nn.Module):
    """Computes style loss using Gram matrices."""
    
    def __init__(self, target_feature):
        super(StyleLoss, self).__init__()
        self.target = gram_matrix(target_feature).detach()
        self.loss = 0
    
    def forward(self, x):
        gram = gram_matrix(x)
        self.loss = nn.functional.mse_loss(gram, self.target)
        return x


class Normalization(nn.Module):
    """Normalize input image for VGG."""
    
    def __init__(self):
        super(Normalization, self).__init__()
        mean = torch.tensor([0.485, 0.456, 0.406]).to(device).view(-1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).to(device).view(-1, 1, 1)
        self.mean = mean
        self.std = std
    
    def forward(self, img):
        return (img - self.mean) / self.std


def get_style_model_and_losses(cnn, content_img, style_img,
                                content_layers=['conv_4'],
                                style_layers=['conv_1', 'conv_2', 'conv_3', 'conv_4', 'conv_5']):
    """
    Build the style transfer model with content and style loss layers.
    """
    cnn = copy.deepcopy(cnn)
    
    content_losses = []
    style_losses = []
    
    model = nn.Sequential()
    
    i = 0  # conv layer counter
    for layer in cnn.children():
        if isinstance(layer, nn.Conv2d):
            i += 1
            name = f'conv_{i}'
        elif isinstance(layer, nn.ReLU):
            name = f'relu_{i}'
            layer = nn.ReLU(inplace=False)
        elif isinstance(layer, nn.MaxPool2d):
            name = f'pool_{i}'
        elif isinstance(layer, nn.BatchNorm2d):
            name = f'bn_{i}'
        else:
            continue
        
        model.add_module(name, layer)
        
        if name in content_layers:
            target = model(content_img).detach()
            content_loss = ContentLoss(target)
            model.add_module(f'content_loss_{i}', content_loss)
            content_losses.append(content_loss)
        
        if name in style_layers:
            target_feature = model(style_img).detach()
            style_loss = StyleLoss(target_feature)
            model.add_module(f'style_loss_{i}', style_loss)
            style_losses.append(style_loss)
    
    # Trim layers after the last content/style loss
    for i in range(len(model) - 1, -1, -1):
        if isinstance(model[i], (ContentLoss, StyleLoss)):
            break
    model = model[:i + 1]
    
    return model, style_losses, content_losses


def run_style_transfer(content_img, style_img, num_steps=300,
                       style_weight=1e6, content_weight=1):
    """
    Run the style transfer optimization.
    
    Args:
        content_img: Content image tensor
        style_img: Style image tensor
        num_steps: Number of optimization steps
        style_weight: Weight for style loss
        content_weight: Weight for content loss
    
    Returns:
        Styled image tensor
    """
    print("Loading VGG19 model...")
    cnn = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()
    
    print("Building style transfer model...")
    model, style_losses, content_losses = get_style_model_and_losses(
        cnn, content_img, style_img
    )
    
    # Initialize output image (clone of content image)
    input_img = content_img.clone().requires_grad_(True)
    
    # Use LBFGS optimizer (works well for style transfer)
    optimizer = optim.LBFGS([input_img])
    
    print(f"Optimizing for {num_steps} steps...")
    run = [0]
    
    while run[0] <= num_steps:
        def closure():
            input_img.data.clamp_(0, 1)
            
            optimizer.zero_grad()
            model(input_img)
            
            style_score = sum(sl.loss for sl in style_losses) * style_weight
            content_score = sum(cl.loss for cl in content_losses) * content_weight
            
            loss = style_score + content_score
            loss.backward()
            
            run[0] += 1
            if run[0] % 50 == 0:
                print(f"Step {run[0]}: Style Loss: {style_score.item():.4f}, "
                      f"Content Loss: {content_score.item():.4f}")
            
            return loss
        
        optimizer.step(closure)
    
    input_img.data.clamp_(0, 1)
    return input_img


def download_sample_images():
    """Download sample content and style images for demonstration."""
    os.makedirs("images", exist_ok=True)
    
    # Sample images (public domain / CC0)
    samples = {
        "content_city.jpg": "https://raw.githubusercontent.com/jcjohnson/neural-style/master/examples/inputs/tubingen.jpg",
        "style_starry_night.jpg": "https://raw.githubusercontent.com/jcjohnson/neural-style/master/examples/inputs/starry_night.jpg",
        "style_wave.jpg": "https://raw.githubusercontent.com/jcjohnson/neural-style/master/examples/inputs/kanagawa.jpg",
    }
    
    for filename, url in samples.items():
        filepath = os.path.join("images", filename)
        if not os.path.exists(filepath):
            print(f"Downloading {filename}...")
            try:
                # Add User-Agent header
                req = urllib.request.Request(
                    url, 
                    data=None, 
                    headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
                )
                with urllib.request.urlopen(req) as response, open(filepath, 'wb') as out_file:
                    out_file.write(response.read())
                print(f"  Saved to {filepath}")
            except Exception as e:
                print(f"  Failed to download {filename}: {e}")
                print("  Please provide your own images in the 'images' folder")
    
    return "images"


def style_transfer(content_path, style_path, output_path="output.jpg",
                   num_steps=300, style_weight=1e6, content_weight=1):
    """
    Main function to perform neural style transfer.
    
    Args:
        content_path: Path to content image
        style_path: Path to style image
        output_path: Path to save output image
        num_steps: Number of optimization steps
        style_weight: Weight for style loss
        content_weight: Weight for content loss
    
    Returns:
        PIL Image of the styled result
    """
    print(f"\n{'='*50}")
    print("Neural Style Transfer")
    print(f"{'='*50}")
    print(f"Content: {content_path}")
    print(f"Style: {style_path}")
    print(f"Output: {output_path}")
    print(f"{'='*50}\n")
    
    # Load images
    content_img = load_image(content_path)
    style_img = load_image(style_path)
    
    # Resize style image to match content
    style_img = nn.functional.interpolate(
        style_img, size=content_img.shape[-2:], mode='bilinear', align_corners=False
    )
    
    # Run style transfer
    output = run_style_transfer(
        content_img, style_img,
        num_steps=num_steps,
        style_weight=style_weight,
        content_weight=content_weight
    )
    
    # Convert to image and save
    result = tensor_to_image(output)
    result.save(output_path)
    print(f"\nSaved styled image to: {output_path}")
    
    return result





# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":
    # Download sample images
    print("Setting up sample images...")
    img_dir = download_sample_images()
    
    content_path = os.path.join(img_dir, "content_city.jpg")
    style_starry = os.path.join(img_dir, "style_starry_night.jpg")
    style_wave = os.path.join(img_dir, "style_wave.jpg")
    
    # Check if images exist
    if not os.path.exists(content_path):
        print("\nPlease add your own images:")
        print("  - images/content_city.jpg (your photo)")
        print("  - images/style_starry_night.jpg (artistic style)")
        exit(1)
    
    # Example 1: Starry Night style
    print("\n" + "="*60)
    print("Example 1: Applying Van Gogh's Starry Night style")
    print("="*60)
    
    if os.path.exists(style_starry):
        result1 = style_transfer(
            content_path=content_path,
            style_path=style_starry,
            output_path="output_starry.jpg",
            num_steps=300,
            style_weight=1e6,
            content_weight=1
        )
    
    # Example 2: The Great Wave style
    print("\n" + "="*60)
    print("Example 2: Applying Hokusai's Great Wave style")
    print("="*60)
    
    if os.path.exists(style_wave):
        result2 = style_transfer(
            content_path=content_path,
            style_path=style_wave,
            output_path="output_wave.jpg",
            num_steps=300,
            style_weight=1e6,
            content_weight=1
        )
    
    print("\n" + "="*60)
    print("Style transfer complete!")
    print("="*60)
    print("\nTo use with your own images:")
    print("  from neural_style_transfer import style_transfer")
    print("  result = style_transfer('my_photo.jpg', 'art_style.jpg', 'output.jpg')")
