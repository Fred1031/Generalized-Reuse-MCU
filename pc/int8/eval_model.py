import torch
import torchvision
import torchvision.transforms as transforms

# Load test data
def load_test_data(batch_size=100):
    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    testset = torchvision.datasets.CIFAR10(root="../../data", train=False,
                                            download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, pin_memory=True,
                                            shuffle=False, num_workers=0)
    return testset, testloader

# Load the saved (pickled) model
model = torch.load('cifar.pt')
model.eval()

import torch.quantization as quantization

# Default quantization config (static quantization)
model.qconfig = quantization.get_default_qconfig('fbgemm')

# Insert quantization observers
quantization.prepare(model, inplace=True)

testset, testloader = load_test_data(100)

# Calibrate the model
# calib_loader holds the calibration data (first 100 test images)
from torch.utils.data import Subset

calib_data = Subset(testloader.dataset, list(range(100)))
calib_loader = torch.utils.data.DataLoader(calib_data, batch_size=32, shuffle=False)

for inputs, _ in calib_loader:
    model(inputs)

# Convert to a quantized model
quantization.convert(model, inplace=True)


# Inference with the quantized model
correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in testloader:
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'Accuracy of quantized model: {100 * correct / total:.2f}%')
