import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from cnn import Net

aug = transforms.Compose([
    transforms.RandomAffine(12, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    transforms.ToTensor(),
])

full_train = datasets.MNIST("./data", train=True, download=True, transform=aug)
val_base = datasets.MNIST("./data", train=True, download=True, transform=transforms.ToTensor())
test_data = datasets.MNIST("./data", train=False, download=True, transform=transforms.ToTensor())

g = torch.Generator().manual_seed(42)
train_idx, val_idx = random_split(range(len(full_train)), [54000, 6000], generator=g)

train_set = torch.utils.data.Subset(full_train, train_idx.indices)
val_set = torch.utils.data.Subset(val_base, val_idx.indices)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader = DataLoader(val_set, batch_size=256, shuffle=False)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = Net().to(device)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(net.parameters(), lr=0.001)

best_val = 0.0
for epoch in range(10):
    net.train()
    total_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(net(x), y)
        loss.backward()
        opt.step()
        total_loss += loss.item()

    net.eval()
    correct = 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            correct += (net(x).argmax(1) == y).sum().item()

    val_acc = 100 * correct / len(val_set)
    print(f"epoch {epoch + 1}/10  loss={total_loss / len(train_loader):.4f}  val={val_acc:.2f}%")
    if val_acc > best_val:
        best_val = val_acc
        torch.save(net.state_dict(), "weights.pt")

net.load_state_dict(torch.load("weights.pt", map_location=device, weights_only=True))
net.eval()
correct = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        correct += (net(x).argmax(1) == y).sum().item()

print(f"test accuracy: {100 * correct / len(test_data):.2f}%")
