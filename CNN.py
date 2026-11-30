## Lab 6, pt 3. Convolutional Neural Networks
### Due Dec 8, 11:59pm
### To turn in: A PDF with the answers to each of the questions.

import time
import torch
import torch.nn as nn

import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")
print("PyTorch", torch.__version__, "| running on:", device)

##part 1.  load the MNIST data

## Turn each image into a tensor with values in [0,1], rather than [0,255]
## Then normalize everything (zero mean, 1 std) - this helps with training.
## Note that neural nets are fussy about input.

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),   # Fashion-MNIST mean and std
])

## get the MNIST fashion data, split it into training, test and validation.

full_train = datasets.FashionMNIST("data", train=True,  download=True, transform=transform)
test_set   = datasets.FashionMNIST("data", train=False, download=True, transform=transform)
train_set, val_set = random_split(full_train, [55_000, 5_000],
                                  generator=torch.Generator().manual_seed(0))
CLASSES = full_train.classes

## Question 1. Why do we need separate data sets for test and validation? Can't we just use the
## same data for both?

## The data loader makes random minibatches.

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_set,   batch_size=256)
test_loader  = DataLoader(test_set,  batch_size=256)

print(f"train {len(train_set):,} | val {len(val_set):,} | test {len(test_set):,}")
print("classes:", CLASSES)

## look at the processed images

images, labels = next(iter(train_loader))
print("batch of images:", tuple(images.shape), "| batch of labels:", tuple(labels.shape))

fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
for ax, img, lab in zip(axes.flat, images, labels):
    ax.imshow(img.squeeze(), cmap="gray")
    ax.set_title(CLASSES[lab], fontsize=9)
    ax.axis("off")
plt.tight_layout(); plt.show()

## The image batch has shape [64,1,28,28], meaning that there are 64 images per batch, each
## image has one channel, since it's grayscale, and they are 28x28.

## Question 2. What if we were using the CIFAR-10 data from part 2? What would the shape be?

## part 2. Classifying with a multilayer perceptron.
## Let's compare the performance of a classic two-layer dense network (AKA multilayer perceptron)
## to a convolutional network.

## Here's a basic MLP with one hidden layer and 10 output nodes, one for each class

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )
    ## Forward just runs the input through the network.

    def forward(self, x):
        return self.net(x)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"MLP parameters: {count_params(MLP()):,}")

## Here's a CNN to compare with:

class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        ## call the superclass' constructor
        super().__init__()
        ## This is where the network does the feature extraction via CNN.
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),    # 16 x 28 x 28
            nn.ReLU(),
            nn.MaxPool2d(2),                               # 16 x 14 x 14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),   # 32 x 14 x 14
            nn.ReLU(),
            nn.MaxPool2d(2),                               # 32 x 7 x 7
        )
        ## Here's the standard MLP, with a dropout layer.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    ## Forward runs the input through the feature extractor, then the classifier.
    def forward(self, x):
        return self.classifier(self.features(x))

## Question 3: What does the Max Pool layer do? What's the reason for this?

## Question 4: What does the dropout layer do? What's the reason for this?

## Part 3. training

## train the network for one epoch
def train_one_epoch(model, loader, optimizer, loss_fn):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()        # 0. clear gradients from the last batch
        logits = model(X)            # 1. forward pass
        loss = loss_fn(logits, y)    # 2. compute loss
        loss.backward()              # 3. backward pass
        optimizer.step()             # 4. update weights
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n

## evaluate the network on the data in 'loader' according to the loss function

@torch.no_grad()
def evaluate(model, loader, loss_fn):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)            # forward pass only: no backward, no update
        loss = loss_fn(logits, y)    # loss: expected - actual
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n

### this function will train the model.

def fit(model, epochs=3, lr=1e-3, optimizer="adam"):
    model = model.to(device)
    if optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    ## keep track of our performance here
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    ## the actual training loop
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tl, ta = train_one_epoch(model, train_loader, opt, loss_fn)
        vl, va = evaluate(model, val_loader, loss_fn)
        # append to the history
        for k, v in zip(hist, (tl, ta, vl, va)):
            hist[k].append(v)
        print(f"epoch {ep}: train loss {tl:.3f} acc {ta:.3f} | "
              f"val loss {vl:.3f} acc {va:.3f} | {time.time() - t0:.0f}s")
    return hist

## Question 5: What is CrossEntropyLoss? Why do we use this in this sort of learning problem?


## Let's run them both!

EPOCHS = 3

print("— MLP —")
torch.manual_seed(0); mlp = MLP()
mlp_hist = fit(mlp, EPOCHS)

print("\n— SmallCNN —")
torch.manual_seed(0); cnn = SmallCNN()
cnn_hist = fit(cnn, EPOCHS)

## visualizing the results

def plot_histories(histories):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    for name, h in histories.items():
        ep = range(1, len(h["train_loss"]) + 1)
        line, = a1.plot(ep, h["train_loss"], "o-", label=f"{name} train")
        a1.plot(ep, h["val_loss"], "s--", color=line.get_color(), label=f"{name} val")
        a2.plot(ep, h["train_acc"], "o-", color=line.get_color(), label=f"{name} train")
        a2.plot(ep, h["val_acc"], "s--", color=line.get_color(), label=f"{name} val")
    a1.set(title="Loss", xlabel="epoch"); a2.set(title="Accuracy", xlabel="epoch")
    a1.legend(); a2.legend(); plt.tight_layout(); plt.show()

plot_histories({"MLP": mlp_hist, "CNN": cnn_hist})

## Question 7: Which network did better? Include your graph.

loss_fn = nn.CrossEntropyLoss()
results = {}
for name, m in [("MLP", mlp), ("SmallCNN", cnn)]:
    _, test_acc = evaluate(m, test_loader, loss_fn)
    results[name] = {"params": count_params(m), "test_acc": test_acc}
    print(f"{name:<9} params {count_params(m):>8,}   test accuracy {test_acc:.2%}")

## Question 8: Extend to 5 epochs. What happens?

