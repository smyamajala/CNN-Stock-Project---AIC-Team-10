"""Train the CNN on the training set, watch validation loss, save the weights to model.pth.

Never touches the test set. evaluate.py owns that.
"""
import torch
from torch import nn
import matplotlib.pyplot as plt

# torch.manual_seed(0) = StockCNN.history = train(StockCNN(), train_loader, val_loader, epochs=10, lr=0.001, seed=0)

def train(model, train_loader, val_loader, epochs=10, lr=0.001, save_path="model.pth", seed=0):
    torch.manual_seed(seed)  # same seed = same result every run (run seeds 0, 1, 2 to check it's not luck)

    loss_fn = nn.CrossEntropyLoss()  # scores how wrong the 2 output scores (DOWN, UP) are
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # nudges the weights to lower the loss

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")  # start huge, so epoch 1 always wins
    for epoch in range(epochs):  # 1 epoch = the model sees every training picture once
        model.train()  # training mode
        total = 0.0
        for images, labels in train_loader:  # one small batch of pictures at a time
            optimizer.zero_grad()  # clear last batch's nudges
            loss = loss_fn(model(images), labels)  # guess, then score the guess
            loss.backward()  # work out which way to nudge each weight
            optimizer.step()  # nudge them
            total += loss.item()
        train_loss = total / len(train_loader)

        model.eval()  # test mode: no learning
        with torch.no_grad():  # skip the nudge math, faster
            val_loss = sum(loss_fn(model(x), y).item() for x, y in val_loader) / len(val_loader)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"epoch {epoch + 1}/{epochs}  train loss {train_loss:.4f}  val loss {val_loss:.4f}")

        if val_loss < best_val_loss:  # best epoch so far? save it
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)  # state_dict = just the learned numbers

    return history


#Loss chart
def plot_loss(history, save_path = "loss_plot.png"): #takes the data given by the history dict from train()
    epochs = range(1, len(history["train_loss"]) +1) #epoch will start at 1 on the x axis and continue on
    plt.figure(figsize=(10,5)) # creates a new blank plot that its 10x5 inches
    plt.plot(epochs,history["train_loss"],marker = "o", label = "train loss") # this will run a line across all the epochs from the training data
    plt.plot(epochs,history["val_loss"],marker = "o", label = "val loss") # creates  a validation loss line
    plt.xlabel("epoch # ") # craetes a label for the x axis
    plt.ylabel("loss") #label for y axis
    plt.title("Training Losses vs Validation Losses") #title
    plt.legend() #distinguishes the lines
    plt.savefig(save_path)
    plt.show()


if __name__ == "__main__":
    # These two files are not done yet (Nov 16). Names agreed with Arnav and Dale.
    from CNN_build import StockCNN
    from preprocessing_skeleton import get_dataloaders

    train_loader, val_loader, _ = get_dataloaders()  # _ = test loader, unused on purpose
    # Hyperparameters (write the ones you try here): lr=0.001, epochs=10, seed=0
    torch.manual_seed(0)  # before StockCNN(), so the starting weights are the same every run
    history = train(StockCNN(), train_loader, val_loader, epochs=10, lr=0.001, seed=0)
    plot_loss(history)  # saves loss_plot.png
