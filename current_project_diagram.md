# Current Project Diagram

```mermaid
flowchart TD
    A[Load dataset] --> B[Load items]
    B --> C[Save test data]
    C --> D[HashingVectorizer]
    D --> E[Document matrix]
    E --> F[Neural network]
    F --> G[Training loop]
    G --> H[Adam optimizer]
    H --> I[Evaluate model]

    D --> D1[vectorizer fit transform]
    F --> F1[Linear layers]
    G --> G1[Forward pass]
    G1 --> G2[Backprop]
    G2 --> G3[Optimizer step]
    I --> I1[Predict price]
    I1 --> I2[Return value]
    I2 --> I3[Evaluate result]
```

## Code hints from the project

```python
train, val, test = Item.from_hub(dataset)

vectorizer = HashingVectorizer(n_features=5000, stop_words='english', binary=True)
X = vectorizer.fit_transform(documents)

class NeuralNetwork(nn.Module):
    def __init__(self, input_size):
        self.layer1 = nn.Linear(input_size, 128)
        self.layer2 = nn.Linear(128, 64)
        self.layer3 = nn.Linear(64, 64)
        self.layer8 = nn.Linear(64, 1)

loss_function = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(EPOCHS):
    outputs = model(batch_X)
    loss = loss_function(outputs, batch_y)
    loss.backward()
    optimizer.step()

def neural_network(item):
    vector = vectorizer.transform([item.summary])
    result = model(vector)[0].item()
    return max(0, result)

evaluate(neural_network, test)
```

## What this project does
This project loads product data, transforms the product summary text into a feature matrix using `HashingVectorizer`, trains a deep neural network in PyTorch to predict prices, and then evaluates the model on the test set.

It is a product pricing regression pipeline built from:
- dataset loading
- text vectorization
- neural network training
- validation loss tracking
- final evaluation on unseen product items
