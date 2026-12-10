import numpy as np

from MakhloufMiniNN import (
    Tensor,
    Linear,
    ReLU,
    Sequential,
    MSELoss,
    CrossEntropyLoss,
    SGD,
    TensorDataset,
    DataLoader,
)


def test_basic_autograd():
    x = Tensor([2.0], requires_grad=True)
    y = x * x + Tensor([3.0])
    y.backward()

    assert np.allclose(y.data, [7.0])
    assert np.allclose(x.grad, [4.0])
    print("Basic autograd: PASS")


def test_cross_entropy():
    model = Sequential(
        Linear(3, 4),
        ReLU(),
        Linear(4, 2),
    )
    optimizer = SGD(model.parameters(), lr=0.1)
    criterion = CrossEntropyLoss()

    inputs = Tensor(np.random.randn(5, 3))
    targets = Tensor([0, 1, 0, 1, 0])

    optimizer.zero_grad()
    predictions = model(inputs)
    loss = criterion(predictions, targets)
    loss.backward()

    assert np.isfinite(loss.data)
    assert all(parameter.grad is not None for parameter in model.parameters())

    optimizer.step()
    print("Cross entropy and SGD: PASS")


def test_training():
    x_data = np.array([[0], [1], [2], [3]], dtype=np.float64)
    y_data = np.array([[0], [2], [4], [6]], dtype=np.float64)

    dataset = TensorDataset(x_data, y_data)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)

    model = Sequential(
        Linear(1, 8),
        ReLU(),
        Linear(8, 1),
    )
    optimizer = SGD(model.parameters(), lr=0.01)
    criterion = MSELoss()

    for epoch in range(100):
        total_loss = 0.0

        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            prediction = model(x_batch)
            loss = criterion(prediction, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch % 20 == 0:
            print("Epoch", epoch, "loss =", round(total_loss, 6))

    test_prediction = model(Tensor([[3.0]])).item()
    assert np.isfinite(test_prediction)
    print("Training example: PASS")


if __name__ == "__main__":
    test_basic_autograd()
    test_cross_entropy()
    test_training()
