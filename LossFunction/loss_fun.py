
from ..Core.function import Function
import numpy as np


class MSELoss(Function):

    def forward(self, ctx, predictions, targets):
        diff = predictions.data - targets.data
        ctx.save_for_backward(predictions, targets)
        ctx.diff = diff
        ctx.num_elements = diff.size

        return np.mean(diff ** 2)

    def backward(self, ctx, grad_output):
        predictions, targets = ctx.saved_tensors

        grad_predictions = (
            grad_output * 2 * ctx.diff / ctx.num_elements
        )

        grad_targets = (
            -grad_output * 2 * ctx.diff / ctx.num_elements
        )

        return grad_predictions, grad_targets


class CrossEntropyLoss(Function):

    def forward(self, ctx, predictions, targets):
        eps = 1e-12

        predictions_data = np.clip(
            predictions.data, eps, 1 - eps
        )

        ctx.save_for_backward(predictions, targets)
        ctx.predictions_data = predictions_data
        ctx.targets_data = targets.data
        ctx.batch_size = predictions.data.shape[0]

        loss = -np.sum(
            targets.data * np.log(predictions_data)
        ) / ctx.batch_size

        return loss

    def backward(self, ctx, grad_output):
        predictions, targets = ctx.saved_tensors

        grad_predictions = (
            -(ctx.targets_data / ctx.predictions_data)
            * grad_output / ctx.batch_size
        )

        return grad_predictions, None
