"""Opt-in Gaussian RePPO backbone.

SiLU/RMSNorm blocks provide the Q and auxiliary prediction features.
The categorical output remains in ActorQ for legacy checkpoint compatibility.
"""

from torch import nn


def reppo_fcnn(input_dim, output_dim, hidden_dim, num_layers, *, use_norm=True,
               activate_input=False, output_shape=None):
    if num_layers < 1:
        raise ValueError("RePPO blocks require at least one linear layer.")
    layers = [nn.SiLU()] if activate_input else []
    for index in range(num_layers):
        last = index == num_layers - 1
        width = output_dim if last else hidden_dim
        layers.append(nn.Linear(input_dim, width))
        if not last:
            if use_norm:
                layers.append(nn.RMSNorm(width))
            layers.append(nn.SiLU())
        input_dim = width
    if output_shape is not None:
        layers.append(nn.Unflatten(-1, output_shape))
    return nn.Sequential(*layers)


class RePPOCriticBackbone(nn.Module):
    def __init__(self, input_dim, hidden_dim, *, encoder_layers=2, head_layers=2,
                 predictor_layers=2, use_norm=True):
        super().__init__()
        if head_layers < 1:
            raise ValueError("RePPO critic head requires at least one layer.")
        self.feature_encoder = reppo_fcnn(input_dim, hidden_dim, hidden_dim, encoder_layers,
                                          use_norm=use_norm)
        head = [nn.SiLU()]
        for _ in range(head_layers - 1):
            head.append(nn.Linear(hidden_dim, hidden_dim))
            if use_norm:
                head.append(nn.RMSNorm(hidden_dim))
            head.append(nn.SiLU())
        self.q_head = nn.Sequential(*head)
        self.predictor = reppo_fcnn(hidden_dim, hidden_dim + 1, hidden_dim, predictor_layers,
                                    use_norm=use_norm, activate_input=True)

    def forward(self, value):
        return self.feature_encoder(value)

    def predict(self, features):
        prediction = self.predictor(features)
        return prediction[..., 1:], prediction[..., :1]
