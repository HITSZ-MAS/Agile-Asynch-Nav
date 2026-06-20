import torch
import torch.nn as nn

TIME_STEPS = 1
STATE_DIM = 20
ACTION_DIM = 3


class AdjustedBackbone(nn.Module):
    """
    A CNN backbone to extract features from input pseudo-images.
    It uses several convolutional and pooling layers to reduce spatial dimensions
    and an adaptive pooling layer to ensure a fixed-size output before flattening.
    A final fully connected block projects features to the desired output dimension.
    """

    def __init__(self, in_channels=1, output_dim=32):
        super().__init__()
        self.output_dim = output_dim
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(16, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            nn.Conv2d(32, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(kernel_size=(3, 1), stride=(3, 1)),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.flatten = nn.Flatten()

        self.fc = nn.Sequential(
            nn.Linear(32 * 1 * 1, 32), nn.LeakyReLU(0.1), nn.Linear(32, self.output_dim)
        )

    def forward(self, x):

        x = self.conv_layers(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


class Decoder(nn.Module):
    """
    Decoder MLP that combines image features and state information
    to produce the final output.
    """

    def __init__(
        self,
        backbone_output_dim=32,
        state_dim=STATE_DIM,
        time_steps=TIME_STEPS,
        hidden_dim=84,
        output_dim=48,
    ):
        super().__init__()

        total_input_dim = time_steps * (backbone_output_dim + state_dim)

        self.mlp = nn.Sequential(
            nn.Linear(total_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.mlp(x)


class FullModel(nn.Module):
    """
    The complete model, combining the image feature extractor (AdjustedBackbone)
    and the Decoder MLP.
    """

    def __init__(self, backbone_output_dim=32):
        super().__init__()
        self.conv_backbone = AdjustedBackbone(
            in_channels=1, output_dim=backbone_output_dim
        )
        self.decoder = Decoder(
            backbone_output_dim=backbone_output_dim,
            state_dim=STATE_DIM,
            time_steps=TIME_STEPS,
        )

    def forward(self, select_cloud_frames, state):
        """
        Forward pass for the FullModel.

        Args:
            select_cloud_frames: Tensor of pseudo-images.
                                 Shape [B, T, H, W] (no channel) or [B, T, C, H, W] (with channel, C=1).
            state: Tensor of state information.
                   Shape [B, T, STATE_DIM] or [B, STATE_DIM] (if T=1 implicitly).
        """

        select_cloud_frames = select_cloud_frames / 10.0

        if select_cloud_frames.dim() == 5:
            if select_cloud_frames.shape[2] != 1:
                raise ValueError(
                    f"Expected select_cloud_frames to have 1 channel if 5D, but got shape {select_cloud_frames.shape}"
                )
            batch_size_orig, trajectory_length_orig = (
                select_cloud_frames.shape[0],
                select_cloud_frames.shape[1],
            )

            processed_cloud_frames = select_cloud_frames.reshape(
                -1, TIME_STEPS, *select_cloud_frames.shape[2:]
            )

            if (
                state.dim() == 4
                and state.shape[0] == batch_size_orig
                and state.shape[1] == trajectory_length_orig
            ):
                processed_state = state.reshape(-1, TIME_STEPS, state.shape[-1])
            elif (
                state.dim() == 3
                and state.shape[0] == batch_size_orig
                and state.shape[1] == trajectory_length_orig
            ):
                processed_state = state.reshape(-1, 1, state.shape[-1])
                if TIME_STEPS > 1:
                    processed_state = processed_state.repeat(1, TIME_STEPS, 1)
            else:
                processed_state = state.reshape(-1, TIME_STEPS, state.shape[-1])

            outputs = self._forward_impl(processed_cloud_frames, processed_state)
            return outputs.view(batch_size_orig, trajectory_length_orig, -1)

        elif select_cloud_frames.dim() == 4:
            processed_cloud_frames = select_cloud_frames
            if state.dim() == 2:
                processed_state = state.unsqueeze(1)
            elif state.dim() == 3:
                processed_state = state
            else:
                raise ValueError(
                    f"Unsupported state dim: {state.dim()} for 4D cloud input"
                )

        elif select_cloud_frames.dim() == 3:
            processed_cloud_frames = select_cloud_frames.unsqueeze(1)
            if state.dim() == 2:
                processed_state = state.unsqueeze(1)
            else:
                raise ValueError(
                    f"Unsupported state dim: {state.dim()} for 3D cloud input"
                )
        else:
            raise ValueError(
                f"Unsupported select_cloud_frames dim: {select_cloud_frames.dim()}"
            )

        if processed_cloud_frames.shape[1] != TIME_STEPS:
            raise ValueError(
                f"Expected {TIME_STEPS} cloud frames, got {processed_cloud_frames.shape[1]}"
            )
        if processed_state.shape[1] != TIME_STEPS:
            raise ValueError(
                f"Expected {TIME_STEPS} state frames, got {processed_state.shape[1]}"
            )

        return self._forward_impl(processed_cloud_frames, processed_state)

    # The encoder consumes a fixed temporal window; callers must add or preserve the TIME_STEPS dimension.
    def _forward_impl(self, processed_cloud_frames, processed_state):
        """
        Internal forward pass logic, processes inputs with explicit TIME_STEPS dimension.

        Args:
            processed_cloud_frames: Tensor of shape [Effective_Batch, TIME_STEPS, H, W] (no channel)
                                     OR [Effective_Batch, TIME_STEPS, 1, H, W] (with channel=1)
                                     Values are assumed to be normalized (e.g., 0-1 range).
            processed_state: Tensor of shape [Effective_Batch, TIME_STEPS, STATE_DIM]
        """
        all_features_for_decoder = []

        for t in range(TIME_STEPS):
            current_frames_input_slice = processed_cloud_frames[:, t]
            current_state_at_t = processed_state[:, t]

            H_orig = current_frames_input_slice.shape[-2]

            if H_orig < 24:
                raise ValueError(
                    f"Original frame height H ({H_orig}) must be at least 24 "
                    "for the 1/4 + 1/4 slicing with the current AdjustedBackbone "
                    "configuration."
                )

            first_quarter_end = H_orig // 4
            last_quarter_start = H_orig * 3 // 4

            if current_frames_input_slice.dim() == 3:
                first_data = current_frames_input_slice[:, :first_quarter_end, :]
                last_data = current_frames_input_slice[:, last_quarter_start:, :]
                modified_frames = torch.cat((last_data, first_data), dim=1)
                modified_frames = torch.flip(modified_frames, dims=[1])
                pseudo_imgs = modified_frames.unsqueeze(1)
            elif current_frames_input_slice.dim() == 4:
                if current_frames_input_slice.shape[1] != 1:
                    raise ValueError(
                        "Expected current_frames_input_slice to have 1 channel "
                        f"if 4D, but got shape {current_frames_input_slice.shape}"
                    )
                first_data = current_frames_input_slice[:, :, :first_quarter_end, :]
                last_data = current_frames_input_slice[:, :, last_quarter_start:, :]
                modified_frames = torch.cat((last_data, first_data), dim=2)
                modified_frames = torch.flip(modified_frames, dims=[2])
                pseudo_imgs = modified_frames
            else:
                raise ValueError(
                    f"Unsupported dim for current_frames_input_slice: {current_frames_input_slice.dim()}"
                )

            img_features = self.conv_backbone(pseudo_imgs)

            all_features_for_decoder.append(current_state_at_t)
            all_features_for_decoder.append(img_features)

        combined_input_to_decoder = torch.cat(all_features_for_decoder, dim=1)
        output = self.decoder(combined_input_to_decoder)
        return output
