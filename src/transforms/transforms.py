import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Union, Dict, Any
import warnings

class FourierTransform(nn.Module): 
    """Implements spectral filtering with learnable weights in D-Frequency"""
    def __init__(self, 
                 input_shape: Tuple[int, ...], 
                 learnable_filters: bool = True,
                 truncation_ratio: float = 0.5):
        super().__init__()
        self.input_shape = input_shape
        self.learnable_filters = learnable_filters
        self.truncation_ratio = truncation_ratio

        #frequency dim after truncation
        if len(input_shape) == 2: #two dimensions
            H, W = input_shape
            self.freq_h = int(H * truncation_ratio)
            self.freq_w = int(W * truncation_ratio)
            freq_shape = (self.freq_h, self.freq_w)
        else: 
            raise NotImplemented("Only 2D inputs")
        
        if learnable_filters: 
            self.spectral_weights_real = nn.Parameter(torch.randn(freq_shape))
            self.spectral_weights_imag = nn.Parameter(torch.randn(freq_shape))
        else: 
            self.register_buffer('self.spectral_weights_real', torch.ones(freq_shape))
            self.register_buffer('self.spectral_weights_imag', torch.zeros(freq_shape))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        """
        Forward pass
        Args:
            x: Input tensor of shape (batch, channels, height, width)
        Returns:
            Filtered tensor in spatial domain
        """
        batch_size, channels = x.shape[:2]
        x_freq = torch.fft.fft2(x) # applying 2D FFT to each channel
        x_freq_trunc = x_freq[:, :, :self.freq_h, :self.freq_w]
        sprectral_weights = torch.complex(self.spectral_weights_real, self.spectral_weights_imag)
        x_filter = x_freq_trunc * sprectral_weights.unsqueeze(0).unsqueeze(0)

        #back top the original size
        padded_shape = x.shape[2:]
        x_filtered_padded = torch.zeros(batch_size, channels, *padded_shape, 
                                      dtype=torch.complex64, device=x.device)
        x_filtered_padded[:, :, :self.freq_h, :self.freq_w] = x_filter

        x_out = torch.fft.fft2(x_filtered_padded)
        
        return x_out
class SoftThreshold(nn.Module): 
    """ sigma - theta(z) = z/(z + theta) for theta>0
    LST is learnable 
     """
    def __init__(self, num_features: int, init_threshold: float = 0.1):
        super().__init__()
        self.threshold = nn.Parameter(torch.full((num_features,), init_threshold))
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        threshold = F.softplus(self.threshold)

        # Apply soft thresholding: x / (x + theta)
        magnitude = torch.abs(x) + 1e-8
        soft_weights = magnitude / (magnitude + threshold.view(1, -1, 1, 1))

        return x*soft_weights
    
class SpectralDictionary(nn.Module): 
    """
    Based on 7.3 arxiv: 2507.21189v1
    """
    def __init__(self, input_dim: int, dict_size: int=256, sparsity_weight: float = 0.1):
        super.__init__()
        self.input_dim = input_dim
        self.dict_size = dict_size
        self.sparsity_weight = sparsity_weight

        self.dictionary = nn.Parameter(torch.randn(dict_size, input_dim))

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, dict_size * 2),
            nn.ReLU(),
            nn.Linear(dict_size * 2, dict_size)
        )
        self.soft_threshold = SoftThreshold(dict_size)
    
    def normalize_dictionary(self): 
        """Normalize dictionary"""
        with torch.no_grad():
            self.dictionary.data = F.normalize(self.dictionary.data, p=2, dim=1)
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through dictionary
        Returns: (reconstruction, sparse_codes, dictionary_loss )
        """ 
        batch_size = x.shape[0]
        x_flat = x.view(batch_size, -1)
        
        #normalize dictionary
        self.normalize_dictionary()

        sparse_codes = self.encoder(x_flat)
        # soft thresholding
        sparse_codes = self.soft_threshold(sparse_codes.view(batch_size, self.dict_size, 1, 1))
        sparse_codes = sparse_codes.view(batch_size, self.dict_size)

        reconstruction = torch.matmul(sparse_codes, self.dictionary)
        reconstruction = reconstruction.view(x.shape)

        dict_coherence = torch.matmul(self.dictionary, self.dictionary.t())
        dict_loss = torch.mean(dict_coherence ** 2)
        return reconstruction, sparse_codes, dict_loss

class SpectralNet(nn.Module): 
    """
    MSLN (Main Spectral Learning Network) combining FFT and dictionary learning
    """

    def __init__ (self, 
                  input_shape: Tuple[int, int] = (32, 32), 
                  num_classes: int = 10, 
                  dict_size: int = 256, 
                  channels: int = 3): 
        super(). __init__()
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.channels = channels

        #Spectral pre-processing
        self.fourier_transforms = FourierTransform(input_shape, learnable_filters=True)

        #Spectral dicts per channel
        input_dim = int(np.prod(input_shape))
        self.spectral_dicts = nn.ModuleList(
            [
                SpectralDictionary(input_dim, dict_size) for _ in range(channels)
            ]
        )

        #classification

        feature_dim = dict_size * channels
        # nn.Sequential used rather than nn.Module
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 512), 
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256), 
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

        # Loss weights
        self.reconstruction_weight = 1.0
        self.sparsity_weight = 0.1
        self.dictionary_weight = 0.01
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]: 
        """Forward pass through the Spectral Network
        Returns: reconstructions, loss_components
        """
        batch_size = x.shape[0]

        # apply fourier_transform
        x_filtered = self.fourier_transforms(x)
        all_sparse_codes = []
        all_reconstructions = []
        total_dict_loss = 0

        for c in range(self.channels): 
            x_channel = x_filtered[:, c:c+1]

            reconstruction, sparse_codes, dict_loss = self.spectral_dicts[c](x_channel)

            all_sparse_codes.append(sparse_codes)
            all_reconstructions.append(reconstruction)
            total_dict_loss += dict_loss

        sparse_features = torch.cat(all_sparse_codes, dim=1)
        logits = self.classifier(sparse_features)
        reconstruction = torch.cat(all_reconstructions, dim = 1)

        return {
            'logits': logits,
            'reconstruction': reconstruction,
            'sparse_codes': sparse_features,
            'dict_loss': total_dict_loss / self.channels,
            'filtered_input': x_filtered
        }
    def compute_loss(self, outputs: Dict[str, torch.Tensor], targets: torch.Tensor, inputs: torch.Tensor):
        # entropy loss (logits, targets)
        classification_loss = F.cross_entropy(outputs['logits'], targets)
        reconstruction_loss = F.mse_loss(outputs['reconstruction'], inputs)
        sparsity_loss = torch.mean(torch.abs(outputs['sparse_codes']))

        dictionary_loss = outputs['dict_loss']
        total_loss = (
            classification_loss + self.reconstruction_weight * reconstruction_loss + 
            self.sparsity_weight * sparsity_loss + self.dictionary_weight * dictionary_loss
        )
        return {
            'total_loss': total_loss,
            'classification_loss': classification_loss,
            'reconstruction_loss': reconstruction_loss,
            'sparsity_loss': sparsity_loss,
            'dictionary_loss': dictionary_loss
        }
def train_spectral_network(
        model: SpectralNet, 
        train_loader, 
        val_loader, 
        num_epochs: int = 50, 
        learning_rate: float = 1e-3,
        device : str = 'cuda'

    ): 
    """Basic training loop for SpectraNet"""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay = 1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    train_losses = []
    val_accuracies = []

    for epoch in range(num_epochs): 
        model.train()
        epoch_loss = 0
        epoch_acc = 0
        num_batches = 0

        for batch_idx, (data, targets) in enumerate(train_loader): 
            data, targets = data.to(device), targets.to(device)
            optimizer.zero_grad()

            #forward pass
            outputs = model(data)
            losses = model.compute_loss(outputs, targets, data)
            #backward pass
            losses['total_loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            #stats
            epoch_loss += losses ['total_loss'].item()
            pred = outputs['logits'].argmax(dim=1)
            epoch_acc += (pred == targets).float().mean().item()
            num_batches += 1

            if batch_idx % 100 == 0: 
                print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {losses["total_loss"].item():.4f}')
        model.eval()
        val_acc = 0
        val_batches = 0

        with torch.no_grad(): 
            for data, targets in val_loader: 
                data, targets = data.to(device), targets.to(device)
                outputs = model(data)
                pred = outputs['logits'].argmax(dim=1)
                val_acc += (pred == targets).float().mean().item()
                val_batches +=1

        # update learning rate
        scheduler.step()
        
        # Log epoch results
        avg_train_loss = epoch_loss / num_batches
        avg_train_acc = epoch_acc / num_batches
        avg_val_acc = val_acc / val_batches
        
        train_losses.append(avg_train_loss)
        val_accuracies.append(avg_val_acc)
        
        print(f'Epoch {epoch}: Train Loss: {avg_train_loss:.4f}, '
              f'Train Acc: {avg_train_acc:.4f}, Val Acc: {avg_val_acc:.4f}')
    
    return train_losses, val_accuracies
# Visualization utilities
def visualize_spectral_analysis(model: SpectralNet, data_loader, device: str = 'cuda', num_samples: int = 4):
    """Visualize spectral decomposition and reconstruction"""
    model.eval()
    
    # Get a batch of data
    data, targets = next(iter(data_loader))
    data = data[:num_samples].to(device)
    
    with torch.no_grad():
        outputs = model(data)
    
    # Create visualization
    fig, axes = plt.subplots(4, num_samples, figsize=(4*num_samples, 16))
    
    for i in range(num_samples):
        # Original image
        orig_img = data[i].cpu().permute(1, 2, 0).numpy()
        if orig_img.shape[2] == 1:
            orig_img = orig_img.squeeze()
            axes[0, i].imshow(orig_img, cmap='gray')
        else:
            axes[0, i].imshow(np.clip(orig_img, 0, 1))
        axes[0, i].set_title(f'Original {i+1}')
        axes[0, i].axis('off')
        
        # Filtered image
        filt_img = outputs['filtered_input'][i].cpu().permute(1, 2, 0).numpy()
        if filt_img.shape[2] == 1:
            filt_img = filt_img.squeeze()
            axes[1, i].imshow(filt_img, cmap='gray')
        else:
            axes[1, i].imshow(np.clip(filt_img, 0, 1))
        axes[1, i].set_title(f'Filtered {i+1}')
        axes[1, i].axis('off')
        
        # Reconstruction
        recon_img = outputs['reconstruction'][i].cpu().permute(1, 2, 0).numpy()
        if recon_img.shape[2] == 1:
            recon_img = recon_img.squeeze()
            axes[2, i].imshow(recon_img, cmap='gray')
        else:
            axes[2, i].imshow(np.clip(recon_img, 0, 1))
        axes[2, i].set_title(f'Reconstruction {i+1}')
        axes[2, i].axis('off')
        
        # Sparse codes (dictionary coefficients)
        sparse_codes = outputs['sparse_codes'][i].cpu().numpy()
        axes[3, i].bar(range(len(sparse_codes)), sparse_codes)
        axes[3, i].set_title(f'Sparse Codes {i+1}')
        axes[3, i].set_xlabel('Dictionary Atom')
        axes[3, i].set_ylabel('Coefficient')
    
    plt.tight_layout()
    plt.show()
    
    return fig