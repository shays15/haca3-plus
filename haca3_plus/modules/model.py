from tqdm import tqdm
import numpy as np
import random
import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CyclicLR
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
import torchvision.models as models
from torchvision.transforms import ToTensor
from datetime import datetime
import nibabel as nib
from torch.cuda.amp import autocast
from pathlib import Path

from .utils import *
from .dataset import HACA3Dataset
from .network import (
    UNet3d,
    ThetaEncoder3d,
    EtaEncoder3d,
    Patchifier3d,
    AttentionModule3d,
)
from torch.utils.checkpoint import checkpoint
from monai.losses import PerceptualLoss as MONAIPerceptualLoss

# from .beta_model import BetaModel

class HACA3:
    def __init__(
        self,
        beta_dim,
        theta_dim,
        eta_dim,
        pretrained_beta_encoder=None,
        pretrained_theta_encoder=None,
        pretrained_eta_encoder=None,
        pretrained_haca3=None,
        gpu_id=0,
    ):
        self.beta_dim = beta_dim
        self.theta_dim = theta_dim
        self.eta_dim = eta_dim
        self.device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
        self.timestr = datetime.now().strftime("%Y%m%d-%H%M%S")

        self.train_loader, self.valid_loader = None, None
        self.out_dir = None
        self.optimizer = None
        self.scheduler = None
        self.writer, self.writer_path = None, None
        self.checkpoint = None

        self.l1_loss, self.kld_loss, ive_loss, self.perceptual_loss = None, None, None, None

        # define networks
        self.beta_encoder = UNet3d(
            in_ch=1,
            out_ch=self.beta_dim,
            base_ch=16,
            final_act='none'
        )
        
        self.theta_encoder = ThetaEncoder3d(
            in_ch=1,
            out_ch=self.theta_dim
        )
        
        # self.eta_encoder = EtaEncoder3d(
        #     in_ch=1,
        #     out_ch=self.eta_dim
        # )
        
        # self.attention_module = AttentionModule3d(
        #     self.theta_dim + self.eta_dim,
        #     v_ch=self.beta_dim
        # )
        self.attention_module = AttentionModule3d(
            self.theta_dim,
            v_ch=self.beta_dim
        )
        
        self.decoder = UNet3d(
            in_ch=1 + self.theta_dim,
            out_ch=1,
            base_ch=16,
            final_act='relu'
        )
        
        self.patchifier = Patchifier3d(
            in_ch=1,
            out_ch=128
        )
        

        if pretrained_eta_encoder is not None:
            checkpoint_eta_encoder = torch.load(pretrained_eta_encoder, map_location=self.device)
            self.eta_encoder.load_state_dict(checkpoint_eta_encoder['eta_encoder'])

        # ======================================================
        # LOAD PRETRAINED BETA ENCODER
        # ======================================================
        
        if pretrained_beta_encoder is not None:
        
            checkpoint_beta = torch.load(
                pretrained_beta_encoder,
                map_location=self.device,
                weights_only=False,
            )
        
            self.beta_encoder.load_state_dict(
                checkpoint_beta["beta_encoder"],
                strict=True,
            )

            self.decoder.load_state_dict(
                checkpoint_beta["decoder"],
                strict=True,
            )
        
            print(
                f"Loaded pretrained beta encoder: "
                f"{pretrained_beta_encoder}"
            )


        # ======================================================
        # LOAD PRETRAINED THETA ENCODER
        # ======================================================
        
        if pretrained_theta_encoder is not None:
        
            checkpoint_theta = torch.load(
                pretrained_theta_encoder,
                map_location=self.device,
                weights_only=False,
            )
        
            self.theta_encoder.load_state_dict(
                checkpoint_theta["theta_encoder"],
                strict=True,
            )
        
            print(
                f"Loaded pretrained theta encoder: "
                f"{pretrained_theta_encoder}"
            )
        
        # ==========================================
        # LOAD PRETRAINED HACA3
        # ==========================================
        if pretrained_haca3 is not None:
        
            state = torch.load(
                pretrained_haca3,
                map_location=self.device,
                weights_only=False,
            )
        
            self.beta_encoder.load_state_dict(state["beta_encoder"])
            self.theta_encoder.load_state_dict(state["theta_encoder"])
            self.decoder.load_state_dict(state["decoder"])
            self.attention_module.load_state_dict(state["attention_module"])
            self.patchifier.load_state_dict(state["patchifier"])

        # ==========================================
        # TRAIN BETA, FREEZE PRETRAINED THETA
        # ==========================================
        
        for param in self.beta_encoder.parameters():
            param.requires_grad = True
        
        for param in self.theta_encoder.parameters():
            param.requires_grad = False
        
        self.beta_encoder.to(self.device)
        self.theta_encoder.to(self.device)
        # self.eta_encoder.to(self.device)
        self.decoder.to(self.device)
        self.attention_module.to(self.device)
        self.patchifier.to(self.device)
        
        self.attention_module.train()
        self.beta_encoder.train()
        self.theta_encoder.eval()
        
        self.start_epoch = 0

    def initialize_training(self, out_dir, lr):
        # define loss functions
        self.l1_loss = nn.L1Loss(reduction='none')
        self.kld_loss = KLDivergenceLoss()
        self.perceptual_loss = MONAIPerceptualLoss(
            spatial_dims=3,
            network_type="medicalnet_resnet10_23datasets",
            is_fake_3d=False,
        ).to(self.device)
        
        self.perceptual_loss.eval()
        
        for param in self.perceptual_loss.parameters():
            param.requires_grad_(False)

        self.contrastive_loss = PatchNCELoss(
            temperature=0.1
        )

        # define optimizer and learning rate scheduler
        self.optimizer = Adam(
            list(self.beta_encoder.parameters())
            + list(self.attention_module.parameters())
            + list(self.decoder.parameters())
            + list(self.patchifier.parameters()),
            lr=lr,
        )
        
        self.scheduler = None
        # self.scheduler = CyclicLR(self.optimizer, base_lr=4e-4, max_lr=7e-4, cycle_momentum=False)
        # if self.checkpoint is not None:
        #     self.start_epoch = self.checkpoint['epoch']
        #     self.optimizer.load_state_dict(self.checkpoint['optimizer'])
        #     # self.scheduler.load_state_dict(self.checkpoint['scheduler'])
        #     if 'timestr' in self.checkpoint:
        #         self.timestr = self.checkpoint['timestr']
        self.start_epoch = self.start_epoch + 1
        # self.scaler = torch.cuda.amp.GradScaler()

        self.out_dir = out_dir
        mkdir_p(self.out_dir)
        mkdir_p(os.path.join(self.out_dir, f'training_results_{self.timestr}'))
        mkdir_p(os.path.join(self.out_dir, f'training_models_{self.timestr}'))

        self.writer_path = os.path.join(self.out_dir, self.timestr)
        self.writer = SummaryWriter(self.writer_path)

    def load_dataset(
        self,
        dataset_dirs,
        contrasts,
        batch_size=1,
        normalization_method="01",
        num_workers=0,
    ):
        """
        Load full-volume 3D HACA3+ training and validation datasets.
    
        Each contrast returned by the DataLoader has shape:
            [B, 1, D, H, W]
    
        where currently:
            D, H, W = 192, 224, 192
        """
    
        # ======================================================
        # TRAINING DATASET
        # ======================================================
    
        train_dataset = HACA3Dataset(
            dataset_dirs=dataset_dirs,
            contrasts=contrasts,
            mode="train",
            normalization_method=normalization_method,
        )
    
    
        # ======================================================
        # VALIDATION DATASET
        # ======================================================
    
        valid_dataset = HACA3Dataset(
            dataset_dirs=dataset_dirs,
            contrasts=contrasts,
            mode="valid",
            normalization_method=normalization_method,
        )
    
    
        # ======================================================
        # PRINT DATASET SIZES
        # ======================================================
    
        print()
        print("===== DATASET SIZES =====")
        print(f"Training samples:   {len(train_dataset)}")
        print(f"Validation samples: {len(valid_dataset)}")
        print()
    
    
        if len(train_dataset) == 0:
            raise RuntimeError(
                "Training dataset contains zero samples."
            )
    
        if len(valid_dataset) == 0:
            raise RuntimeError(
                "Validation dataset contains zero samples."
            )
    
    
        # ======================================================
        # DATA LOADERS
        # ======================================================
    
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
    
    
        self.valid_loader = DataLoader(
            valid_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

    def calculate_theta(self, images):
        if isinstance(images, list):
            thetas, mus, logvars = [], [], []
            for image in images:
                mu, logvar = self.theta_encoder(image)
                theta = torch.randn(mu.size()).to(self.device) * torch.sqrt(torch.exp(logvar)) + mu
                thetas.append(theta)
                mus.append(mu)
                logvars.append(logvar)
        else:
            mus, logvars = self.theta_encoder(images)
            thetas = torch.randn(mus.size()).to(self.device) * torch.sqrt(torch.exp(logvars)) + mus
        return thetas, mus, logvars

    # def calculate_beta(self, images):
    
    #     if isinstance(images, (list, tuple)):
    
    #         logits = []
    #         probabilities = []
    #         betas = []
    
    #         for image in images:
    
    #             logit, probability, beta = BetaModel.calculate_beta(
    #                 self,
    #                 image,
    #             )
    
    #             logits.append(logit)
    #             probabilities.append(probability)
    #             betas.append(beta)
    
    #         return logits, probabilities, betas
    
    #     else:
    
    #         return BetaModel.calculate_beta(
    #             self,
    #             images,
    #         )
    def calculate_beta(self, images):
        logits, betas = [], []
        for image in images:
            #logit = self.beta_encoder(image)
            logit = checkpoint(
                self.beta_encoder,
                image,
                use_reentrant=False,
            )
            beta = self.channel_aggregation(reparameterize_logit(logit))
            logits.append(logit)
            betas.append(beta)
        return logits, betas

    # def calculate_eta(self, images):
    #     if isinstance(images, list):
    #         etas = []
    #         for image in images:
    #             eta = self.eta_encoder(image)
    #             etas.append(eta)
    #     else:
    #         etas = self.eta_encoder(images)
    #     return etas

    def prepare_source_images(self, image_dicts):
        num_contrasts = len(image_dicts)
        source_images = []
        for i in range(num_contrasts):
            source_images.append(image_dicts[i]['image'].to(self.device))
        return source_images

    def channel_aggregation(self, beta_onehot_encode):
        """
        beta_onehot_encode:
            [B, beta_dim, D, H, W]
    
        returns:
            [B, 1, D, H, W]
        """
    
        value_tensor = torch.arange(
            self.beta_dim,
            device=beta_onehot_encode.device,
            dtype=beta_onehot_encode.dtype
        )
    
        value_tensor = value_tensor.view(
            1,
            self.beta_dim,
            1,
            1,
            1
        )
    
        beta_label_encode = (
            beta_onehot_encode
            * value_tensor
        )
    
        return (
            beta_label_encode.sum(
                dim=1,
                keepdim=True
            )
            / self.beta_dim
        )

    def save_beta_volumes(self, betas, file_name, affine=None):
        """
        Save aggregated beta maps from all source contrasts.
    
        betas:
            list of tensors, each [B, 1, D, H, W]
    
        Output:
            4D NIfTI [D, H, W, num_contrasts]
            for the first subject in the batch.
        """
    
        with torch.no_grad():
    
            beta_stack = torch.cat(
                [beta[0] for beta in betas],
                dim=0,
            )
    
            # [num_contrasts, D, H, W]
    
            beta_np = (
                beta_stack
                .permute(1, 2, 3, 0)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
    
            # [D, H, W, num_contrasts]
    
            if affine is None:
                affine = np.eye(4)
    
            nib.save(
                nib.Nifti1Image(beta_np, affine),
                str(file_name),
            )

    def select_available_contrasts(self, image_dicts):
        """
        Select available contrasts as target.

        ===INPUTS===
        * image_dicts: list (num_contrasts, )
            List of dictionaries. Each element is a dictionary received from dataloader. See dataset.py for details.

        ===OUTPUTS===
        * target_image: torch.Tensor (batch_size, 1, image_dim=224, image_dim=224)
            Images as target for I2I.
        *  selected_contrast_id: torch.Tensor (batch_size, num_contrasts)
            Indicates which contrast has been selected as target image.
        """
        target_image_combined = torch.cat([d['image'] for d in image_dicts], dim=1)
        # (batch_size, num_contrasts)
        available_contrasts = torch.stack([d['exists'] for d in image_dicts], dim=-1)
        subject_ids = available_contrasts.nonzero(as_tuple=True)[0]
        contrast_ids = available_contrasts.nonzero(as_tuple=True)[1]
        unique_subject_ids = list(torch.unique(subject_ids))
        selected_contrast_ids = []
        for i in unique_subject_ids:
            selected_contrast_ids.append(random.choice(contrast_ids[subject_ids == i]))
        target_image = target_image_combined[unique_subject_ids, selected_contrast_ids, ...].unsqueeze(1).to(
            self.device)
        selected_contrast_id = torch.zeros_like(available_contrasts).to(self.device)
        selected_contrast_id[unique_subject_ids, selected_contrast_ids, ...] = 1.0
        return target_image, selected_contrast_id
    # def select_available_contrasts(self, image_dicts):
    #     """
    #     Always select T1PRE (contrast 0) as the reconstruction target.
    
    #     For overfitting / reconstruction diagnostic.
    #     """
    
    #     # [B, N_contrasts, D, H, W]
    #     target_image_combined = torch.cat(
    #         [d['image'] for d in image_dicts],
    #         dim=1
    #     )
    
    #     # [B, N_contrasts]
    #     available_contrasts = torch.stack(
    #         [d['exists'] for d in image_dicts],
    #         dim=-1
    #     )
    
    #     batch_size = available_contrasts.shape[0]
    
    #     # T1PRE is contrast 0
    #     t1_id = 0
    
    #     # Sanity check
    #     assert torch.all(
    #         available_contrasts[:, t1_id] > 0
    #     ), "T1PRE is missing for at least one subject."
    
    #     # Always use T1PRE as target
    #     target_image = target_image_combined[
    #         :, t1_id, ...
    #     ].unsqueeze(1).to(self.device)
    
    #     # One-hot indicator:
    #     # [1, 0, 0, 0] = T1PRE
    #     selected_contrast_id = torch.zeros_like(
    #         available_contrasts
    #     ).to(self.device)
    
    #     selected_contrast_id[:, t1_id] = 1.0
    
    #     return target_image, selected_contrast_id

    # def decode(self, beta_logits, target_theta):
    #     """Decode one selected source's beta with target theta, without attention."""
    #     beta = self.channel_aggregation(reparameterize_logit(beta_logits))
    #     _, _, D, H, W = beta.shape
    #     theta_map = target_theta[:, :, None, None, None].expand(-1, -1, D, H, W)
    #     combined_map = torch.cat([beta, theta_map], dim=1)
    #     rec_image = checkpoint(self.decoder, combined_map, use_reentrant=False)
    #     return rec_image, beta
    
    def decode(
        self,
        logits,
        target_theta,
        query,
        keys,
        available_contrast_id,
        mask=None,
        contrast_dropout=False,
        contrast_id_to_drop=None,
    ):
        """
        logits:
            list of N tensors:
            [B, beta_dim, D, H, W]
    
        target_theta:
            [B, theta_dim]
    
        query:
            [B, theta_dim] # + eta_dim]
    
        keys:
            list of N tensors:
            each [B, theta_dim]# + eta_dim]
    
        available_contrast_id:
            [B, N]
    
        mask:
            [B, N, D, H, W]
        """
    
        # --------------------------------
        # Stack beta logits
        # --------------------------------
    
        # [B, N, beta_dim, D, H, W]
        v = torch.stack(
            logits,
            dim=1
        )
    
        # --------------------------------
        # Stack source keys
        # --------------------------------
    
        # list N × [B,4]
        #
        # ->
        #
        # [B,N,4]
    
        k = torch.stack(
            keys,
            dim=1
        )
    
        # q already:
        # [B,4]
        q = query
    
        # --------------------------------
        # Contrast dropout
        # --------------------------------
    
        if contrast_dropout:
    
            available_contrast_id = dropout_contrasts(
                available_contrast_id,
                contrast_id_to_drop
            )
    
        # --------------------------------
        # Attention
        # --------------------------------
    
        logit_fusion, attention = self.attention_module(
            q,
            k,
            v,
            mask,
            modality_dropout=1 - available_contrast_id
        )
    
        # logit_fusion:
        # [B, beta_dim, D, H, W]
    
        # attention:
        # [B, N, D, H, W]
    
        # --------------------------------
        # Beta
        # --------------------------------
    
        beta_fusion = self.channel_aggregation(
            reparameterize_logit(
                logit_fusion
            )
        )

        valid_foreground = (
            attention.sum(dim=1, keepdim=True) > 0
        )
        
        beta_fusion = (
            beta_fusion
            * valid_foreground.to(beta_fusion.dtype)
        )
    
        # [B,1,D,H,W]
    
        # --------------------------------
        # Broadcast target theta
        # --------------------------------
    
        B, _, D, H, W = beta_fusion.shape
    
        target_theta_map = target_theta[
            :,
            :,
            None,
            None,
            None
        ].expand(
            -1,
            -1,
            D,
            H,
            W
        )
    
        # [B,theta_dim,D,H,W]
    
        # --------------------------------
        # Decoder
        # --------------------------------
    
        combined_map = torch.cat(
            [
                beta_fusion,
                target_theta_map
            ],
            dim=1
        )
    
        # [B, 1 + theta_dim, D,H,W]
    
        # rec_image = self.decoder(
        #     combined_map
        # )
        rec_image = checkpoint(
            self.decoder,
            combined_map,
            use_reentrant=False,
        )
    
        return (
            rec_image,
            attention,
            logit_fusion,
            beta_fusion
        )
    def calculate_beta_entropy_loss(
        self,
        logits,
        masks,
        available,
        eps=1e-8,
    ):
        """
        Encourage confident and diverse categorical beta assignments.
    
        Parameters
        ----------
        logits : list of tensors
            One tensor per source contrast.
            Each tensor: [B, K, D, H, W]
    
        masks : tensor
            Foreground masks: [B, N, D, H, W]
    
        available : tensor
            Contrast availability: [B, N]
    
        Returns
        -------
        voxel_entropy : tensor
            Minimize to encourage confident voxel assignments.
    
        negative_marginal_entropy : tensor
            Minimize to encourage categorical diversity.
        """
    
        voxel_entropy_losses = []
        marginal_entropy_losses = []
    
        B, N = available.shape
    
        for b in range(B):
    
            for c in range(N):
    
                # Skip unavailable contrasts
                if not available[b, c].item():
                    continue
    
                # Foreground voxels only
                valid = masks[b, c].bool()
    
                if not valid.any():
                    continue
    
                # [K, D, H, W] -> [K, V]
                valid_logits = logits[c][b][:, valid].float()
    
                # Categorical probabilities
                probabilities = torch.softmax(
                    valid_logits,
                    dim=0,
                )
    
                log_probabilities = torch.log_softmax(
                    valid_logits,
                    dim=0,
                )
    
                # ---------------------------------------------
                # 1. Voxel entropy minimization
                # ---------------------------------------------
    
                voxel_entropy = -torch.sum(
                    probabilities * log_probabilities,
                    dim=0,
                ).mean()
    
                # ---------------------------------------------
                # 2. Marginal entropy maximization
                # ---------------------------------------------
    
                marginal = probabilities.mean(dim=1)
    
                negative_marginal_entropy = torch.sum(
                    marginal * torch.log(
                        marginal.clamp_min(eps)
                    )
                )
    
                voxel_entropy_losses.append(
                    voxel_entropy
                )
    
                marginal_entropy_losses.append(
                    negative_marginal_entropy
                )
    
        if len(voxel_entropy_losses) == 0:
    
            zero = logits[0].sum() * 0.0
    
            return zero, zero
    
        voxel_entropy = torch.stack(
            voxel_entropy_losses
        ).mean()
    
        negative_marginal_entropy = torch.stack(
            marginal_entropy_losses
        ).mean()
    
        return voxel_entropy, negative_marginal_entropy
    def calculate_beta_consistency_loss(
        self,
        logits,
        available_contrast_id,
        masks,
        eps=1e-8,
    ):
        """
        Jensen-Shannon consistency across MRI contrasts.
    
        logits:
            List of [B, beta_dim, D, H, W]
    
        available_contrast_id:
            [B, N_contrasts]
    
        masks:
            [B, N_contrasts, D, H, W]

        Returns:
            Scalar mean JS divergence across available
            contrast pairs and shared foreground voxels.
        """
    
        probabilities = [
            torch.softmax(logit.float(), dim=1)
            for logit in logits
        ]
    
        total_loss = logits[0].new_zeros(
            (), dtype=torch.float32
        )
        num_pairs = 0

        B = logits[0].shape[0]
    
        for b in range(B):
    
            available = torch.where(
                available_contrast_id[b] > 0
            )[0].tolist()
    
            for i in range(len(available)):
                for j in range(i + 1, len(available)):
    
                    a = available[i]
                    c = available[j]
    
                    valid = (
                        masks[b, a].bool()
                        & masks[b, c].bool()
                    )
    
                    if not valid.any().item():
                        continue

                    # [N_voxels, beta_dim]
                    pa = probabilities[a][b, :, valid].T
                    pc = probabilities[c][b, :, valid].T
    
                    # Mean distribution
                    m = 0.5 * (pa + pc)
    
                    # Jensen-Shannon divergence
                    js = 0.5 * (
                        (
                            pa * (
                                torch.log(pa.clamp_min(eps))
                                - torch.log(m.clamp_min(eps))
                            )
                        ).sum(dim=1)
                        +
                        (
                            pc * (
                                torch.log(pc.clamp_min(eps))
                                - torch.log(m.clamp_min(eps))
                            )
                        ).sum(dim=1)
                    ).mean()
    
                    total_loss = total_loss + js
                    num_pairs += 1
    
        if num_pairs > 0:
            total_loss = total_loss / num_pairs
    
        return total_loss
    
    def calculate_beta_contrastive_loss(
        self,
        betas,
        available_contrast_id,
        masks,
        num_patches=256,
        temperature=None,
    ):
        """PatchNCE on corresponding 3D patches of aggregated beta maps.

        betas: list of [B, 1, D, H, W] aggregated Gumbel beta maps.
        available_contrast_id: [B, num_contrasts]
        masks: [B, num_contrasts, D, H, W]

        Each query patch has one positive at the same location in another
        contrast. Negatives are other spatial patches from that contrast;
        the matching location is explicitly excluded. Positive and negative
        embeddings are detached, as in the original 2D training method.
        """
        total_loss = betas[0].sum() * 0.0
        num_pairs = 0
        batch_size = betas[0].shape[0]

        for b in range(batch_size):
            available = torch.where(available_contrast_id[b] > 0)[0].tolist()
            if len(available) < 2:
                continue

            a, c = random.sample(available, 2)

            # Patchifier returns [1, C, Dp, Hp, Wp].
            grid_a = self.patchifier(betas[a][b:b+1])
            grid_c = self.patchifier(betas[c][b:b+1])
            features_a = grid_a.flatten(2)
            features_c = grid_c.flatten(2)

            # Determine valid patches in the intersection of foreground masks.
            # Adaptive pooling follows the patchifier's output grid.
            common_mask = (masks[b, a].bool() & masks[b, c].bool())
            valid_fraction = F.adaptive_avg_pool3d(
                common_mask[None, None].float(),
                output_size=grid_a.shape[2:],
            )
            valid = valid_fraction.flatten() >= 0.5
            indices = torch.where(valid)[0]
            if indices.numel() < 2:
                continue
            if num_patches is not None and indices.numel() > num_patches:
                indices = indices[torch.randperm(indices.numel(), device=indices.device)[:num_patches]]

            # [1, C, N] -> [N, C]
            qa = features_a[0].index_select(1, indices).transpose(0, 1)
            pc = features_c[0].index_select(1, indices).transpose(0, 1)
            n = indices.numel()

            # For each query, construct the N-1 nonmatching spatial negatives.
            # Vectorized across query positions: [N, C, N-1].
            other = ~torch.eye(n, dtype=torch.bool, device=indices.device)
            negative = pc.detach().unsqueeze(0).expand(n, -1, -1)[other].reshape(n, n-1, pc.shape[1]).permute(0, 2, 1)
            query = qa.unsqueeze(-1)
            positive = pc.detach().unsqueeze(-1)

            total_loss = total_loss + self.contrastive_loss(query, positive, negative)
            num_pairs += 1

        if num_pairs:
            total_loss = total_loss / num_pairs
        return total_loss

    # def calculate_features_for_contrastive_loss(
    #     self,
    #     betas,
    #     source_images,
    #     available_contrast_id,
    # ):
    #     """
    #     Construct features for contrastive regularization of beta.
    
    #     For each subject, randomly select two available contrasts A and B.
    
    #     We want beta to satisfy:

    #     1. Cross-contrast consistency:
    #        beta_A(i) ~ beta_B(i)

    #     2. Spatial discriminability:
    #        beta_A(i) != beta_A(j), i != j
    #        beta_A(i) != beta_B(j), i != j

    #     3. Source-image separation:
    #        beta_A(i) should be distinguishable from features
    #        extracted directly from source images A and B.

    #     Returns
    #     -------
    #     feature_sets : list of dict
    #         One dictionary per usable subject containing:
    
    #             query:
    #                 beta_A features [1, C, N]
    
    #             positive:
    #                 beta_B features [1, C, N]
    
    #             source_query:
    #                 source image A features [1, C, N]
    
    #             source_positive:
    #                 source image B features [1, C, N]
    #     """

    #     # betas/source_images are lists over contrasts.
    #     #
    #     # Each beta:
    #     #   [B, 1, D, H, W]
    #     #
    #     # After stacking:
    #     #   [B, N_contrasts, 1, D, H, W]
    
    #     betas_stack = torch.stack(
    #         betas,
    #         dim=1,
    #     )
    
    #     source_images_stack = torch.stack(
    #         source_images,
    #         dim=1,
    #     )

    #     B = betas_stack.shape[0]
    
    #     feature_sets = []
    
    #     for b in range(B):
    
    #         # -------------------------------------------------
    #         # Find available contrasts for this subject
    #         # -------------------------------------------------
    
    #         avail = available_contrast_id[b]
    
    #         available_ids = torch.where(
    #             avail > 0
    #         )[0].tolist()

    #         # Need at least two contrasts
    #         if len(available_ids) < 2:
    #             continue
    
    #         # -------------------------------------------------
    #         # Randomly select two DIFFERENT contrasts
    #         # -------------------------------------------------
    
    #         contrast_a, contrast_b = random.sample(
    #             available_ids,
    #             2,
    #         )

    #         # -------------------------------------------------
    #         # Get beta representations
    #         # -------------------------------------------------
    
    #         beta_a = betas_stack[
    #             b:b+1,
    #             contrast_a,
    #         ]
    
    #         beta_b = betas_stack[
    #             b:b+1,
    #             contrast_b,
    #         ]

    #         # -------------------------------------------------
    #         # Get corresponding source images
    #         # -------------------------------------------------
    
    #         source_a = source_images_stack[
    #             b:b+1,
    #             contrast_a,
    #         ]
    
    #         source_b = source_images_stack[
    #             b:b+1,
    #             contrast_b,
    #         ]

    #         # -------------------------------------------------
    #         # Patchify everything
    #         #
    #         # Input:
    #         #   [1, 1, 192, 224, 192]
    #         #
    #         # Patchifier output:
    #         #   [1, 128, 6, 7, 6]
    #         #
    #         # Flatten:
    #         #   [1, 128, 252]
    #         # -------------------------------------------------
    
    #         query_feature = self.patchifier(
    #             beta_a
    #         ).flatten(start_dim=2)
    
    #         positive_feature = self.patchifier(
    #             beta_b
    #         ).flatten(start_dim=2)

    #         source_query_feature = self.patchifier(
    #             source_a
    #         ).flatten(start_dim=2)
    
    #         source_positive_feature = self.patchifier(
    #             source_b
    #         ).flatten(start_dim=2)
    
    #         # All should describe the same spatial patch grid
    #         assert (
    #             query_feature.shape
    #             == positive_feature.shape
    #             == source_query_feature.shape
    #             == source_positive_feature.shape
    #         )

    #         feature_sets.append({
    #             "query": query_feature,
    #             "positive": positive_feature,
            
    #             "source_query": source_query_feature,
    #             "source_positive": source_positive_feature,
            
    #             # Actual beta volumes for direct consistency
    #             "beta_query": beta_a,
    #             "beta_positive": beta_b,
            
    #             "contrast_a": contrast_a,
    #             "contrast_b": contrast_b,
    #         })
    
    #     return feature_sets
     
    def calculate_loss(
        self,
        rec_image,
        ref_image,
        mask,
        beta_contrastive_loss=None,
        beta_consistency_loss=None,
        cycle_loss=None,
        is_train=True,
        beta_logits=None,
        beta_voxel_entropy_loss=None,
        beta_marginal_entropy_loss=None,
    ):
        """
        Calculate the main HACA3+ losses for full-volume 3D
        training and validation.
        """
    
        # ======================================================
        # 1. RECONSTRUCTION LOSS
        # ======================================================
    
        # Ensure boolean mask
        mask = mask.bool()
    
        rec_loss = self.l1_loss(
            rec_image[mask],
            ref_image[mask],
        ).mean()
    
        # ======================================================
        # 2. 3D PERCEPTUAL LOSS
        # ======================================================
        
        # perceptual_loss = self.perceptual_loss(
        #     rec_image.float(),
        #     ref_image.float()
        # ).mean()

        rec_small = F.interpolate(
            rec_image.float(),
            scale_factor=0.5,
            mode="trilinear",
            align_corners=False,
        )
        
        ref_small = F.interpolate(
            ref_image.float(),
            size=rec_small.shape[2:],
            mode="trilinear",
            align_corners=False,
        )
        
        perceptual_loss = self.perceptual_loss(
            rec_small,
            ref_small
        ).mean()
    
        # ======================================================
        # 3. TOTAL LOSS
        # ======================================================
        lambda_rec = 10.0
        lambda_per = 0.1
        lambda_beta = 0.5
        lambda_consistency = 30.0
        lambda_cycle = 0.00

        lambda_voxel_entropy = 0.1
        lambda_marginal_entropy = 1.0
        
        weighted_rec = lambda_rec * rec_loss
        weighted_per = lambda_per * perceptual_loss
        
        if beta_contrastive_loss is None:
            beta_contrastive_loss = rec_image.new_zeros(())
        if beta_consistency_loss is None:
            beta_consistency_loss = rec_image.new_zeros(())
        if beta_voxel_entropy_loss is None:
            beta_voxel_entropy_loss = rec_image.new_zeros(())
        
        if beta_marginal_entropy_loss is None:
            beta_marginal_entropy_loss = rec_image.new_zeros(())
            
        if cycle_loss is None:
            cycle_loss = rec_image.new_zeros(())
        elif not torch.is_tensor(cycle_loss):
            cycle_loss = rec_image.new_tensor(cycle_loss)
        
        weighted_beta = lambda_beta * beta_contrastive_loss
        weighted_cycle = lambda_cycle * cycle_loss
        weighted_consistency = lambda_consistency * beta_consistency_loss

        weighted_voxel_entropy = (
            lambda_voxel_entropy * beta_voxel_entropy_loss
        )
        
        weighted_marginal_entropy = (
            lambda_marginal_entropy * beta_marginal_entropy_loss
        )
        
        total_loss = (
            weighted_rec
            + weighted_per
            + weighted_beta
            + weighted_cycle
            + weighted_consistency
            + weighted_voxel_entropy
            + weighted_marginal_entropy
        )
    
        # ======================================================
        # 6. OPTIMIZATION
        # ======================================================
    
        if is_train:
            self.optimizer.zero_grad(
                set_to_none=True
            )

            if beta_logits is not None:
            
                loss_terms = {
                    "reconstruction": weighted_rec,
                    "perceptual": weighted_per,
                    "contrastive": weighted_beta,
                    "consistency": weighted_consistency,
                    "voxel_entropy": weighted_voxel_entropy,
                    "marginal_entropy": weighted_marginal_entropy,
                }
            
                print("\n===== BETA LOGIT GRADIENTS =====")
            
                for name, term in loss_terms.items():
            
                    if not term.requires_grad:
                        continue
            
                    grads = torch.autograd.grad(
                        term,
                        beta_logits,
                        retain_graph=True,
                        allow_unused=True,
                    )
            
                    norm_sq = 0.0
            
                    for g in grads:
            
                        if g is not None:
                            norm_sq += g.detach().norm().item() ** 2
            
                    print(
                        f"{name:20s}: "
                        f"loss={term.item():.6f}, "
                        f"grad={norm_sq ** 0.5:.6f}"
                    )
            
                    del grads

            total_loss.backward()
            grad_norm = sum(
                p.grad.norm().item()
                for p in self.beta_encoder.parameters()
                if p.grad is not None
            )
            
            print(f"Beta encoder gradient norm: {grad_norm:.6f}")

            attention_grad_norm = sum(
                p.grad.detach().norm().item()
                for p in self.attention_module.parameters()
                if p.grad is not None
            )
            
            print(
                f"Attention gradient norm: "
                f"{attention_grad_norm:.6f}"
            )

            self.optimizer.step()
        
            # self.scaler.scale(
            #     total_loss
            # ).backward()
        
            # self.scaler.step(
            #     self.optimizer
            # )
        
            # self.scaler.update()
        
            # self.scheduler.step()
    
        # ======================================================
        # 7. RETURN LOSSES
        # ======================================================
    
        loss = {
            "rec_loss": rec_loss.item(),
            "per_loss": perceptual_loss.item(),
            "beta_contrastive_loss": beta_contrastive_loss.item(),
            "beta_consistency_loss": beta_consistency_loss.item(),
            "cycle_loss": cycle_loss.item(),
            "beta_voxel_entropy_loss": beta_voxel_entropy_loss.item(),
            "beta_marginal_entropy_loss": beta_marginal_entropy_loss.item(),
            "beta_mutual_information": (
                -beta_marginal_entropy_loss
                -beta_voxel_entropy_loss
            ).item(),
            "weighted_rec": weighted_rec.item(),
            "weighted_per": weighted_per.item(),
            "weighted_beta": weighted_beta.item(),
            "weighted_consistency": weighted_consistency.item(),
            "weighted_cycle": weighted_cycle.item(),
            "weighted_voxel_entropy": weighted_voxel_entropy.item(),
            "weighted_marginal_entropy": weighted_marginal_entropy.item(),
            "total_loss": total_loss.item(),
        }
    
        return loss

    # def calculate_cycle_consistency_loss(self, theta_rec, theta_ref, eta_rec, eta_ref, beta_rec, beta_ref,
    #                                      is_train=True):
    # def calculate_cycle_consistency_loss(self, theta_rec, theta_ref, beta_rec, beta_ref,
    #                                      is_train=True):
    #     theta_loss = self.l1_loss(theta_rec, theta_ref).mean()
    #     # eta_loss = self.l1_loss(eta_rec, eta_ref).mean()
    #     beta_loss = self.l1_loss(beta_rec, beta_ref).mean()
    #     # theta_loss = torch.tensor(0.0, device=self.device)
    #     # beta_loss = torch.tensor(0.0, device=self.device)

    #     # cycle_loss = theta_loss + eta_loss + 5e-2 * beta_loss
    #     cycle_loss = theta_loss + 5e-2 * beta_loss
    #     if is_train:
    #         self.optimizer.zero_grad(set_to_none=True)
    #         (5e-2 * cycle_loss).backward()
    #         self.optimizer.step()
    #         #self.scheduler.step()
    #     # loss = {'theta_cyc': theta_loss.item(),
    #     #         'eta_cyc': eta_loss.item(),
    #     #         'beta_cyc': beta_loss.item()}
    #     loss = {'theta_cyc': theta_loss.item(),
    #             'beta_cyc': beta_loss.item()}
    #     return loss

    def write_tensorboard(
        self,
        loss,
        epoch,
        batch_id,
        train_or_valid='train',
        cycle_loss=None
    ):
        if train_or_valid == 'train':
    
            curr_iteration = (
                (epoch - 1) * len(self.train_loader)
                + batch_id
            )

            if self.scheduler is not None:
                lr = self.scheduler.get_last_lr()[0]
            else:
                lr = self.optimizer.param_groups[0]["lr"]
    
            self.writer.add_scalar(
                f'{train_or_valid}/learning rate',
                lr,
                curr_iteration
            )

        else:
    
            curr_iteration = (
                (epoch - 1) * len(self.valid_loader)
                + batch_id
            )
    
        # =====================================================
        # Main losses
        # =====================================================

        self.writer.add_scalar(
            f'{train_or_valid}/reconstruction loss',
            loss['rec_loss'],
            curr_iteration
        )
    
        self.writer.add_scalar(
            f'{train_or_valid}/perceptual loss',
            loss['per_loss'],
            curr_iteration
        )

        self.writer.add_scalar(
            f'{train_or_valid}/beta_contrastive_loss',
            loss['beta_contrastive_loss'],
            curr_iteration
        )
        
        self.writer.add_scalar(
            f'{train_or_valid}/beta_consistency_loss',
            loss['beta_consistency_loss'],
            curr_iteration
        )
        
        self.writer.add_scalar(
            f'{train_or_valid}/cycle_loss',
            loss['cycle_loss'],
            curr_iteration
        )
        
        self.writer.add_scalar(
            f'{train_or_valid}/total loss',
            loss['total_loss'],
            curr_iteration
        )
        

        # =====================================================
        # Weighted loss contributions
        # =====================================================
    
        if 'weighted_rec' in loss:
    
            self.writer.add_scalar(
                f'{train_or_valid}/weighted/reconstruction',
                loss['weighted_rec'],
                curr_iteration
            )
    
            self.writer.add_scalar(
                f'{train_or_valid}/weighted/perceptual',
                loss['weighted_per'],
                curr_iteration
            )
            
            self.writer.add_scalar(
                f'{train_or_valid}/weighted/weighted_beta',
                loss['weighted_beta'],
                curr_iteration
            )

            self.writer.add_scalar(
                f"{train_or_valid}/weighted/beta_consistency",
                loss["weighted_consistency"],
                curr_iteration,
            )

        # =====================================================
        # Cycle losses
        # =====================================================
    
        if cycle_loss is not None and cycle_loss.item() != 0:
            self.writer.add_scalar(
                f'{train_or_valid}/cycle_loss',
                loss['cycle_loss'],
                curr_iteration
            )
            self.writer.add_scalar(
                f'{train_or_valid}/weighted_cycle',
                loss['weighted_cycle'],
                curr_iteration
            )
    
            # self.writer.add_scalar(
            #     f'{train_or_valid}/cycle/theta',
            #     cycle_loss['theta_cyc'],
            #     curr_iteration
            # )
    
            # self.writer.add_scalar(
            #     f'{train_or_valid}/cycle/beta',
            #     cycle_loss['beta_cyc'],
            #     curr_iteration
            # )
        # ======================================================
        # BETA ENTROPY LOSSES
        # ======================================================
        
        self.writer.add_scalar(
            f"{train_or_valid}/BetaEntropy/voxel_entropy",
            loss["beta_voxel_entropy_loss"],
            curr_iteration,
        )
        
        self.writer.add_scalar(
            f"{train_or_valid}/BetaEntropy/marginal_entropy",
            -loss["beta_marginal_entropy_loss"],
            curr_iteration,
        )
        
        self.writer.add_scalar(
            f"{train_or_valid}/BetaEntropy/mutual_information",
            loss["beta_mutual_information"],
            curr_iteration,
        )
        
        self.writer.add_scalar(
            f"{train_or_valid}/weighted/voxel_entropy",
            loss["weighted_voxel_entropy"],
            curr_iteration,
        )
        
        self.writer.add_scalar(
            f"{train_or_valid}/weighted/marginal_entropy",
            loss["weighted_marginal_entropy"],
            curr_iteration,
        )

    def save_model(self, epoch, file_name):
        # state = {'epoch': epoch,
        #          'timestr': self.timestr,
        #          'beta_encoder': self.beta_encoder.state_dict(),
        #          'theta_encoder': self.theta_encoder.state_dict(),
        #          'eta_encoder': self.eta_encoder.state_dict(),
        #          'decoder': self.decoder.state_dict(),
        #          'attention_module': self.attention_module.state_dict(),
        #          'patchifier': self.patchifier.state_dict(),
        #          'optimizer': self.optimizer.state_dict(),
        #          'scheduler': self.scheduler.state_dict()}
        state = {'epoch': epoch,
             'timestr': self.timestr,
             'beta_encoder': self.beta_encoder.state_dict(),
             'theta_encoder': self.theta_encoder.state_dict(),
             'decoder': self.decoder.state_dict(),
             'attention_module': self.attention_module.state_dict(),
             'patchifier': self.patchifier.state_dict(),
             'optimizer': self.optimizer.state_dict(),
             'scheduler': (
                self.scheduler.state_dict()
                if self.scheduler is not None
                else None),
                }
        torch.save(obj=state, f=file_name)

    @torch.no_grad()
    def diagnose_beta_utilization(
        self,
        logits,
        available_contrast_id,
        masks,
    ):
        results = []
    
        for b in range(logits[0].shape[0]):
    
            available = torch.where(
                available_contrast_id[b] > 0
            )[0].tolist()
    
            for c in available:
    
                valid = masks[b, c].bool()
    
                if not valid.any():
                    continue
    
                labels = logits[c][b].argmax(dim=0)
                labels = labels[valid]
    
                counts = torch.bincount(
                    labels,
                    minlength=self.beta_dim,
                ).float()
    
                fractions = counts / counts.sum()
    
                spatial_entropy = -(
                    fractions
                    * fractions.clamp_min(1e-8).log()
                ).sum()
    
                effective_classes = spatial_entropy.exp()
    
                results.append({
                    "subject": b,
                    "contrast": c,
                    "class_fractions": fractions.cpu().tolist(),
                    "spatial_entropy": spatial_entropy.item(),
                    "effective_classes": effective_classes.item(),
                    "dominant_class_fraction": fractions.max().item(),
                })
    
        return results
    @torch.no_grad()
    def diagnose_beta(
        self,
        logits,
        available_contrast_id,
        masks,
    ):
        from itertools import combinations
    
        probs = [
            torch.softmax(x.float(), dim=1)
            for x in logits
        ]
    
        results = []
    
        for b in range(logits[0].shape[0]):
    
            available = torch.where(
                available_contrast_id[b] > 0
            )[0].tolist()
    
            for a, c in combinations(available, 2):
    
                valid = (
                    masks[b, a].bool()
                    & masks[b, c].bool()
                )
    
                if not valid.any():
                    continue
    
                # [N_voxels, beta_dim]
                p = probs[a][b, :, valid].T
                q = probs[c][b, :, valid].T
    
                m = 0.5 * (p + q)
    
                eps = 1e-8
    
                js = 0.5 * (
                    (
                        p * (
                            p.clamp_min(eps).log()
                            - m.clamp_min(eps).log()
                        )
                    ).sum(dim=1)
                    +
                    (
                        q * (
                            q.clamp_min(eps).log()
                            - m.clamp_min(eps).log()
                        )
                    ).sum(dim=1)
                ).mean()
    
                # Deterministic categorical agreement
                argmax_agreement = (
                    p.argmax(dim=1)
                    == q.argmax(dim=1)
                ).float().mean()
    
                # Expected independent Gumbel agreement
                expected_agreement = (
                    p * q
                ).sum(dim=1).mean()
    
                # Disagreement decomposition
                sampling_disagreement = (
                    1 - 0.5 * (
                        p.square().sum(dim=1)
                        + q.square().sum(dim=1)
                    )
                ).mean()
    
                distribution_disagreement = (
                    0.5 * (p - q).square().sum(dim=1)
                ).mean()
    
                # Confidence
                confidence = 0.5 * (
                    p.max(dim=1).values.mean()
                    + q.max(dim=1).values.mean()
                )
    
                # Categorical entropy
                entropy = -0.5 * (
                    (
                        p * p.clamp_min(eps).log()
                    ).sum(dim=1).mean()
                    +
                    (
                        q * q.clamp_min(eps).log()
                    ).sum(dim=1).mean()
                )
    
                results.append({
                    "subject": b,
                    "contrast_a": a,
                    "contrast_b": c,
                    "JS": js.item(),
                    "confidence": confidence.item(),
                    "entropy": entropy.item(),
                    "argmax_agreement":
                        argmax_agreement.item(),
                    "expected_agreement":
                        expected_agreement.item(),
                    "sampling_disagreement":
                        sampling_disagreement.item(),
                    "distribution_disagreement":
                        distribution_disagreement.item(),
                })
    
        return results
    def image_to_image_translation(
        self,
        batch_id,
        epoch,
        image_dicts,
        train_or_valid,
    ):
        """
        One full-volume 3D HACA3+ intra-site training/validation step.
    
        Each image:
            [B, 1, D, H, W]
    
        masks:
            [B, N, D, H, W]
    
        available_contrast_id:
            [B, N]
        """
    
        # ======================================================
        # TRAIN / VALID SETTINGS
        # ======================================================
    
        is_train = (
            train_or_valid == "train"
        )
    
        contrast_dropout = (
            True if is_train else False
        )

        site_ids = image_dicts[0]["site_id"].to(
            self.device
        )
        
        batch_size = site_ids.shape[0]
        # print(f"Site IDs: {site_ids}")
        
        do_inter_site = (
            is_train
            and batch_size > 1
            and torch.unique(site_ids).numel() > 1
        )
        # print(
        #     f"Batch size: {batch_size} | "
        #     f"Site IDs: {site_ids.tolist()} | "
        #     f"Inter-site training: {do_inter_site}"
        # )
        # do_inter_site = False
    
        # ======================================================
        # PREPARE SOURCE IMAGES
        # ======================================================
    
        source_images = (
            self.prepare_source_images(
                image_dicts
            )
        )
    
        # Move source images to GPU explicitly in case
        # prepare_source_images does not already do this.
        source_images = [
            image.to(
                self.device,
                non_blocking=True,
            )
            for image in source_images
        ]
    
    
        # ======================================================
        # MASKS
        # ======================================================
    
        # Target/reconstruction mask:
        # [B,1,D,H,W]
        mask = (
            image_dicts[0]["mask"]
            .to(
                self.device,
                non_blocking=True,
            )
        )
    
    
        # Each DataLoader mask:
        # [B,1,D,H,W]
        #
        # Remove image-channel dimension before stacking:
        #
        # [B,D,H,W] x N
        #       ->
        # [B,N,D,H,W]
        masks = torch.stack(
            [
                d["mask"].squeeze(1)
                for d in image_dicts
            ],
            dim=1,
        ).to(
            self.device,
            non_blocking=True,
        )
    
    
        assert masks.ndim == 5, (
            f"Expected masks [B,N,D,H,W], "
            f"got {masks.shape}"
        )
    
        assert masks.shape[1] == len(
            image_dicts
        )
    
    
        # ======================================================
        # SELECT TARGET CONTRAST
        # ======================================================
    
        (
            target_image,
            contrast_id_for_decoding,
        ) = self.select_available_contrasts(
            image_dicts
        )
    
        target_image = target_image.to(
            self.device,
            non_blocking=True,
        )
    
    
        # ======================================================
        # AVAILABLE CONTRASTS
        #
        # Example:
        # T1 / T2 / PD / FLAIR
        #  1    1    0     1
        #
        # shape: [B,N]
        # ======================================================
    
        available_contrast_id = torch.stack(
            [
                d["exists"]
                for d in image_dicts
            ],
            dim=1,
        ).to(
            self.device,
            non_blocking=True,
        )
    
    
        assert available_contrast_id.ndim == 2
    
        assert available_contrast_id.shape[1] == len(
            image_dicts
        )
    
    
        # ======================================================
        # FORWARD PASS
        # ======================================================
    
        # with torch.cuda.amp.autocast():
    
        # ==================================================
        # BETA
        # ==================================================

        logits, betas = (
            self.calculate_beta(
                source_images
            )
        )
        beta_contrastive_loss = self.calculate_beta_contrastive_loss(
            betas=betas,
            available_contrast_id=available_contrast_id,
            masks=masks,
            num_patches=256,
            temperature=0.1,
        )
        # Compute consistency across the five-channel beta probabilities
        beta_consistency_loss = self.calculate_beta_consistency_loss(
            logits=logits,
            available_contrast_id=available_contrast_id,
            masks=masks,
        )
        
        # Beta entropy losses
        (
            beta_voxel_entropy_loss,
            beta_marginal_entropy_loss,
        ) = self.calculate_beta_entropy_loss(
            logits=logits,
            masks=masks,
            available=available_contrast_id,
        )

        # ==================================================
        # SOURCE AND TARGET THETA
        # ==================================================
        
        with torch.no_grad():
            thetas_source, _, _ = self.calculate_theta(
                source_images
            )
        
            theta_target, _, _ = self.calculate_theta(
                target_image
            )
        
        # ==================================================
        # ATTENTION QUERY / KEYS
        # ==================================================
        
        query = theta_target
        keys = thetas_source
        
        # ==================================================
        # TARGET RECONSTRUCTION MASK
        # ==================================================
        
        selected_indices = contrast_id_for_decoding.argmax(dim=1).long()
        
        batch_indices = torch.arange(
            target_image.shape[0],
            device=self.device,
        )
        
        mask = masks[batch_indices, selected_indices].unsqueeze(1)
        
        # ==================================================
        # CONTRAST DROPOUT
        # ==================================================
        
        if is_train and torch.rand(1).item() > 0.2:
            contrast_id_to_drop = contrast_id_for_decoding
        else:
            contrast_id_to_drop = None
        
        # ==================================================
        # ATTENTION-BASED DECODING
        # ==================================================
        
        (
            rec_image,
            attention,
            logit_fusion,
            beta_fusion,
        ) = self.decode(
            logits=logits,
            target_theta=theta_target,
            query=query,
            keys=keys,
            available_contrast_id=available_contrast_id,
            mask=masks,
            contrast_dropout=contrast_dropout,
            contrast_id_to_drop=contrast_id_to_drop,
        )

        valid_foreground = (
            attention.sum(dim=1, keepdim=True) > 0
        )
        
        beta_fusion = (
            beta_fusion
            * valid_foreground.to(beta_fusion.dtype)
        )

        # ==================================================
        # LOSS
        # ==================================================

        loss = self.calculate_loss(
            rec_image,
            target_image,
            mask,
            beta_contrastive_loss=beta_contrastive_loss,
            beta_consistency_loss=beta_consistency_loss,
            beta_voxel_entropy_loss=beta_voxel_entropy_loss,
            beta_marginal_entropy_loss=beta_marginal_entropy_loss,
            is_train=is_train,
            beta_logits=(
                logits
                if is_train and epoch == 1 and batch_id == 0
                else None
            ),
        )

        # ======================================================
        # SAVE TRAINING EXAMPLES
        # ======================================================
        
        if batch_id % 20 == 0:        
            diagnostics = self.diagnose_beta(
                logits,
                available_contrast_id,
                masks,
            )
        
            if diagnostics:
                metrics = [
                    "JS",
                    "confidence",
                    "entropy",
                    "argmax_agreement",
                    "expected_agreement",
                    "sampling_disagreement",
                    "distribution_disagreement",
                ]
        
                loader = (
                    self.train_loader
                    if is_train
                    else self.valid_loader
                )
        
                global_step = (
                    (epoch - 1) * len(loader) + batch_id
                )
        
                for metric in metrics:
        
                    mean_value = np.mean([
                        result[metric]
                        for result in diagnostics
                    ])
        
                    self.writer.add_scalar(
                        f"{train_or_valid}/BetaDiagnostics/{metric}",
                        mean_value,
                        global_step,
                    )
            utilization = self.diagnose_beta_utilization(
                logits,
                available_contrast_id,
                masks,
            )
            
            if utilization:
            
                for metric in [
                    "spatial_entropy",
                    "effective_classes",
                    "dominant_class_fraction",
                ]:
            
                    mean_value = np.mean([
                        result[metric]
                        for result in utilization
                    ])
            
                    self.writer.add_scalar(
                        f"{train_or_valid}/BetaUtilization/{metric}",
                        mean_value,
                        global_step,
                    )
            
                for k in range(self.beta_dim):
            
                    mean_fraction = np.mean([
                        result["class_fractions"][k]
                        for result in utilization
                    ])
            
                    self.writer.add_scalar(
                        f"{train_or_valid}/BetaUtilization/class_{k}",
                        mean_fraction,
                        global_step,
                    )
        
            print("\n===== BETA DIAGNOSTICS =====")
        
            for result in diagnostics:
                print(result)
        
            output_dir = os.path.join(
                self.out_dir,
                f"training_results_{self.timestr}",
            )
        
            prefix = (
                f"{train_or_valid}_"
                f"epoch{str(epoch).zfill(3)}_"
                f"batch{str(batch_id).zfill(4)}"
            )

            with torch.no_grad():
                deterministic_betas = [
                    logit.argmax(
                        dim=1,
                        keepdim=True,
                    ).float() / self.beta_dim
            
                    for logit in logits
                ]
            
                deterministic_file = os.path.join(
                    output_dir,
                    f"{prefix}_deterministic_betas.nii.gz",
                )
            
                save_image_3d(
                    deterministic_betas,
                    deterministic_file,
                )
            with torch.no_grad():
                for i, logit in enumerate(logits):
            
                    probability = torch.softmax(
                        logit[0].float(),
                        dim=0,
                    )
            
                    # [K,D,H,W] -> [D,H,W,K]
                    probability_np = (
                        probability
                        .permute(1, 2, 3, 0)
                        .cpu()
                        .numpy()
                    )
            
                    np.save(
                        os.path.join(
                            output_dir,
                            f"{prefix}_probabilities_{i}.npy",
                        ),
                        probability_np,
                    )
        
            # ----------------------------------------------
            # 1. Existing combined training visualization
            # ----------------------------------------------
        
            file_name = os.path.join(
                output_dir,
                f"{prefix}_intra-site.nii.gz",
            )
        
            save_image_3d(
                source_images
                + [rec_image]
                + [target_image]
                + betas
                + [beta_fusion],
                file_name,
            )
        
            # ----------------------------------------------
            # 2. Separate source beta visualization
            # ----------------------------------------------
        
            beta_file = os.path.join(
                output_dir,
                f"{prefix}_source_betas.nii.gz",
            )
        
            self.save_beta_volumes(
                betas,
                beta_file,
            )

            # ----------------------------------------------
            # 3. Save attention maps
            # ----------------------------------------------
            attention_file = os.path.join(
                output_dir,
                f"{prefix}_attention.nii.gz",
            )
            save_image_3d(
                [
                    attention[:, i:i + 1]
                    for i in range(attention.shape[1])
                ],
                attention_file,
            )

        # ======================================================
        # INTER-SITE CYCLE TRAINING
        # ======================================================
        
        cycle_loss = rec_image.new_zeros(())
        
        # if do_inter_site:
        #     #print("BEGINNING INTER-SITE CYCLE TRAINING")
        
        #     # --------------------------------------------------
        #     # Cross-subject permutation
        #     # --------------------------------------------------
        
        #     B = site_ids.shape[0]
        
        #     perm = torch.roll(
        #         torch.arange(
        #             B,
        #             device=self.device,
        #         ),
        #         shifts=1,
        #     )
        
        #     # Example B=2:
        #     # [0,1] -> [1,0]
        
        
        #     # --------------------------------------------------
        #     # Recompute source representations
        #     #
        #     # IMPORTANT:
        #     # intra-site calculate_loss() already performed
        #     # backward + optimizer.step(), so make a fresh graph.
        #     # --------------------------------------------------
        
        #     # with torch.cuda.amp.autocast():
        
        #     inter_logits, inter_betas = self.calculate_beta(
        #         source_images
        #     )
    
        #     (
        #         inter_thetas_source,
        #         _,
        #         _,
        #     ) = self.calculate_theta(
        #         source_images
        #     )
    
        #     # inter_etas_source = self.calculate_eta(
        #     #     source_images
        #     # )
    
    
        #     # --------------------------------------------------
        #     # Choose target image again
        #     # --------------------------------------------------
    
        #     (
        #         inter_target_image,
        #         inter_contrast_id,
        #     ) = self.select_available_contrasts(
        #         image_dicts
        #     )
    
        #     inter_target_image = inter_target_image.to(
        #         self.device,
        #         non_blocking=True,
        #     )

        #     inter_target_image = inter_target_image[perm]
        #     inter_contrast_id = inter_contrast_id[perm]

        #     #print("site_ids:", site_ids)
        #     #print("perm:", perm)
        #     #print("source subjects:", image_dicts[0]["subj_sess"])
        #     # print(
        #     #     "target subjects:",
        #     #     [
        #     #         image_dicts[0]["subj_sess"][i]
        #     #         for i in perm.cpu().tolist()
        #     #     ]
        #     # )
    
        #     # --------------------------------------------------
        #     # Encode target θ / η
        #     # --------------------------------------------------
    
        #     (
        #         theta_ref,
        #         _,
        #         _,
        #     ) = self.calculate_theta(
        #         inter_target_image
        #     )
    
        #     # eta_ref = self.calculate_eta(
        #     #     inter_target_image
        #     # )
    
    
        #     # query for OTHER subject/site
        #     # inter_query = torch.cat(
        #     #     [
        #     #         theta_ref,
        #     #         eta_ref,
        #     #     ],
        #     #     dim=1,
        #     # )
        #     inter_query = theta_ref
            
        #     # --------------------------------------------------
        #     # Source keys remain associated with source anatomy
        #     # --------------------------------------------------
    
        #     # inter_keys = [
        #     #     torch.cat(
        #     #         [
        #     #             theta,
        #     #             eta,
        #     #         ],
        #     #         dim=1,
        #     #     )
        #     #     for theta, eta in zip(
        #     #         inter_thetas_source,
        #     #         inter_etas_source,
        #     #     )
        #     # ]
        #     inter_keys = inter_thetas_source

        #     # --------------------------------------------------
        #     # Synthesize source anatomy using shuffled target θ
        #     # --------------------------------------------------
    
        #     (
        #         inter_rec_image,
        #         inter_attention,
        #         inter_logit_fusion,
        #         inter_beta_fusion,
        #     ) = self.decode(
        #         inter_logits,
        #         theta_ref,
        #         inter_query,
        #         inter_keys,
        #         available_contrast_id,
        #         masks,
        #         contrast_dropout=False,
        #         contrast_id_to_drop=None,
        #     )
    
    
        #     # --------------------------------------------------
        #     # Re-encode synthetic image
        #     # --------------------------------------------------
    
        #     (
        #         theta_rec,
        #         _,
        #         _,
        #     ) = self.calculate_theta(
        #         inter_rec_image
        #     )
    
        #     # eta_rec = self.calculate_eta(
        #     #     inter_rec_image
        #     # )
    
        #     beta_rec_logit = self.beta_encoder(
        #         inter_rec_image
        #     )
    
        #     beta_rec = self.channel_aggregation(
        #         reparameterize_logit(
        #             beta_rec_logit
        #         )
        #     )
    
        #     if (
        #         batch_id % 20 == 0
        #         and epoch % 1 == 0
        #     ):
        
        #         file_name = os.path.join(
        #             self.out_dir,
        #             f"training_results_{self.timestr}",
        #             (
        #                 f"{train_or_valid}_"
        #                 f"epoch{str(epoch).zfill(3)}_"
        #                 f"batch{str(batch_id).zfill(4)}_"
        #                 f"inter-site.nii.gz"
        #             ),
        #         )
        
        #         save_image_3d(
        #             source_images
        #             + [inter_rec_image]
        #             + [inter_target_image]
        #             + inter_betas
        #             + [inter_beta_fusion],
        #             file_name,
        #         )
        #     # --------------------------------------------------
        #     # Cycle losses
        #     #
        #     # synthetic should preserve:
        #     #
        #     # β = original source anatomy
        #     # θ = shuffled target contrast
        #     # η = shuffled target artifact representation
        #     # --------------------------------------------------
    
        #     theta_cyc = self.l1_loss(
        #         theta_rec,
        #         theta_ref.detach(),
        #     ).mean()
    
        #     # eta_cyc = self.l1_loss(
        #     #     eta_rec,
        #     #     eta_ref.detach(),
        #     # ).mean()
    
        #     beta_cyc = self.l1_loss(
        #         beta_rec,
        #         inter_beta_fusion.detach(),
        #     ).mean()
    
        #     # cycle_total = (
        #     #     theta_cyc
        #     #     + eta_cyc
        #     #     + 5e-2 * beta_cyc
        #     # )
        #     cycle_total = (
        #         theta_cyc
        #         + 5e-2 * beta_cyc
        #     )
    
        #     # --------------------------------------------------
        #     # Separate optimizer step
        #     # --------------------------------------------------
        
        #     # self.optimizer.zero_grad(
        #     #     set_to_none=True
        #     # )

        #     # cycle_total.backward()

        #     # self.optimizer.step()
        
        #     # self.scaler.scale(
        #     #     5e-2 * cycle_total
        #     # ).backward()
        
        #     # self.scaler.step(
        #     #     self.optimizer
        #     # )
        
        #     # self.scaler.update()
        
        #     # self.scheduler.step()
        
        
        #     # cycle_loss = {
        #     #     "theta_cyc": theta_cyc.item(),
        #     #     "eta_cyc": eta_cyc.item(),
        #     #     "beta_cyc": beta_cyc.item(),
        #     # } 
        #     # cycle_loss = {
        #     #     "theta_cyc": theta_cyc.item(),
        #     #     "beta_cyc": beta_cyc.item(),
        #     # } 
        # # Calculate all losses after the optional inter-site block
        # loss = self.calculate_loss(
        #     rec_image=rec_image,
        #     ref_image=target_image,
        #     mask=mask,
        #     beta_contrastive_loss=beta_contrastive_loss,
        #     cycle_loss=cycle_loss,
        #     is_train=is_train,
        # )
    
        # ======================================================
        # TENSORBOARD
        # ======================================================
    
        self.write_tensorboard(
            loss,
            epoch,
            batch_id,
            train_or_valid,
        )
    
    
        # ======================================================
        # SAVE MODEL
        # ======================================================
    
        if (
            batch_id % 100 == 0 
            and epoch % 1 == 0
            and is_train
        ):
    
            file_name = os.path.join(
                self.out_dir,
                f"training_models_{self.timestr}",
                (
                    f"epoch{str(epoch).zfill(3)}_"
                    f"batch{str(batch_id).zfill(4)}_"
                    f"model.pt"
                ),
            )
    
            self.save_model(
                epoch,
                file_name,
            )
    
    
        # ======================================================
        # RETURN LOSSES FOR TQDM
        # ======================================================
    
        return loss

    def train(
        self,
        epochs,
    ):
        # fixed_batch = next(iter(self.train_loader))
    
        for epoch in range(
            self.start_epoch,
            epochs + 1,
        ):
    
            print()
            print(
                f"========== EPOCH {epoch}/{epochs} =========="
            )
    
    
            # ==================================================
            # TRAINING
            # ==================================================
    
            self.beta_encoder.train()
            self.theta_encoder.eval()
    
            # Eta stays frozen
            # self.eta_encoder.eval()
    
            self.decoder.train()
            self.attention_module.train()
            self.patchifier.train()
    
    
            train_iterator = tqdm(
                self.train_loader,
                desc=f"Train {epoch}/{epochs}",
            )
    
    
            for (
                batch_id,
                image_dicts,
            ) in enumerate(
                train_iterator
            ):
    
                loss = self.image_to_image_translation(
                    batch_id,
                    epoch,
                    image_dicts,
                    train_or_valid="train",
                )
                
                desc = (
                    f"Train {epoch}/{epochs} | "
                    f"rec {loss['rec_loss']:.3f} | "
                    f"per {loss['per_loss']:.3f} | "
                )
                
                # if loss.get("cycle_loss") is not None:
                #     desc += (
                #         f" | θcyc {loss['cycle_loss']['theta_cyc']:.3f}"
                #         f" | ηcyc {loss['cycle_loss']['eta_cyc']:.3f}"
                #         f" | βcyc {loss['cycle_loss']['beta_cyc']:.3f}"
                #     )
                # if loss.get("cycle_loss") is not None:
                #     desc += (
                #         f" | θcyc {loss['cycle_loss']['theta_cyc']:.3f}"
                #         f" | βcyc {loss['cycle_loss']['beta_cyc']:.3f}"
                #     )
                if loss.get("cycle_loss") is not None:
                    desc += (
                        f" | θcyc {loss['cycle_loss']:.3f}"
                    )
                
                train_iterator.set_description(desc)
    
    
            # ==================================================
            # VALIDATION
            # ==================================================
    
            self.beta_encoder.eval()
            self.theta_encoder.eval()
            # self.eta_encoder.eval()
            self.decoder.eval()
            self.attention_module.eval()
            self.patchifier.eval()
    
    
            valid_iterator = tqdm(
                self.valid_loader,
                desc=f"Valid {epoch}/{epochs}",
            )
    
    
            with torch.no_grad():
    
                for (
                    batch_id,
                    image_dicts,
                ) in enumerate(
                    valid_iterator
                ):
    
                    loss = self.image_to_image_translation(
                        batch_id,
                        epoch,
                        image_dicts,
                        train_or_valid="valid",
                    )
    
                    valid_iterator.set_description(
                        f"Valid {epoch}/{epochs} | "
                        f"rec {loss['rec_loss']:.3f} | "
                        f"per {loss['per_loss']:.3f} | "
                        f"total {loss['total_loss']:.3f}"
                    )
    # def harmonize(
    #     self,
    #     source_images,
    #     target_images,
    #     target_theta,
    #     target_eta,
    #     out_paths,
    #     affine,
    #     header,
    #     norm_vals,
    #     save_intermediate=False,
    #     intermediate_out_dir=None,
    # ):
    def harmonize(
        self,
        source_images,
        target_images,
        target_theta,
        out_paths,
        affine,
        header,
        norm_vals,
        save_intermediate=False,
        intermediate_out_dir=None,
    ):
        """
        Perform full-volume 3D HACA3+ harmonization.
    
        Parameters
        ----------
        source_images:
            List of source volumes.
            Each tensor has shape:
                [1, 1, D, H, W]
    
        target_images:
            Optional list of target images.
            Each tensor:
                [1, 1, D, H, W]
    
        target_theta:
            Optional manually specified theta:
                [N_targets, theta_dim]
    
        target_eta:
            Optional manually specified eta:
                [N_targets, eta_dim]
    
        out_paths:
            Output NIfTI paths.
    
        affine:
            Reference NIfTI affine.
    
        header:
            Reference NIfTI header.
    
        norm_vals:
            Values used to return outputs to desired
            intensity scale.
        """
    
        # ======================================================
        # EVAL MODE
        # ======================================================
    
        self.beta_encoder.eval()
        self.theta_encoder.eval()
        # self.eta_encoder.eval()
        self.attention_module.eval()
        self.decoder.eval()
    
        device = self.device
    
        # ======================================================
        # MOVE SOURCE IMAGES TO GPU
        # ======================================================
    
        source_images = [
            image.to(
                device,
                non_blocking=True,
            )
            for image in source_images
        ]
    
        # print(
        #     "Source shapes:",
        #     [tuple(x.shape) for x in source_images],
        # )
    
        # ======================================================
        # FORWARD SOURCE ENCODERS
        # ======================================================
    
        with torch.inference_mode():
    
            # with torch.cuda.amp.autocast():
    
            # ------------------------------------------------
            # β anatomy representation
            # ------------------------------------------------

            logits, betas = self.calculate_beta(
                source_images
            )

            # ------------------------------------------------
            # θ contrast representation
            # ------------------------------------------------
            with torch.no_grad():

                thetas_source, _, _ = self.calculate_theta(
                    source_images
                )

            # ------------------------------------------------
            # η artifact representation
            # ------------------------------------------------

            # etas_source = self.calculate_eta(
            #     source_images
            # )

            # ------------------------------------------------
            # Attention keys
            #
            # each key:
            # [B, theta_dim + eta_dim]
            # ------------------------------------------------

            # keys = [
            #     torch.cat(
            #         [
            #             theta,
            #             eta,
            #         ],
            #         dim=1,
            #     )
            #     for theta, eta in zip(
            #         thetas_source,
            #         etas_source,
            #     )
            # ]
            keys = thetas_source
            
            # print("theta type:", type(thetas_source))
            # print("eta type:", type(etas_source))
            
            # for i, theta in enumerate(thetas_source):
            #     print(
            #         f"theta {i}:",
            #         type(theta),
            #         theta.shape,
            #     )
            
            # for i, eta in enumerate(etas_source):
            #     print(
            #         f"eta {i}:",
            #         type(eta),
            #         eta.shape,
            #     )
    
        # ======================================================
        # TARGET REPRESENTATION
        # ======================================================
    
        if target_images is not None:

            target_images = [
                image.to(
                    device,
                    non_blocking=True,
                )
                for image in target_images
            ]
        
            target_queries = []
            target_theta_values = []
        
            with torch.inference_mode():
                # with torch.cuda.amp.autocast():
        
                for target_image in target_images:
    
                    # calculate_theta returns:
                    # thetas, mus, logvars
                    target_thetas, _, _ = self.calculate_theta(
                        [target_image]
                    )
    
                    theta = target_thetas[0]
    
                    # calculate_eta returns a list
                    # target_etas = self.calculate_eta(
                    #     [target_image]
                    # )
    
                    # eta = target_etas[0]
    
                    # print(
                    #     "target theta:",
                    #     type(theta),
                    #     theta.shape,
                    # )
    
                    # print(
                    #     "target eta:",
                    #     type(eta),
                    #     eta.shape,
                    # )
    
                    # query = torch.cat(
                    #     [
                    #         theta,
                    #         eta,
                    #     ],
                    #     dim=1,
                    # )
                    query = theta
    
                    target_queries.append(
                        query
                    )
    
                    target_theta_values.append(
                        theta
                    )
        
        else:
    
            with torch.no_grad():

                target_theta = target_theta.to(
                    device
                )
    
            # target_eta = target_eta.to(
            #     device
            # )
    
            # target_queries = [
            #     torch.cat(
            #         [
            #             target_theta[i:i + 1],
            #             target_eta[i:i + 1],
            #         ],
            #         dim=1,
            #     )
            #     for i in range(
            #         target_theta.shape[0]
            #     )
            # ]
            # target_queries = target_theta[i:i + 1]
            target_queries = [
                target_theta[i:i + 1]
                for i in range(target_theta.shape[0])
            ]
    
        # ======================================================
        # STACK SOURCE β LOGITS / KEYS
        # ======================================================
    
        # logits:
        # list N of [B,beta_dim,D,H,W]
        #
        # ->
        #
        # [B,N,beta_dim,D,H,W]
    
        logits_stack = torch.stack(
            logits,
            dim=1,
        )
    
        # [B,N,theta_dim+eta_dim]
    
        keys_stack = torch.stack(
            keys,
            dim=1,
        )
    
        # print(
        #     "logits_stack:",
        #     logits_stack.shape,
        # )
    
        # print(
        #     "keys_stack:",
        #     keys_stack.shape,
        # )
    
        # ======================================================
        # ALL SOURCE MODALITIES AVAILABLE
        # ======================================================
    
        B = logits_stack.shape[0]
        N = logits_stack.shape[1]
    
        modality_dropout = torch.zeros(
            (B, N),
            dtype=torch.bool,
            device=device,
        )
    
        masks = torch.stack(
            [
                (image > 0).squeeze(1)
                for image in source_images
            ],
            dim=1,
        ).to(device)
    
        # ======================================================
        # RECONSTRUCT EACH TARGET
        # ======================================================
    
        for (
            target_index,
            query,
            out_path,
            norm_val,
        ) in zip(
            range(len(target_queries)),
            target_queries,
            out_paths,
            norm_vals,
        ):
    
            print()
            print(
                f"Harmonizing target {target_index + 1}/"
                f"{len(target_queries)}"
            )

            with torch.inference_mode():
            
                with torch.cuda.amp.autocast():
            
                    # --------------------------------------------
                    # Attention fusion
                    # --------------------------------------------
            
                    logit_fusion, attention = self.attention_module(
                        q=query,
                        k=keys_stack,
                        v=logits_stack,
                        mask=masks,
                        modality_dropout=modality_dropout,
                        temperature=1.0,
                    )

                    # [B, K, D, H, W]
                    p = torch.softmax(logit_fusion.float(), dim=1)
                    
                    K = p.shape[1]
                    
                    class_values = (
                        torch.arange(K, device=p.device, dtype=p.dtype)
                        .view(1, K, 1, 1, 1) / K
                    )
                    
                    # A: Original stochastic representation
                    beta_gumbel = self.channel_aggregation(
                        reparameterize_logit(logit_fusion)
                    )
                    
                    # B: Deterministic categorical representation
                    beta_argmax = (
                        logit_fusion.argmax(dim=1, keepdim=True)
                        .float() / K
                    )
                    
                    # C: Expected continuous representation
                    beta_expected = (
                        p * class_values
                    ).sum(dim=1, keepdim=True)
                    
                    # D: Constant representation
                    beta_constant = torch.full_like(
                        beta_argmax, 0.2
                    )
                    
                    # Preserve the same foreground support
                    # if masks are available
                    if masks is not None:
                        valid = attention.sum(dim=1, keepdim=True) > 0
                    
                        beta_gumbel = beta_gumbel * valid
                        beta_argmax = beta_argmax * valid
                        beta_expected = beta_expected * valid
                        beta_constant = beta_constant * valid
            
                    # --------------------------------------------
                    # Convert β logits to continuous anatomy map
                    # --------------------------------------------
            
                    beta_fusion = self.channel_aggregation(
                        reparameterize_logit(logit_fusion)
                    )
            
                    # Zero out beta where no valid source contributes
                    valid_foreground = (
                        attention.sum(dim=1, keepdim=True) > 0
                    )
            
                    beta_fusion = (
                        beta_fusion
                        * valid_foreground.to(beta_fusion.dtype)
                    )
            
                    # --------------------------------------------
                    # Decoder expects β + target θ
                    # --------------------------------------------
            
                    _, _, D, H, W = beta_fusion.shape
            
                    if target_images is not None:
            
                        target_theta_current = (
                            target_theta_values[target_index]
                        )
            
                    else:
            
                        target_theta_current = (
                            target_theta[
                                target_index:target_index + 1
                            ]
                        )
                        
                    theta_map = (
                        target_theta_current[
                            :,
                            :,
                            None,
                            None,
                            None,
                        ]
                        .expand(
                            -1,
                            -1,
                            D,
                            H,
                            W,
                        )
                    )

                    beta_experiments = {
                        "gumbel": beta_gumbel,
                        "argmax": beta_argmax,
                        "expected": beta_expected,
                        "constant": beta_constant,
                    }
                    
                    reconstructions = {}
                    
                    with torch.inference_mode():
                    
                        for name, beta_current in beta_experiments.items():

                            beta = beta_current.detach().float()
                            
                            print(f"\n{name}")
                            print(f"Min:  {beta.min().item():.6f}")
                            print(f"Max:  {beta.max().item():.6f}")
                            print(f"Mean: {beta.mean().item():.6f}")
                            print(f"Std:  {beta.std().item():.6f}")
                        
                            print(
                                "\nArgmax vs constant MAE:",
                                (beta_argmax - beta_constant)
                                .abs().mean().item()
                            )
                            
                            print(
                                "Expected vs constant MAE:",
                                (beta_expected - beta_constant)
                                .abs().mean().item()
                            )
                    
                            decoder_input = torch.cat(
                                [beta_current, theta_map],
                                dim=1,
                            )
                    
                            rec = self.decoder(decoder_input)
                    
                            reconstructions[name] = rec.cpu()
                    
                            del decoder_input, rec
                            
                    experiment_images = []

                    for name in beta_experiments:
                    
                        experiment_images.append(
                            beta_experiments[name].detach().cpu()
                        )
                    
                        experiment_images.append(
                            reconstructions[name]
                        )
                    
                    experiment_file = os.path.join(
                        intermediate_out_dir,
                        f"beta_experiments_target{target_index}.nii.gz"
                    )
                    
                    save_image_3d(
                        experiment_images,
                        experiment_file,
                    )
                    decoder_input = torch.cat(
                        [
                            beta_fusion,
                            theta_map,
                        ],
                        dim=1,
                    )
    
                    rec_image = self.decoder(
                        decoder_input
                    )
    
            # ==================================================
            # SAVE OUTPUT
            # ==================================================
    
            rec_image = (
                rec_image
                .detach()
                .float()
                .cpu()
                .numpy()
            )
    
            # [1,1,D,H,W] -> [D,H,W]
            rec_image = rec_image[
                0,
                0,
            ]
    
            # Return to requested intensity scale
            rec_image = (
                rec_image
                * float(norm_val)
            )
    
            # Avoid negative MRI intensities
            rec_image = np.clip(
                rec_image,
                a_min=0.0,
                a_max=None,
            )
    
            output_header = (
                header.copy()
                if header is not None
                else None
            )
    
            output_obj = nib.Nifti1Image(
                rec_image,
                affine,
                header=output_header,
            )
    
            nib.save(
                output_obj,
                str(out_path),
            )
    
            print(
                f"Saved: {out_path}"
            )
    
            print(
                f"Output shape: {rec_image.shape}"
            )
    
            print(
                f"Output range: "
                f"{rec_image.min():.3f} - "
                f"{rec_image.max():.3f}"
            )
            # ==================================================
            # SAVE INTERMEDIATE SOURCE + ATTENTION VOLUMES
            # ==================================================
            
            if save_intermediate:
            
                intermediate_out_dir = Path(
                    intermediate_out_dir
                )
            
                intermediate_out_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )
            
            
                # ----------------------------------------------
                # SAVE SOURCE IMAGES
                # ----------------------------------------------
            
                for source_idx, source_image in enumerate(
                    source_images
                ):
            
                    source_np = (
                        source_image
                        .detach()
                        .float()
                        .cpu()
                        .numpy()[0, 0]
                    )
            
                    source_obj = nib.Nifti1Image(
                        source_np,
                        affine,
                        header=header.copy(),
                    )
            
                    source_path = (
                        intermediate_out_dir
                        / f"source_{source_idx}.nii.gz"
                    )
            
                    nib.save(
                        source_obj,
                        str(source_path),
                    )
            
                    print(
                        f"Saved source: {source_path}"
                    )
            
            
                # ----------------------------------------------
                # SAVE ATTENTION MAPS
                #
                # attention:
                # [B, N, D, H, W]
                # ----------------------------------------------
            
                attention_np = (
                    attention
                    .detach()
                    .float()
                    .cpu()
                    .numpy()[0]
                )
            
                for source_idx in range(
                    attention_np.shape[0]
                ):
            
                    attention_vol = (
                        attention_np[source_idx]
                    )
            
                    attention_obj = nib.Nifti1Image(
                        attention_vol,
                        affine,
                        header=header.copy(),
                    )
            
                    attention_path = (
                        intermediate_out_dir
                        / (
                            f"target_{target_index:02d}_"
                            f"attention_source_{source_idx}.nii.gz"
                        )
                    )
            
                    nib.save(
                        attention_obj,
                        str(attention_path),
                    )
            
                    print(
                        f"Saved attention: {attention_path}"
                    )
